"""Model-facing objectives and causal rollouts for Quivers optimization."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import torch

from .batches import Batch, IGNORE
from .model import Checkpoint, evaluating
from .objectives import (
    distillation_loss,
    generalized_advantages,
    group_advantages,
    kto_loss,
    policy_loss,
    preference_loss,
    reinforce_loss,
    value_loss,
)


def _compatible(policy, other):
    if (
        policy.task != other.task
        or policy.tokenizer.get_vocab() != other.tokenizer.get_vocab()
    ):
        raise ValueError("models must share a task and token IDs")


def _completion_scores(lm, batch, mean):
    logps, mask = lm.log_probs(batch)
    counts = mask.sum(-1)
    if (counts == 0).any():
        raise ValueError("each completion must contain a target token")
    return logps.sum(-1) / counts if mean else logps.sum(-1)


def preference_criterion(
    policy, reference, prompts, chosen, rejected, *, beta=0.1, method="dpo"
):
    """Compute DPO, IPO or hinge loss over paired continuations of identical prompts."""
    _compatible(policy, reference)
    if policy.model is reference.model:
        raise ValueError("the reference must be a separate snapshot of the policy")
    if policy.task == "masked":
        raise ValueError(
            "paired completion training needs a causal or encoder–decoder model"
        )
    chosen_batch = policy.batch(prompts, targets=chosen)
    rejected_batch = policy.batch(prompts, targets=rejected)
    average = method == "ipo"
    with evaluating(reference.model):
        ref_c = _completion_scores(reference, chosen_batch, average).to(policy.device)
        ref_r = _completion_scores(reference, rejected_batch, average).to(policy.device)
    return preference_loss(
        _completion_scores(policy, chosen_batch, average),
        _completion_scores(policy, rejected_batch, average),
        ref_c,
        ref_r,
        beta=beta,
        method=method,
    )


def binary_feedback_criterion(
    policy, reference, prompts, responses, desirable, *, beta=0.1
):
    """Fit unpaired binary labels; rotate responses across prompts for the KL estimate."""
    _compatible(policy, reference)
    if policy.task == "masked" or policy.model is reference.model:
        raise ValueError("use a generative policy and an independent reference")
    if isinstance(prompts, str) or isinstance(responses, str):
        raise ValueError("provide a batch of prompt–response pairs for the KL estimate")
    prompts, responses = list(prompts), list(responses)
    if len(prompts) < 2 or len(responses) != len(prompts):
        raise ValueError(
            "the mismatched estimate needs at least two paired observations"
        )
    batch = policy.batch(prompts, targets=responses)
    rotated = policy.batch(prompts, targets=responses[1:] + responses[:1])
    with evaluating(reference.model):
        ref = _completion_scores(reference, batch, False).to(policy.device)
        ref_rotated = _completion_scores(reference, rotated, False).to(policy.device)
    with torch.no_grad():
        estimate = (_completion_scores(policy, rotated, False) - ref_rotated).mean()
    labels = torch.as_tensor(desirable, device=policy.device)
    return kto_loss(
        _completion_scores(policy, batch, False), ref, labels, estimate, beta=beta
    )


def distill(student, teacher, batch, *, temperature=1.0, hard_weight=0.0):
    """Mix teacher KL and supervised cross entropy over the same selected tokens."""
    if not 0 <= hard_weight <= 1:
        raise ValueError("hard_weight must be in [0, 1]")
    _compatible(student, teacher)
    if student.model is teacher.model:
        raise ValueError("the teacher must be a separate model")
    with evaluating(teacher.model):
        target = teacher.predictions(batch)[0].to(student.device)
    logits, labels, mask = student.predictions(batch)
    soft = distillation_loss(logits, target, mask, temperature=temperature)
    if hard_weight == 0:
        return soft
    hard = torch.nn.functional.cross_entropy(logits[mask].float(), labels[mask])
    return hard_weight * hard + (1 - hard_weight) * soft


@dataclass(frozen=True)
class Rollout:
    batch: Batch
    behavior_log_probs: torch.Tensor
    rewards: torch.Tensor
    completions: tuple[str, ...]

    def best_responses(self):
        """Return the highest-reward token sequence per prompt as a supervised batch.

        Ties retain the earliest sample. Prompt and padding labels remain excluded.
        """
        groups, samples = self.rewards.shape
        row = self.rewards.argmax(dim=1) + samples * torch.arange(
            groups, device=self.rewards.device
        )
        row = row.to(self.batch.input_ids.device)
        return Batch(
            self.batch.input_ids[row],
            self.batch.attention_mask[row],
            self.batch.labels[row],
        )


def sample_group(
    lm: Checkpoint,
    prompts,
    reward: Callable[[str, str], float],
    *,
    samples=4,
    limit=32,
    generator=None,
):
    """Draw untruncated categorical continuations, retaining each sampled token's log probability.

    The callback receives the prompt and decoded completion. Rewards are grouped by prompt.
    """
    if lm.task != "causal":
        raise ValueError("group sampling currently requires a causal language model")
    if type(samples) is not int or samples < 2 or type(limit) is not int or limit <= 0:
        raise ValueError(
            "provide at least two samples per prompt and a positive token limit"
        )
    if isinstance(prompts, str):
        prompts = [prompts]
    inputs, targets, behavior, rewards, texts = [], [], [], [], []
    eos = lm.model.generation_config.eos_token_id
    if eos is None:
        eos = lm.tokenizer.eos_token_id
    stop_ids = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
    with evaluating(lm.model):
        for prompt in prompts:
            prefix = lm.tokenizer.encode(prompt, add_special_tokens=False)
            if not prefix:
                if lm.tokenizer.bos_token_id is None:
                    raise ValueError(
                        "an empty prompt needs a beginning-of-sequence token"
                    )
                prefix = [lm.tokenizer.bos_token_id]
            ids = torch.tensor(prefix, device=lm.device).expand(samples, -1)
            active = torch.ones(samples, device=lm.device, dtype=torch.bool)
            lengths = torch.zeros_like(active, dtype=torch.long)
            scores = []
            for _ in range(limit):
                logits = (
                    lm.model(input_ids=ids, attention_mask=torch.ones_like(ids))
                    .logits[:, -1]
                    .float()
                )
                logp = logits.log_softmax(-1)
                token = torch.multinomial(logp.exp(), 1, generator=generator)
                scores.append(logp.gather(-1, token).squeeze(-1))
                lengths += active
                ids = torch.cat((ids, token), dim=1)
                for stop in stop_ids:
                    active &= token[:, 0] != stop
                if not active.any():
                    break
            sampled_scores = torch.stack(scores)
            group = []
            for i, count in enumerate(lengths.tolist()):
                suffix = ids[i, len(prefix) : len(prefix) + count].tolist()
                text = lm.tokenizer.decode(suffix, skip_special_tokens=True)
                group.append(float(reward(prompt, text)))
                inputs.append(prefix + suffix)
                targets.append([IGNORE] * len(prefix) + suffix)
                behavior.append(
                    [0.0] * (len(prefix) - 1) + sampled_scores[:count, i].tolist()
                )
                texts.append(text)
            rewards.append(group)
    batch = Batch.from_rows(inputs, targets, lm.pad_id)
    old = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(row) for row in behavior], batch_first=True
    )
    reward_tensor = torch.tensor(rewards)
    if not torch.isfinite(reward_tensor).all():
        raise ValueError("reward callback must return finite scores")
    return Rollout(batch, old, reward_tensor, tuple(texts))


def group_criterion(
    lm, rollout, *, method="grpo", clip=0.2, reference=None, kl_weight=0.0
):
    """Clipped token policy objective with per-prompt advantages and optional reference KL.

    Keep dropout disabled for the current policy when comparing it with sampling log probabilities.
    """
    if kl_weight < 0 or not isfinite(kl_weight) or (kl_weight and reference is None):
        raise ValueError("a positive finite KL weight requires a reference")
    if lm.model.training:
        raise ValueError(
            "call model.eval() for the likelihood ratio; gradients remain enabled"
        )
    logps, mask = lm.log_probs(rollout.batch)
    old = rollout.behavior_log_probs.to(logps)
    advantages = group_advantages(rollout.rewards, method=method).flatten().to(logps)
    if method == "rloo":
        if not torch.allclose(logps.detach()[mask], old[mask], atol=1e-5, rtol=1e-5):
            raise ValueError("RLOO needs on-policy samples; collect a fresh group")
        loss = reinforce_loss(logps, advantages, mask)
    else:
        loss = policy_loss(
            logps, old, advantages, mask, clip=clip, reduction="sequence"
        )
    if kl_weight:
        _compatible(lm, reference)
        if reference.model is lm.model:
            raise ValueError("the reference must be a separate snapshot")
        with evaluating(reference.model):
            ref = reference.log_probs(rollout.batch)[0].to(logps)
        difference = (ref - logps).masked_fill(~mask, 0)
        kl = torch.expm1(difference) - difference
        loss = loss + kl_weight * (kl.sum(-1) / mask.sum(-1)).mean()
    return loss


class ActorCritic(torch.nn.Module):
    """A causal LM and a scalar value head on the hidden state before each action."""

    def __init__(self, policy):
        super().__init__()
        if policy.task != "causal":
            raise ValueError("ActorCritic requires a causal language model")
        self.policy = policy
        self.actor = policy.model
        width = self.actor.config.hidden_size
        self.value_head = torch.nn.Linear(
            width,
            1,
            device=policy.device,
            dtype=self.actor.get_output_embeddings().weight.dtype,
        )

    def forward(self, batch):
        batch = batch.to(self.policy.device)
        output = self.actor(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            output_hidden_states=True,
        )
        return self.value_head(output.hidden_states[-1][:, :-1]).squeeze(-1).float()


@dataclass(frozen=True)
class PPOTargets:
    rollout: Rollout
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


def ppo_targets(
    actor_critic, rollout, *, gamma=1.0, gae_lambda=0.95, reference=None, kl_weight=0.0
):
    """Assign the scalar reward to the final generated token of each finite-horizon rollout."""
    if kl_weight < 0 or not isfinite(kl_weight) or (kl_weight and reference is None):
        raise ValueError("a positive finite KL weight requires a reference")
    with evaluating(actor_critic):
        values = actor_critic(rollout.batch)
        mask = (rollout.batch.labels[:, 1:] != IGNORE).to(values.device)
        rewards = torch.zeros_like(values)
        last = (mask * torch.arange(1, mask.shape[1] + 1, device=mask.device)).amax(
            -1
        ) - 1
        rewards.scatter_(1, last[:, None], rollout.rewards.reshape(-1, 1).to(rewards))
        if kl_weight:
            _compatible(actor_critic.policy, reference)
            if actor_critic.actor is reference.model:
                raise ValueError("the reference must be a separate snapshot")
            with evaluating(reference.model):
                ref = reference.log_probs(rollout.batch)[0].to(values)
            rewards -= kl_weight * (
                rollout.behavior_log_probs.to(values) - ref
            ).masked_fill(~mask, 0)
        advantages, returns = generalized_advantages(
            rewards, values, mask, gamma=gamma, gae_lambda=gae_lambda
        )
    return PPOTargets(rollout, values, advantages, returns)


def ppo_criterion(actor_critic, targets, *, clip=0.2, value_weight=0.5):
    """Optimize the clipped policy and value losses against fixed rollout targets."""
    if not isfinite(value_weight) or value_weight < 0:
        raise ValueError("value_weight must be nonnegative and finite")
    if actor_critic.actor.training:
        raise ValueError(
            "call eval() on the actor–critic so rollout likelihood ratios exclude dropout"
        )
    rollout = targets.rollout
    logps, mask = actor_critic.policy.log_probs(rollout.batch)
    actor = policy_loss(
        logps, rollout.behavior_log_probs.to(logps), targets.advantages, mask, clip=clip
    )
    critic = value_loss(
        actor_critic(rollout.batch),
        targets.returns,
        mask,
        old_values=targets.old_values,
        clip=clip,
    )
    return actor + value_weight * critic
