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
    """Require two checkpoints to share a task and a vocabulary.

    Parameters
    ----------
    policy : Checkpoint
        The model being trained.
    other : Checkpoint
        The reference or teacher.

    Raises
    ------
    ValueError
        If the tasks differ or the tokenizers map tokens to different IDs.
    """
    if (
        policy.task != other.task
        or policy.tokenizer.get_vocab() != other.tokenizer.get_vocab()
    ):
        raise ValueError("models must share a task and token IDs")


def _completion_scores(lm, batch, mean):
    """Reduce token log probabilities to one score per completion.

    Parameters
    ----------
    lm : Checkpoint
        The model to score with.
    batch : Batch
        Inputs whose labels select the completion tokens.
    mean : bool
        Whether to divide each sum by its number of target tokens.

    Returns
    -------
    torch.Tensor
        Summed (or per-token mean) log probabilities in nats, shape `[batch]`.

    Raises
    ------
    ValueError
        If a row has no target token.
    """
    logps, mask = lm.log_probs(batch)
    counts = mask.sum(-1)
    if (counts == 0).any():
        raise ValueError("each completion must contain a target token")
    return logps.sum(-1) / counts if mean else logps.sum(-1)


def preference_criterion(
    policy, reference, prompts, chosen, rejected, *, beta=0.1, method="dpo"
):
    """Compute a paired preference loss over continuations of shared prompts.

    Each prompt is paired with a chosen and a rejected continuation. Both are
    scored by the policy (with gradients) and by the reference (in evaluation
    mode, without gradients), and `preference_loss` is applied. DPO and hinge
    use summed completion log probabilities. IPO uses per-token means.

    Parameters
    ----------
    policy : Checkpoint
        The causal or seq2seq model being trained.
    reference : Checkpoint
        A separate fixed snapshot with the same task and vocabulary.
    prompts : str or Iterable[str]
        Prompts or sources.
    chosen : str or Iterable[str]
        The preferred continuation of each prompt.
    rejected : str or Iterable[str]
        The other continuation of each prompt.
    beta : float, default 0.1
        Positive scale of the preference margin.
    method : {"dpo", "ipo", "hinge"}, default "dpo"
        Loss applied to the margin.

    Returns
    -------
    torch.Tensor
        Scalar differentiable loss on the policy's device.

    Raises
    ------
    ValueError
        If the checkpoints differ in task or vocabulary, share one model
        object, or are masked, a completion has no target token, the batches
        cannot be built, or `beta` or `method` is invalid.
    """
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
    """Compute the KTO loss on unpaired prompt-response feedback.

    The divergence term is estimated on mismatched pairs: responses are
    rotated by one position across prompts, and the estimate is the mean of
    the policy's minus the reference's summed log probability on those pairs,
    taken without gradients. `kto_loss` is then applied to the matched pairs.

    Parameters
    ----------
    policy : Checkpoint
        The causal or seq2seq model being trained.
    reference : Checkpoint
        A separate fixed snapshot with the same task and vocabulary.
    prompts : Iterable[str]
        At least two prompts.
    responses : Iterable[str]
        One response per prompt.
    desirable : array-like of bool
        One label per pair, true for a desirable response.
    beta : float, default 0.1
        Positive scale of the centered log ratio.

    Returns
    -------
    torch.Tensor
        Scalar differentiable loss on the policy's device.

    Raises
    ------
    ValueError
        If the checkpoints differ in task or vocabulary, share one model
        object, or are masked, `prompts` or `responses` is a single string,
        there are fewer than two pairs or the lengths differ, a response has
        no target token, or the labels or `beta` are invalid.
    """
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
    """Mix teacher KL and supervised cross entropy over the same tokens.

    The loss is `hard_weight * CE + (1 - hard_weight) * KL`, where `KL` is
    `distillation_loss` between the teacher's and the student's logits at the
    supervised positions and `CE` is the mean cross entropy of the student
    against the labels there. The teacher runs in evaluation mode without
    gradients.

    Parameters
    ----------
    student : Checkpoint
        The model being trained.
    teacher : Checkpoint
        A separate model with the same task and vocabulary.
    batch : Batch
        Inputs and labels built for the shared task.
    temperature : float, default 1.0
        Positive softmax temperature of the KL term.
    hard_weight : float, default 0.0
        Weight of the cross-entropy term, in `[0, 1]`.

    Returns
    -------
    torch.Tensor
        Scalar differentiable loss.

    Raises
    ------
    ValueError
        If `hard_weight` is outside `[0, 1]`, the checkpoints differ in task or
        vocabulary or share one model object, a row has no supervised
        position, or `temperature` is not positive and finite.
    """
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
    """Sampled completions with the quantities needed for policy gradients.

    Rows are ordered by prompt and then by sample, so row
    `prompt * samples + sample` belongs to that pair.

    Attributes
    ----------
    batch : Batch
        Prompt and sampled tokens of every row. Labels are `IGNORE` on the
        prompt and equal to the sampled tokens after it.
    behavior_log_probs : torch.Tensor
        Log probability in nats of each sampled token under the sampling
        policy, shape `[rows, time - 1]`, aligned with the shifted positions
        returned by `Checkpoint.log_probs` and zero elsewhere.
    rewards : torch.Tensor
        Finite rewards of shape `[prompts, samples]`.
    completions : tuple[str, ...]
        Decoded completion of each row.
    """

    batch: Batch
    behavior_log_probs: torch.Tensor
    rewards: torch.Tensor
    completions: tuple[str, ...]

    def best_responses(self):
        """Select the highest-reward completion of each prompt as a batch.

        Ties keep the earliest sample. Prompt and padding labels stay excluded,
        so the batch supervises the selected completions only.

        Returns
        -------
        Batch
            One row per prompt, taken from the rollout batch.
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
    """Sample several completions per prompt and score them with a callback.

    Tokens are drawn from the model's full next-token distribution (no
    temperature, truncation, or other filtering), in evaluation mode without
    gradients, and the log probability of every drawn token is recorded.
    Sampling of a row ends when it draws an end-of-sequence ID, which is kept
    as its last token, or after `limit` tokens. An empty encoded prompt is
    replaced by the beginning-of-sequence token.

    Parameters
    ----------
    lm : Checkpoint
        A causal model.
    prompts : str or Iterable[str]
        Prompts, encoded without special tokens.
    reward : Callable[[str, str], float]
        Receives a prompt and a decoded completion (special tokens removed)
        and returns a finite reward.
    samples : int, default 4
        Completions per prompt, at least two.
    limit : int, default 32
        Largest number of sampled tokens per completion.
    generator : torch.Generator or None, default None
        Source of randomness, on the model device.

    Returns
    -------
    Rollout
        The sampled rows, their behavior log probabilities, the rewards
        grouped by prompt, and the decoded completions.

    Raises
    ------
    ValueError
        If the model is not causal, `samples` is not an `int` of at least two,
        `limit` is not a positive `int`, a prompt is empty and the tokenizer
        has no beginning-of-sequence token, or a reward is nonfinite.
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
    """Compute a policy-gradient loss with per-prompt advantages.

    Advantages come from `group_advantages` and are shared by all tokens of a
    completion. Method `"grpo"` applies the clipped surrogate `policy_loss`
    with sequence reduction. Method `"rloo"` applies `reinforce_loss` and
    requires the current log probabilities to match the recorded ones. With a
    positive `kl_weight`, the term

        kl_weight * mean_rows(mean_tokens(exp(d) - 1 - d)),  d = log p_ref - log p

    is added, a nonnegative per-token penalty that vanishes when the policy
    agrees with the reference on the sampled tokens. The policy must be in
    evaluation mode so that the likelihood ratio excludes dropout. Gradients
    remain enabled.

    Parameters
    ----------
    lm : Checkpoint
        The causal policy being trained, in evaluation mode.
    rollout : Rollout
        Samples drawn with `sample_group`.
    method : {"grpo", "rloo"}, default "grpo"
        Advantage estimator and loss.
    clip : float, default 0.2
        Clipping radius of the surrogate, in `[0, 1)`. Unused for `"rloo"`.
    reference : Checkpoint or None, default None
        Separate fixed snapshot for the penalty term.
    kl_weight : float, default 0.0
        Nonnegative finite weight of the penalty term.

    Returns
    -------
    torch.Tensor
        Scalar differentiable loss.

    Raises
    ------
    ValueError
        If `kl_weight` is negative or nonfinite, or positive without a
        reference, the model is in training mode, `method` is unknown, the
        samples are not on-policy for `"rloo"` (tolerance `1e-5`), `clip` is
        invalid, or the reference is incompatible or shares the policy's model
        object.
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
    """A causal language model with a scalar value head.

    The value head is a linear map from the final hidden state at each
    position, the state before the next token (action) is chosen.

    Parameters
    ----------
    policy : Checkpoint
        A causal checkpoint whose model configuration defines `hidden_size`.

    Attributes
    ----------
    policy : Checkpoint
        The wrapped checkpoint.
    actor : torch.nn.Module
        The checkpoint's network, registered as a submodule.
    value_head : torch.nn.Linear
        Map from `hidden_size` to one value, on the policy's device and in the
        dtype of its output embedding.

    Raises
    ------
    ValueError
        If the checkpoint is not causal.
    """

    def __init__(self, policy):
        """Register the actor and create the value head.

        Parameters
        ----------
        policy : Checkpoint
            A causal checkpoint whose model configuration defines `hidden_size`.

        Raises
        ------
        ValueError
            If the checkpoint is not causal.
        """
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
        """Compute the critic value of the state before each action.

        Parameters
        ----------
        batch : Batch
            Inputs of shape `[batch, time]`. It is moved to the policy's device.

        Returns
        -------
        torch.Tensor
            Values in `float32` of shape `[batch, time - 1]`. Entry `t` is read
            from the final hidden state at input position `t`, which predicts
            token `t + 1`.
        """
        batch = batch.to(self.policy.device)
        output = self.actor(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            output_hidden_states=True,
        )
        return self.value_head(output.hidden_states[-1][:, :-1]).squeeze(-1).float()


@dataclass(frozen=True)
class PPOTargets:
    """Fixed targets computed from one rollout for PPO updates.

    Attributes
    ----------
    rollout : Rollout
        The samples the targets belong to.
    old_values : torch.Tensor
        Critic values at collection time, shape `[rows, time - 1]`.
    advantages : torch.Tensor
        Generalized advantage estimates of the same shape, zero outside the
        generated tokens.
    returns : torch.Tensor
        Critic regression targets of the same shape.
    """

    rollout: Rollout
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor


def ppo_targets(
    actor_critic, rollout, *, gamma=1.0, gae_lambda=0.95, reference=None, kl_weight=0.0
):
    """Compute advantages and critic targets for one rollout.

    Each row is a finite-horizon episode whose scalar reward is assigned to
    its last generated token. With a positive `kl_weight`, every generated
    token additionally receives the reward
    `-kl_weight * (log p_behavior - log p_ref)`. Values come from the critic in
    evaluation mode without gradients, and `generalized_advantages` is applied
    with a zero bootstrap.

    Parameters
    ----------
    actor_critic : ActorCritic
        The policy and critic.
    rollout : Rollout
        Samples drawn with `sample_group`.
    gamma : float, default 1.0
        Discount factor in `[0, 1]`.
    gae_lambda : float, default 0.95
        Trace decay in `[0, 1]`.
    reference : Checkpoint or None, default None
        Separate fixed snapshot for the per-token penalty.
    kl_weight : float, default 0.0
        Nonnegative finite weight of the penalty.

    Returns
    -------
    PPOTargets
        The rollout with the collection-time values, advantages, and returns.

    Raises
    ------
    ValueError
        If `kl_weight` is negative or nonfinite, or positive without a
        reference, the reference is incompatible or shares the actor's model
        object, or the inputs of `generalized_advantages` are invalid.
    """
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
    """Compute the clipped PPO loss against fixed rollout targets.

    The loss is `policy_loss + value_weight * value_loss`. The policy term is
    the clipped surrogate with token reduction. The value term is clipped
    around the collection-time values with the same radius. The actor must be
    in evaluation mode so that likelihood ratios exclude dropout.

    Parameters
    ----------
    actor_critic : ActorCritic
        The policy and critic being trained.
    targets : PPOTargets
        Output of `ppo_targets` for the rollout.
    clip : float, default 0.2
        Clipping radius for both terms, in `[0, 1)`.
    value_weight : float, default 0.5
        Nonnegative finite weight of the value term.

    Returns
    -------
    torch.Tensor
        Scalar differentiable loss.

    Raises
    ------
    ValueError
        If `value_weight` is negative or nonfinite, the actor is in training
        mode, or `clip` or the targets are invalid.
    """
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
