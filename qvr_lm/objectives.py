"""Post-training criteria and scalar minimization with the Quivers SVI driver."""

from collections.abc import Callable, Iterable
from math import isfinite, log1p
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive(value: float, name: str) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _scores(*values: Tensor) -> tuple[Tensor, ...]:
    """Require aligned floating scores, keeping double precision when provided."""
    first = values[0]
    if not first.numel():
        raise ValueError("at least one score is required")
    for value in values:
        if value.device != first.device or value.shape != first.shape:
            raise ValueError("score tensors must have the same shape and device")
        if not value.is_floating_point():
            raise TypeError("scores must be floating point")
    return tuple(
        v.float() if v.dtype in (torch.float16, torch.bfloat16) else v for v in values
    )


def _mask(mask: Tensor, shape: torch.Size, device: torch.device) -> None:
    if mask.dtype != torch.bool or mask.shape != shape or mask.device != device:
        raise ValueError(
            "mask must be boolean and match the score positions and device"
        )
    if mask.ndim != 2 or not torch.all(mask.any(dim=-1)):
        raise ValueError("each response must contain at least one selected position")


def pairwise_reward_loss(chosen: Tensor, rejected: Tensor) -> Tensor:
    """Bradley–Terry negative log likelihood, averaged across pairs."""
    chosen, rejected = _scores(chosen, rejected)
    if chosen.ndim != 1:
        raise ValueError("expected one reward per response")
    return F.softplus(rejected - chosen).mean()


def preference_loss(
    chosen: Tensor,
    rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    *,
    beta: float = 0.1,
    method: Literal["dpo", "ipo", "hinge"] = "dpo",
) -> Tensor:
    """Fit a paired preference. Use completion sums for DPO and token means for IPO."""
    _positive(beta, "beta")
    chosen, rejected, ref_c, ref_r = _scores(
        chosen, rejected, reference_chosen, reference_rejected
    )
    if chosen.ndim != 1:
        raise ValueError("expected one log probability per response")
    margin = (chosen - ref_c.detach()) - (rejected - ref_r.detach())
    if method == "dpo":
        return F.softplus(-beta * margin).mean()
    if method == "ipo":
        return (margin - 0.5 / beta).square().mean()
    if method == "hinge":
        return F.relu(1.0 - beta * margin).mean()
    raise ValueError(f"unknown preference loss {method!r}")


def kto_loss(
    log_probs: Tensor,
    reference_log_probs: Tensor,
    desirable: Tensor,
    kl_estimate: Tensor,
    *,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> Tensor:
    """KTO on unpaired binary feedback with a separate batch estimate of KL."""
    _positive(beta, "beta")
    _positive(desirable_weight, "desirable_weight")
    _positive(undesirable_weight, "undesirable_weight")
    current, reference = _scores(log_probs, reference_log_probs)
    if (
        current.ndim != 1
        or desirable.shape != current.shape
        or desirable.dtype != torch.bool
    ):
        raise ValueError(
            "one boolean label and one log probability are required per response"
        )
    if kl_estimate.ndim != 0 or not torch.isfinite(kl_estimate):
        raise ValueError("kl_estimate must be a finite scalar")
    centered = beta * (current - reference.detach() - kl_estimate.detach().clamp_min(0))
    penalties = torch.where(
        desirable,
        (-centered).sigmoid() * desirable_weight,
        centered.sigmoid() * undesirable_weight,
    )
    return penalties.mean()


def distillation_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    mask: Tensor,
    *,
    temperature: float = 1.0,
) -> Tensor:
    """Temperature-squared forward KL, averaged over scored token positions."""
    _positive(temperature, "temperature")
    if student_logits.ndim != 3:
        raise ValueError("logits must have shape (batch, positions, vocabulary)")
    _mask(mask, student_logits.shape[:-1], student_logits.device)
    if (
        teacher_logits.shape != student_logits.shape
        or teacher_logits.device != student_logits.device
    ):
        raise ValueError(
            "teacher and student logits must have the same shape and device"
        )
    student, teacher = _scores(student_logits[mask], teacher_logits.detach()[mask])
    student = F.log_softmax(student / temperature, dim=-1)
    teacher = F.log_softmax(teacher / temperature, dim=-1)
    if torch.isnan(student).any() or torch.isnan(teacher).any():
        raise ValueError("each active position needs a defined vocabulary distribution")
    # A teacher may assign exactly zero probability to a token. Its
    # contribution to KL is then zero, even if both log probabilities are -inf.
    outside = teacher.isneginf()
    difference = teacher.masked_fill(outside, 0) - student.masked_fill(outside, 0)
    return (teacher.exp() * difference).sum(-1).mean() * temperature**2


def group_advantages(
    rewards: Tensor, *, method: Literal["grpo", "rloo"] = "grpo"
) -> Tensor:
    """One row per prompt, one column per completion. Equal rewards give zero."""
    (rewards,) = _scores(rewards.detach())
    if rewards.ndim != 2 or rewards.size(1) < 2:
        raise ValueError("each prompt needs at least two completion rewards")
    if not torch.all(torch.isfinite(rewards)):
        raise ValueError("all rewards must be finite")
    # Center relative to the first reward before summing, preserving exact
    # ties even when the mean of many identical floats rounds differently.
    offsets = rewards - rewards[:, :1]
    centered = offsets - offsets.mean(dim=1, keepdim=True)
    if method == "rloo":
        count = rewards.size(1)
        return centered * (count / (count - 1))
    if method == "grpo":
        scale = offsets.std(dim=1, correction=0, keepdim=True)
        return centered / torch.where(scale > 0, scale, 1.0)
    raise ValueError(f"unknown advantage estimator {method!r}")


def _token_advantages(advantages: Tensor, mask: Tensor) -> Tensor:
    advantages = advantages.detach()
    if advantages.shape == mask.shape[:1]:
        advantages = advantages[:, None].expand_as(mask)
    if advantages.shape != mask.shape:
        raise ValueError("advantages must have one entry per response or per token")
    return advantages[mask]


def policy_loss(
    log_probs: Tensor,
    behavior_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip: float = 0.2,
    reduction: Literal["token", "sequence"] = "token",
) -> Tensor:
    """Negative clipped surrogate under the saved sampling policy, over selected tokens."""
    if not 0 <= clip < 1:
        raise ValueError("clip must be in [0, 1)")
    _mask(mask, log_probs.shape, log_probs.device)
    if behavior_log_probs.shape != log_probs.shape:
        raise ValueError("behavior log probabilities must align with policy scores")
    current, old, advantage = _scores(
        log_probs[mask],
        behavior_log_probs.detach()[mask],
        _token_advantages(advantages, mask),
    )
    delta = current - old
    # Choose the active side before exponentiation so clipped large ratios
    # never overflow in the backward pass.
    bounded = torch.where(
        advantage >= 0, delta.clamp(max=log1p(clip)), delta.clamp(min=log1p(-clip))
    )
    gain = bounded.exp() * advantage
    if reduction == "token":
        return -gain.mean()
    if reduction == "sequence":
        lengths = mask.sum(-1, keepdim=True).expand_as(mask)[mask]
        return -(gain / lengths).sum() / mask.size(0)
    raise ValueError(f"unknown policy reduction {reduction!r}")


def reinforce_loss(log_probs: Tensor, advantages: Tensor, mask: Tensor) -> Tensor:
    """On-policy REINFORCE, summing token contributions and averaging over responses."""
    _mask(mask, log_probs.shape, log_probs.device)
    scores, advantage = _scores(log_probs[mask], _token_advantages(advantages, mask))
    return -(scores * advantage).sum() / mask.size(0)


@torch.no_grad()
def generalized_advantages(
    rewards: Tensor,
    values: Tensor,
    mask: Tensor,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    bootstrap: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return GAE and critic targets for one contiguous action sequence per row.

    Set bootstrap to the critic on the next state for truncated trajectories
    and zero for terminal ones. Prompt and padding positions return zero.
    """
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    _mask(mask, rewards.shape, rewards.device)
    rewards, values = _scores(rewards, values)
    starts = mask[:, :1].sum(1) + ((~mask[:, :-1]) & mask[:, 1:]).sum(1)
    if not torch.all(starts == 1):
        raise ValueError(
            "the selected tokens must form one contiguous span per response"
        )
    next_value = torch.zeros_like(values[:, 0])
    if bootstrap is not None:
        next_value, _ = _scores(bootstrap, next_value)
    if any(not t.isfinite().all() for t in (rewards[mask], values[mask], next_value)):
        raise ValueError("active rewards, values and bootstrap must be finite")
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(next_value)
    for t in reversed(range(rewards.size(1))):
        active = mask[:, t]
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        carry = torch.where(active, delta + gamma * gae_lambda * carry, carry)
        advantages[:, t] = torch.where(active, carry, 0.0)
        next_value = torch.where(active, values[:, t], next_value)
    return advantages, (advantages + values).masked_fill(~mask, 0)


def value_loss(
    values: Tensor,
    returns: Tensor,
    mask: Tensor,
    *,
    old_values: Tensor | None = None,
    clip: float = 0.2,
) -> Tensor:
    """Half mean squared error for a critic, optionally clipping changes from the old critic."""
    if not isfinite(clip) or clip < 0:
        raise ValueError("value clip must be nonnegative and finite")
    _mask(mask, values.shape, values.device)
    if returns.shape != values.shape or (
        old_values is not None and old_values.shape != values.shape
    ):
        raise ValueError("critic values and returns must align")
    current, targets = _scores(values[mask], returns.detach()[mask])
    error = (current - targets).square()
    if old_values is not None:
        old = old_values.detach()[mask]
        bounded = old + (current - old).clamp(-clip, clip)
        error = torch.maximum(error, (bounded - targets).square())
    return 0.5 * error.mean()


def optimize[Model: nn.Module, Batch](
    module: Model,
    batches: Iterable[Batch],
    loss_fn: Callable[[Model, Batch], Tensor],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    learning_rate: float = 1e-4,
) -> tuple[float, ...]:
    """Take one Quivers SVI step per batch. Reusing an optimizer retains its state.

    Each call to loss_fn builds the current differentiable scalar. The QVR
    program minimizes it as a single log-weight contribution with no latent
    sites. The caller controls dropout and which submodules are frozen.
    """
    from quivers.dsl import load
    from quivers.inference import AutoDeltaGuide, ELBO, SVI

    if optimizer is None:
        _positive(learning_rate, "learning_rate")
        parameters = [p for p in module.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("the model has no trainable parameters")
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    source = Path(__file__).resolve().parents[1] / "lm" / "objectives.qvr.md"
    criterion = load(source).morphism
    trainer = SVI(criterion, AutoDeltaGuide(criterion, set()), optimizer, ELBO())
    history = []
    for batch in batches:
        cost = loss_fn(module, batch)
        if (
            not isinstance(cost, Tensor)
            or cost.ndim != 0
            or not cost.is_floating_point()
        ):
            raise ValueError("loss_fn must return one floating scalar tensor")
        if not cost.requires_grad:
            raise ValueError("loss_fn must return a differentiable scalar")
        history.append(trainer.step(cost.new_zeros((1, 1)), {"cost": cost.reshape(1)}))
    return tuple(history)
