"""Post-training criteria and scalar minimization with the Quivers SVI driver."""

from collections.abc import Callable, Iterable
from math import isfinite, log1p
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive(value: float, name: str) -> None:
    """Require a positive finite number.

    Parameters
    ----------
    value : float
        The number to check.
    name : str
        Argument name used in the error message.

    Raises
    ------
    ValueError
        If `value` is nonfinite or not greater than zero.
    """
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _scores(*values: Tensor) -> tuple[Tensor, ...]:
    """Require aligned floating scores, keeping double precision when provided.

    Parameters
    ----------
    *values : Tensor
        One or more score tensors. The first must be nonempty and the rest
        must match its shape and device.

    Returns
    -------
    tuple[Tensor, ...]
        The inputs in order, with `float16` and `bfloat16` tensors converted to
        `float32` and other floating dtypes left unchanged.

    Raises
    ------
    ValueError
        If the first tensor has no elements or the tensors differ in shape or
        device.
    TypeError
        If a tensor is not floating point.
    """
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
    """Require a Boolean selection mask over `[batch, positions]` scores.

    Parameters
    ----------
    mask : Tensor
        Candidate mask.
    shape : torch.Size
        Expected shape, that of the scores it selects from.
    device : torch.device
        Expected device.

    Raises
    ------
    ValueError
        If `mask` is not Boolean, differs from `shape` or `device`, is not
        two-dimensional, or has a row with no selected position.
    """
    if mask.dtype != torch.bool or mask.shape != shape or mask.device != device:
        raise ValueError(
            "mask must be boolean and match the score positions and device"
        )
    if mask.ndim != 2 or not torch.all(mask.any(dim=-1)):
        raise ValueError("each response must contain at least one selected position")


def pairwise_reward_loss(chosen: Tensor, rejected: Tensor) -> Tensor:
    """Compute the Bradley-Terry negative log likelihood, averaged across pairs.

    For rewards `c` (chosen) and `r` (rejected) the loss of one pair is
    `softplus(r - c) = -log sigmoid(c - r)`, in nats.

    Parameters
    ----------
    chosen : Tensor
        Floating rewards of the preferred responses, shape `[pairs]`.
    rejected : Tensor
        Floating rewards of the other responses, same shape and device.

    Returns
    -------
    Tensor
        Scalar mean loss.

    Raises
    ------
    ValueError
        If the inputs are empty, differ in shape or device, or are not
        one-dimensional.
    TypeError
        If an input is not floating point.
    """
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
    """Compute a paired preference loss against a fixed reference.

    With the margin

        m = (chosen - reference_chosen) - (rejected - reference_rejected)

    the per-pair loss is `softplus(-beta * m)` for `"dpo"`,
    `(m - 1 / (2 * beta)) ** 2` for `"ipo"`, and `relu(1 - beta * m)` for
    `"hinge"`. The result is the mean over pairs. The reference scores are
    detached. Use summed completion log probabilities for DPO and per-token
    means for IPO.

    Parameters
    ----------
    chosen : Tensor
        Policy log probabilities of the preferred responses, shape `[pairs]`.
    rejected : Tensor
        Policy log probabilities of the other responses, same shape and device.
    reference_chosen : Tensor
        Reference log probabilities of the preferred responses.
    reference_rejected : Tensor
        Reference log probabilities of the other responses.
    beta : float, default 0.1
        Positive scale of the margin.
    method : {"dpo", "ipo", "hinge"}, default "dpo"
        Loss applied to the margin.

    Returns
    -------
    Tensor
        Scalar mean loss.

    Raises
    ------
    ValueError
        If `beta` is not positive and finite, the inputs are empty, differ in
        shape or device, or are not one-dimensional, or `method` is unknown.
    TypeError
        If an input is not floating point.
    """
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
    """Compute the KTO loss on unpaired binary feedback.

    With `z = beta * (log_probs - reference_log_probs - max(kl_estimate, 0))`,
    a desirable response costs `desirable_weight * (1 - sigmoid(z))` and an
    undesirable one costs `undesirable_weight * sigmoid(z)`. The result is the
    mean over responses. The reference scores and the KL estimate are detached.

    Parameters
    ----------
    log_probs : Tensor
        Policy log probabilities, shape `[responses]`.
    reference_log_probs : Tensor
        Reference log probabilities, same shape and device.
    desirable : Tensor
        Boolean labels of shape `[responses]`, true for desirable responses.
    kl_estimate : Tensor
        Finite scalar batch estimate of the divergence of the policy from the
        reference, in nats. Negative values are treated as zero.
    beta : float, default 0.1
        Positive scale of the centered log ratio.
    desirable_weight : float, default 1.0
        Positive weight on desirable responses.
    undesirable_weight : float, default 1.0
        Positive weight on undesirable responses.

    Returns
    -------
    Tensor
        Scalar mean loss.

    Raises
    ------
    ValueError
        If `beta` or a weight is not positive and finite, the log
        probabilities are empty, differ in shape or device, or are not
        one-dimensional, `desirable` is not a Boolean tensor of the same shape,
        or `kl_estimate` is not a finite scalar.
    TypeError
        If a log-probability tensor is not floating point.
    """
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
    """Compute the temperature-scaled forward KL from teacher to student.

    At each selected position, with `p = softmax(teacher / T)` and
    `q = softmax(student / T)`, the divergence is `sum_v p_v (log p_v - log q_v)`
    in nats. The result is `T ** 2` times the mean over selected positions.
    Tokens to which the teacher assigns probability zero contribute zero. The
    teacher logits are detached.

    Parameters
    ----------
    student_logits : Tensor
        Floating logits of shape `[batch, positions, vocabulary]`.
    teacher_logits : Tensor
        Floating logits of the same shape and device.
    mask : Tensor
        Boolean tensor of shape `[batch, positions]` selecting the scored
        positions, with at least one per row.
    temperature : float, default 1.0
        Positive softmax temperature `T`.

    Returns
    -------
    Tensor
        Scalar loss.

    Raises
    ------
    ValueError
        If `temperature` is not positive and finite, the student logits are
        not three-dimensional, the mask or the teacher logits are misaligned,
        or a selected position has an undefined distribution (NaN after
        normalization).
    TypeError
        If the logits are not floating point.
    """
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
    """Center completion rewards within each prompt.

    Each row holds the rewards of one prompt's completions. For `"rloo"` the
    advantage is the reward minus the mean of the other rewards in the row,
    `(r_i - mean(r)) * n / (n - 1)`. For `"grpo"` it is the centered reward
    divided by the row's population standard deviation, with a zero deviation
    replaced by one. Equal rewards within a row give exactly zero. The rewards
    are detached.

    Parameters
    ----------
    rewards : Tensor
        Finite floating rewards of shape `[prompts, completions]` with at
        least two completions.
    method : {"grpo", "rloo"}, default "grpo"
        Advantage estimator.

    Returns
    -------
    Tensor
        Advantages with the shape of `rewards`.

    Raises
    ------
    ValueError
        If `rewards` is empty, is not two-dimensional, has fewer than two
        columns, or contains a nonfinite value, or if `method` is unknown.
    TypeError
        If `rewards` is not floating point.
    """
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
    """Broadcast advantages to the selected token positions.

    Parameters
    ----------
    advantages : Tensor
        Advantages of shape `[batch]` (one per response) or
        `[batch, positions]` (one per token). They are detached.
    mask : Tensor
        Boolean tensor of shape `[batch, positions]`.

    Returns
    -------
    Tensor
        One-dimensional tensor with the advantage of each selected position,
        in row-major order.

    Raises
    ------
    ValueError
        If `advantages` has neither of the two accepted shapes.
    """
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
    """Compute the negative clipped surrogate over selected tokens.

    With the likelihood ratio `rho = exp(log_probs - behavior_log_probs)` and
    advantage `A`, the per-token gain is `min(rho, 1 + clip) * A` when `A >= 0`
    and `max(rho, 1 - clip) * A` otherwise, which equals the usual
    `min(rho * A, clamp(rho, 1 - clip, 1 + clip) * A)`. Reduction `"token"`
    returns minus the mean gain over all selected tokens. Reduction
    `"sequence"` averages the gain within each response and then across
    responses. The behavior log probabilities and advantages are detached.

    Parameters
    ----------
    log_probs : Tensor
        Current-policy token log probabilities, shape `[batch, positions]`.
    behavior_log_probs : Tensor
        Token log probabilities under the sampling policy, same shape.
    advantages : Tensor
        Advantages of shape `[batch]` or `[batch, positions]`.
    mask : Tensor
        Boolean tensor of shape `[batch, positions]` selecting the sampled
        tokens, with at least one per row.
    clip : float, default 0.2
        Clipping radius in `[0, 1)`.
    reduction : {"token", "sequence"}, default "token"
        How selected tokens are averaged.

    Returns
    -------
    Tensor
        Scalar loss.

    Raises
    ------
    ValueError
        If `clip` is outside `[0, 1)`, the mask, behavior scores, or
        advantages are misaligned, or `reduction` is unknown.
    TypeError
        If the selected scores or advantages are not floating point.
    """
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
    """Compute the on-policy REINFORCE loss.

    The loss is `-sum(log_probs * advantages) / batch`, summing over selected
    tokens and dividing by the number of responses. The advantages are
    detached.

    Parameters
    ----------
    log_probs : Tensor
        Current-policy token log probabilities, shape `[batch, positions]`.
    advantages : Tensor
        Advantages of shape `[batch]` or `[batch, positions]`.
    mask : Tensor
        Boolean tensor of shape `[batch, positions]` selecting the sampled
        tokens, with at least one per row.

    Returns
    -------
    Tensor
        Scalar loss.

    Raises
    ------
    ValueError
        If the mask or the advantages are misaligned with `log_probs`.
    TypeError
        If the selected scores or advantages are not floating point.
    """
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
    """Compute generalized advantage estimates and critic targets.

    Each row holds one contiguous action span. Within the span, going backward
    in time,

        delta_t = r_t + gamma * V_{t+1} - V_t
        A_t = delta_t + gamma * gae_lambda * A_{t+1}

    where `V_{t+1}` after the last action is `bootstrap` (zero when omitted).
    Set `bootstrap` to the critic value of the next state for a truncated
    trajectory and to zero for a terminal one. The critic target is
    `A_t + V_t`. Prompt and padding positions return zero in both outputs.
    Gradients are disabled.

    Parameters
    ----------
    rewards : Tensor
        Per-step rewards, shape `[batch, positions]`.
    values : Tensor
        Critic values, same shape and device.
    mask : Tensor
        Boolean tensor of the same shape selecting one contiguous span of
        actions per row.
    gamma : float, default 1.0
        Discount factor in `[0, 1]`.
    gae_lambda : float, default 0.95
        Trace decay in `[0, 1]`.
    bootstrap : Tensor or None, default None
        Value after the last action of each row, shape `[batch]`.

    Returns
    -------
    advantages : Tensor
        Advantage estimates of shape `[batch, positions]`.
    returns : Tensor
        Critic targets of the same shape.

    Raises
    ------
    ValueError
        If `gamma` or `gae_lambda` is outside `[0, 1]`, the tensors are
        misaligned, a row's selected positions are not one contiguous span, or
        an active reward, an active value, or the bootstrap is nonfinite.
    TypeError
        If the rewards, values, or bootstrap are not floating point.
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
    """Compute half the mean squared critic error over selected positions.

    Without `old_values` the per-position error is `(V - R) ** 2`. With them,
    the error is the larger of that and `(V_clip - R) ** 2`, where
    `V_clip = V_old + clamp(V - V_old, -clip, clip)`. The result is half the
    mean error. The targets and old values are detached.

    Parameters
    ----------
    values : Tensor
        Critic values, shape `[batch, positions]`.
    returns : Tensor
        Regression targets, same shape.
    mask : Tensor
        Boolean tensor of the same shape with at least one selected position
        per row.
    old_values : Tensor or None, default None
        Critic values recorded when the targets were computed, same shape.
    clip : float, default 0.2
        Nonnegative clipping radius, used only with `old_values`.

    Returns
    -------
    Tensor
        Scalar loss.

    Raises
    ------
    ValueError
        If `clip` is negative or nonfinite, or if the mask, targets, or old
        values are misaligned with `values`.
    TypeError
        If the selected values or targets are not floating point.
    """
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
    """Take one Quivers SVI step per batch on a scalar loss.

    Each call to `loss_fn` builds the current differentiable scalar. The QVR
    program in `lm/objectives.qvr.md` minimizes it as a single log-weight
    contribution with no latent sites. The caller controls dropout and which
    submodules are frozen. Passing an optimizer keeps its state across calls.

    Parameters
    ----------
    module : Model
        The module whose parameters are updated.
    batches : Iterable[Batch]
        Batches, each handed to `loss_fn` for one update.
    loss_fn : Callable[[Model, Batch], Tensor]
        Returns a differentiable floating scalar to minimize.
    optimizer : torch.optim.Optimizer or None, default None
        Optimizer to step. `None` creates AdamW without weight decay over the
        module's trainable parameters.
    learning_rate : float, default 1e-4
        Learning rate of the optimizer created when `optimizer` is `None`.

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step, in order.

    Raises
    ------
    ValueError
        If no optimizer is given and `learning_rate` is not positive and
        finite or the module has no trainable parameter, or if `loss_fn`
        returns anything other than a differentiable floating scalar tensor.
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
