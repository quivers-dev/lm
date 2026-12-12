"""Independent scalar calculations for training losses, masking, and updates."""

import math

import pytest
import torch

from qvr_lm import objectives as O


def real(values, *, grad=False):
    return torch.tensor(values, dtype=torch.float64, requires_grad=grad)


@pytest.mark.parametrize("gap", [-1000.0, -3.0, 0.0, 2.5, 1000.0])
def test_reward_against_scalar_logistic(gap):
    chosen, rejected = real([gap], grad=True), real([0], grad=True)
    loss = O.pairwise_reward_loss(chosen, rejected)
    expected = max(-gap, 0) + math.log1p(math.exp(-abs(gap)))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    probability = (
        1 / (1 + math.exp(-gap)) if gap >= 0 else math.exp(gap) / (1 + math.exp(gap))
    )
    assert chosen.grad.item() == pytest.approx(probability - 1)
    assert rejected.grad.item() == pytest.approx(1 - probability)


@pytest.mark.parametrize("method", ["dpo", "ipo", "hinge"])
def test_preference_scale_and_detached_reference(method):
    c, r, rc, rr = (real([v], grad=True) for v in (-1, -4, -3, -2))
    beta = 0.2
    gap = 4.0
    expected = {
        "dpo": math.log1p(math.exp(-beta * gap)),
        "ipo": (gap - 1 / (2 * beta)) ** 2,
        "hinge": max(0, 1 - beta * gap),
    }
    loss = O.preference_loss(c, r, rc, rr, beta=beta, method=method)
    assert loss.item() == pytest.approx(expected[method])
    loss.backward()
    assert c.grad.item() == -r.grad.item()
    assert rc.grad is None and rr.grad is None


@pytest.mark.parametrize("baseline", [-0.5, 0.4])
def test_unpaired_kto_feedback(baseline):
    policy, reference = real([-1, -3], grad=True), real([-2, -2], grad=True)
    kl = real(baseline, grad=True)
    positive = torch.tensor([True, False])
    loss = O.kto_loss(policy, reference, positive, kl, beta=0.5, undesirable_weight=2)
    costs = []
    for ratio, sign, weight in [(1, 1, 1), (-1, -1, 2)]:
        costs.append(weight / (1 + math.exp(sign * 0.5 * (ratio - max(baseline, 0)))))
    assert loss.item() == pytest.approx(sum(costs) / len(costs))
    loss.backward()
    assert policy.grad[0] < 0 < policy.grad[1]
    assert reference.grad is None and kl.grad is None


def test_distillation_kl_direction_temperature_and_mask_gradient():
    nan = float("nan")
    student = real([[[0, 2 * math.log(3)], [nan, nan]]], grad=True)
    teacher = real([[[0, 0], [nan, nan]]], grad=True)
    mask = torch.tensor([[True, False]])
    loss = O.distillation_loss(student, teacher, mask, temperature=2)
    assert loss.item() == pytest.approx(4 * (0.5 * math.log(2) + 0.5 * math.log(2 / 3)))
    loss.backward()
    torch.testing.assert_close(student.grad, real([[[-0.5, 0.5], [0, 0]]]))
    assert teacher.grad is None


def test_zero_mass_teacher_tokens_contribute_zero_to_kl():
    logits = real([[[0, -torch.inf]]], grad=True)
    loss = O.distillation_loss(logits, logits, torch.tensor([[True]]))
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_group_baselines_are_within_prompt_and_detached():
    rewards = real([[1, 1, 4], [100, 100, 100]], grad=True)
    torch.testing.assert_close(
        O.group_advantages(rewards, method="rloo"), real([[-1.5, -1.5, 3], [0, 0, 0]])
    )
    expected = real([[-1 / 2**0.5, -1 / 2**0.5, 2**0.5], [0, 0, 0]])
    advantages = O.group_advantages(rewards)
    torch.testing.assert_close(advantages, expected)
    assert not advantages.requires_grad


def test_ppo_clips_in_the_direction_of_the_advantage():
    ratios = torch.tensor([[1.5, 1.5, 0.5], [0.5, 1.0, 1.0]], dtype=torch.float64)
    behavior = real([[-2] * 3, [-2] * 3], grad=True)
    current = (behavior.detach() + ratios.log()).requires_grad_()
    mask = torch.tensor([[True, True, True], [True, False, False]])
    adv = real([[2, -2, 2], [-2, float("nan"), float("nan")]], grad=True)
    gains = [2.4, -3.0, 1.0, -1.6]
    assert O.policy_loss(current, behavior, adv, mask).item() == pytest.approx(
        -sum(gains) / 4
    )
    loss = O.policy_loss(current, behavior, adv, mask, reduction="sequence")
    assert loss.item() == pytest.approx(-(sum(gains[:3]) / 3 + gains[3]) / 2)
    loss.backward()
    torch.testing.assert_close(current.grad, real([[0, 3 / 6, -1 / 6], [0, 0, 0]]))
    assert behavior.grad is None and adv.grad is None


def test_clipped_positive_advantage_avoids_overflow():
    log_probs = real([[0.0]], grad=True)
    loss = O.policy_loss(
        log_probs, real([[-1000]]), real([1.0]), torch.tensor([[True]])
    )
    assert loss.item() == pytest.approx(-1.2)
    loss.backward()
    assert log_probs.grad.item() == 0


def test_on_policy_advantage_weights_whole_completions():
    scores = real([[-1, -2], [-4, float("nan")]], grad=True)
    adv = real([2, -1], grad=True)
    loss = O.reinforce_loss(scores, adv, torch.tensor([[True, True], [True, False]]))
    assert loss.item() == 1
    loss.backward()
    torch.testing.assert_close(scores.grad, real([[-1, -1], [0.5, 0]]))
    assert adv.grad is None


def test_value_clip_uses_larger_error_and_fixed_critic_targets():
    values, old, target = (real([v], grad=True) for v in ([1, 3], [0, 1], [3, 1]))
    mask = torch.tensor([[True, True]])
    loss = O.value_loss(values, target, mask, old_values=old, clip=0.5)
    assert loss.item() == pytest.approx((2.5**2 + 2.0**2) / 4)
    loss.backward()
    torch.testing.assert_close(values.grad, real([[0, 1]]))
    assert old.grad is None and target.grad is None


def test_gae_handles_terminal_and_truncated_responses():
    mask = torch.tensor([[False, True, True], [True, False, False]])
    nan = float("nan")
    values = real([[nan, 2, 3], [4, nan, nan]], grad=True)
    rewards = real([[nan, 1, 10], [2, nan, nan]], grad=True)
    adv, targets = O.generalized_advantages(
        rewards, values, mask, gamma=0.5, gae_lambda=0.5, bootstrap=real([0, 8])
    )
    torch.testing.assert_close(adv, real([[0, 0.5 + 0.25 * 7, 7], [2, 0, 0]]))
    torch.testing.assert_close(targets, real([[0, 4.25, 10], [6, 0, 0]]))
    assert not adv.requires_grad and not targets.requires_grad


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: O.pairwise_reward_loss(real([1, 2]), real([1])), "shape"),
        (lambda: O.preference_loss(*[real([0])] * 4, beta=0), "beta"),
        (
            lambda: O.preference_loss(*[real([0])] * 4, method="typo"),
            "unknown preference",
        ),
        (lambda: O.kto_loss(real([0]), real([0]), real([1]), real(1)), "boolean"),
        (lambda: O.group_advantages(real([[1]])), "at least two"),
        (lambda: O.group_advantages(real([[1, torch.nan]])), "finite"),
        (
            lambda: O.distillation_loss(
                real([[[0]]]), real([[[0]]]), torch.tensor([[False]])
            ),
            "selected",
        ),
        (
            lambda: O.distillation_loss(
                real([[[0, 0]]]), real([[[0]]]), torch.tensor([[True]])
            ),
            "shape",
        ),
        (
            lambda: O.policy_loss(
                real([[0]]), real([[0]]), real([1]), torch.tensor([[True]]), clip=1
            ),
            "clip",
        ),
        (
            lambda: O.generalized_advantages(
                real([[0, 0, 0]]),
                real([[0, 0, 0]]),
                torch.tensor([[True, False, True]]),
            ),
            "contiguous",
        ),
    ],
)
def test_invalid_objective_arguments(call, error):
    with pytest.raises(ValueError, match=error):
        call()


def test_quivers_minimizes_arbitrary_scalar_and_reuses_optimizer_state():
    module = torch.nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        module.weight.zero_()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1, momentum=0.5)

    def criterion(model, target):
        return (model(real([1.0])).squeeze() - target).square()

    assert O.optimize(module, [1.0], criterion, optimizer=optimizer) == pytest.approx(
        [1.0]
    )
    assert module.weight.item() == pytest.approx(0.2)
    assert O.optimize(module, [1.0], criterion, optimizer=optimizer) == pytest.approx(
        [0.64]
    )
    assert module.weight.item() == pytest.approx(0.46)

    with pytest.raises(ValueError, match="nonfinite"):
        O.optimize(module, [float("inf")], criterion, optimizer=optimizer)
    assert module.weight.item() == pytest.approx(0.46)
