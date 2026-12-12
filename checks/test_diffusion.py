from itertools import product

import pytest
import torch
from torch import nn

from qvr_lm.diffusion import MaskDiffusionLM


class ContextDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.75, dtype=torch.float64))

    def forward(self, noisy, t):
        logits = self.weight * ((noisy == 0).sum() - (noisy == 1).sum() + 0.2 * t)
        return torch.stack((logits, -logits)).expand(len(noisy), -1)


def model(betas=(0.5, 1.0)):
    return MaskDiffusionLM(ContextDenoiser(), 2, 2, betas).double()


def test_marginal_sums_all_four_reveal_orders():
    lm = model()
    assert lm.reveal[1:] == [1, 0.5]
    mass = lm.log_mass((0, 1)).exp()

    def prob(noisy, t, pos, token):
        return lm.denoiser(torch.tensor(noisy), t).softmax(-1)[pos, token]

    both_late = prob([2, 2], 1, 0, 0) * prob([2, 2], 1, 1, 1)
    left_first = prob([2, 2], 2, 0, 0) * prob([0, 2], 1, 1, 1)
    right_first = prob([2, 2], 2, 1, 1) * prob([2, 1], 1, 0, 0)
    both_early = prob([2, 2], 2, 0, 0) * prob([2, 2], 2, 1, 1)
    assert mass.item() == pytest.approx(
        (both_late + left_first + right_first + both_early).item() / 12
    )
    mass.backward()
    assert lm.denoiser.weight.grad.abs() > 0 and lm.length_logits.grad[2] > 0


def test_variable_length_mass_agrees_with_samples():
    lm = model()
    for n in range(3):
        total = sum(lm.log_mass(w).exp().item() for w in product(range(2), repeat=n))
        assert total == pytest.approx(1 / 3)
    generator = torch.Generator().manual_seed(21)
    draws = [lm.sample(generator=generator) for _ in range(2000)]
    assert draws.count((0, 0)) / len(draws) == pytest.approx(
        lm.log_mass((0, 0)).exp().item(), abs=0.025
    )
    assert all(0 <= t < 2 for w in draws for t in w)


def test_one_step_bound_is_exact_and_longer_sequences_train_without_path_sum():
    lm = model((1.0,))
    words = [(), (1, 0), (0, 1)]
    assert lm.variational_loss(words).item() == pytest.approx(
        -sum(lm.log_mass(w).item() for w in words) / 3
    )
    many = MaskDiffusionLM(
        ContextDenoiser(), 2, 10, (0.25, 1), exact_budget=10
    ).double()
    word = (0,) * 10
    with pytest.raises(ValueError, match="exact_budget"):
        many.log_mass(word)
    many.fit(
        [[word]] * 3, generator=torch.Generator().manual_seed(1), learning_rate=0.1
    )
    assert many.length_logits[10] > 0
    assert many.log_mass((0,) * 11).isneginf()
    assert many.variational_loss([()]).item() == pytest.approx(
        -many.log_mass(()).item()
    )


@pytest.mark.parametrize("betas", [(), (0.5,), (1.0, 1.0), (0.0, 1.0), (-0.5, 1.0)])
def test_invalid_corruption_schedules(betas):
    with pytest.raises(ValueError):
        model(betas)
