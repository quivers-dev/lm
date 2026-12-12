"""Marginal likelihoods and estimation for user-defined joint and energy models."""

from dataclasses import dataclass
from math import log

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .distributions import _distinct, _scores
from .objectives import optimize


def _log_values(values):
    values = tuple(values)
    if not values:
        raise ValueError("expected at least one log weight")
    if any(
        not isinstance(v, Tensor) or v.ndim != 0 or not v.is_floating_point()
        for v in values
    ):
        raise TypeError("expected scalar floating tensor log weights")
    result = torch.stack(values)
    if result.isnan().any() or result.isposinf().any():
        raise ValueError("log weights must be finite or negative infinity")
    return result


def marginal_log_mass(log_joint, observation, latents):
    """Exactly marginalize an exhaustive collection of distinct latent states."""
    states = _distinct(latents)
    if not states:
        return torch.tensor(-torch.inf)
    terms = _log_values(log_joint(observation, z) for z in states)
    if terms.isneginf().all():
        return terms.new_full((), -torch.inf)
    return terms.logsumexp(0)


@dataclass(frozen=True)
class ImportanceEstimate:
    log_mean_weight: Tensor
    normalized_weights: Tensor
    effective_sample_size: Tensor


def importance_estimate(log_joint, observation, proposals):
    """One log mean weight and posterior weights for supplied (sample, log q) pairs.

    Draw independently from q(z | observation). For gradients to q, use a
    reparameterized sampler or a separate score-function estimator.
    """
    pairs = tuple(proposals)
    joint = _log_values(log_joint(observation, z) for z, _ in pairs)
    proposal = _log_values(log_q for _, log_q in pairs).to(joint)
    if not proposal.isfinite().all():
        raise ValueError("each proposal draw must have finite log density")
    weights = joint - proposal
    if weights.isneginf().all():
        raise ValueError("all importance weights are zero")
    normalized = weights.softmax(0)
    return ImportanceEstimate(
        weights.logsumexp(0) - log(len(pairs)),
        normalized,
        normalized.square().sum().reciprocal(),
    )


def fit_latent(
    model, batches, propose, *, draws=1, generator=None, **optimizer_options
):
    """Fit model.log_joint(word, latent) with a fixed proposal and an IW bound.

    propose(word, generator) draws one latent and returns it with its log
    proposal density. Each word is weighted equally across the corpus batch.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")

    def loss(module, words):
        estimates = []
        for word in words:
            with torch.no_grad():
                proposals = [propose(word, generator) for _ in range(draws)]
            estimates.append(
                importance_estimate(module.log_joint, word, proposals).log_mean_weight
            )
        if not estimates:
            raise ValueError("expected a nonempty batch of strings")
        return -torch.stack(estimates).mean()

    return optimize(model, batches, loss, **optimizer_options)


class NoiseContrastiveModel(nn.Module):
    """Whole-string log weights with a fitted global log partition function."""

    def __init__(self, log_weight):
        super().__init__()
        self.log_weight = log_weight
        self.log_partition = nn.Parameter(torch.zeros(()))

    def loss(self, observations, noise_draws, noise_model):
        """Binary classification loss with the empirical noise-to-data class prior."""
        observed, sampled = tuple(observations), tuple(noise_draws)
        if not observed or not sampled:
            raise ValueError("NCE requires both data and independent noise draws")
        words = observed + sampled
        scores = _log_values(self.log_weight(w) for w in words) - self.log_partition
        with torch.no_grad():
            noise = _scores(noise_model, words).to(scores)
        if not noise.isfinite().all():
            raise ValueError("the noise law must cover the observations and draws")
        if not scores[: len(observed)].isfinite().all():
            raise ValueError("the model must support the observed strings")
        odds = scores - noise - log(len(sampled) / len(observed))
        return torch.cat(
            (F.softplus(-odds[: len(observed)]), F.softplus(odds[len(observed) :]))
        ).mean()

    def fit(
        self,
        batches,
        noise_model,
        *,
        noise_per_word=1,
        generator=None,
        **optimizer_options,
    ):
        if type(noise_per_word) is not int or noise_per_word < 1:
            raise ValueError("noise_per_word must be a positive integer")

        def loss(model, words):
            words = tuple(words)
            with torch.no_grad():
                draws = [
                    noise_model.sample(generator=generator)
                    for _ in range(len(words) * noise_per_word)
                ]
            return model.loss(words, draws, noise_model)

        return optimize(self, batches, loss, **optimizer_options)
