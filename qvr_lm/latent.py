"""Marginal likelihoods and estimation for user-defined joint and energy models."""

from dataclasses import dataclass
from math import log

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .distributions import _distinct, _scores
from .objectives import optimize


def _log_values(values):
    """Stack scalar log weights into one tensor after validating them.

    Parameters
    ----------
    values : Iterable[Tensor]
        Scalar floating tensors, at least one.

    Returns
    -------
    Tensor
        One-dimensional tensor of the values in order.

    Raises
    ------
    ValueError
        If there is no value, or a value is NaN or positive infinity.
    TypeError
        If a value is not a scalar floating tensor.
    """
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
    """Marginalize an exhaustive collection of distinct latent states exactly.

    The value is `log sum_z p(observation, z)` over the listed states, which
    equals the marginal log probability when the list covers every latent
    state of positive joint probability.

    Parameters
    ----------
    log_joint : Callable[[Observation, Latent], Tensor]
        Returns the scalar floating joint log probability, in nats.
    observation : Observation
        The observed value.
    latents : Iterable[Latent]
        Distinct hashable latent states.

    Returns
    -------
    Tensor
        Scalar log probability in nats. It is negative infinity when there is
        no state or every term is negative infinity.

    Raises
    ------
    ValueError
        If two states are equal, or a term is NaN or positive infinity.
    TypeError
        If a term is not a scalar floating tensor.
    """
    states = _distinct(latents)
    if not states:
        return torch.tensor(-torch.inf)
    terms = _log_values(log_joint(observation, z) for z in states)
    if terms.isneginf().all():
        return terms.new_full((), -torch.inf)
    return terms.logsumexp(0)


@dataclass(frozen=True)
class ImportanceEstimate:
    """Summary of one self-normalized importance-sampling estimate.

    Attributes
    ----------
    log_mean_weight : Tensor
        Scalar `log((1 / K) * sum_k w_k)` with `w_k = p(x, z_k) / q(z_k)`, an
        estimate of the marginal log probability whose expectation is a lower
        bound on it.
    normalized_weights : Tensor
        Posterior weights `w_k / sum_j w_j`, shape `[K]`.
    effective_sample_size : Tensor
        Scalar `1 / sum_k normalized_weights[k] ** 2`.
    """

    log_mean_weight: Tensor
    normalized_weights: Tensor
    effective_sample_size: Tensor


def importance_estimate(log_joint, observation, proposals):
    """Estimate a marginal likelihood from proposal draws and their densities.

    The draws should be independent samples from `q(z | observation)`. For
    gradients with respect to `q`, use a reparameterized sampler or a
    separate score-function estimator.

    Parameters
    ----------
    log_joint : Callable[[Observation, Latent], Tensor]
        Returns the scalar floating joint log probability, in nats.
    observation : Observation
        The observed value.
    proposals : Iterable[tuple[Latent, Tensor]]
        Pairs of a latent draw and its scalar log proposal density.

    Returns
    -------
    ImportanceEstimate
        The log mean weight, the normalized weights, and the effective sample
        size.

    Raises
    ------
    ValueError
        If there is no proposal, a joint term is NaN or positive infinity, a
        proposal density is nonfinite, or every importance weight is zero.
    TypeError
        If a joint term or a proposal density is not a scalar floating tensor.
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
    """Fit a latent-variable model with a fixed proposal.

    Each batch contributes one update on the negative importance-weighted
    bound, averaged with equal weight over its strings:

        -mean_w log((1 / K) * sum_k p(w, z_k) / q(z_k | w))

    with `K = draws`. The proposal draws are made without gradients.

    Parameters
    ----------
    model : torch.nn.Module
        A module providing a differentiable `log_joint(word, latent)`.
    batches : Iterable[Iterable[Word]]
        Batches of observed strings.
    propose : Callable[[Word, torch.Generator | None], tuple[Latent, Tensor]]
        `propose(word, generator)` draws one latent and returns it with its
        scalar log proposal density.
    draws : int, default 1
        Number of proposal draws per string.
    generator : torch.Generator or None, default None
        Passed to `propose`.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If `draws` is not a positive `int`, a batch is empty, an importance
        estimate is undefined, or no optimizer can be built.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("draws must be a positive integer")

    def loss(module, words):
        """Evaluate the negative importance-weighted bound on one batch.

        Parameters
        ----------
        module : torch.nn.Module
            The model being fitted.
        words : Iterable[Word]
            One batch of observed strings.

        Returns
        -------
        Tensor
            Scalar mean of the negative log mean importance weight.

        Raises
        ------
        ValueError
            If the batch is empty or an importance estimate is undefined.
        """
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
    """Whole-string log weights with a fitted global log partition function.

    The model's log probability of a string `w` is
    `log_weight(w) - log_partition`, and normalization is learned by noise
    contrastive estimation.

    Parameters
    ----------
    log_weight : Callable[[Word], Tensor]
        Maps a string to a scalar floating unnormalized log weight. Pass a
        `torch.nn.Module` to register its parameters.

    Attributes
    ----------
    log_weight : Callable[[Word], Tensor]
        The unnormalized scorer.
    log_partition : torch.nn.Parameter
        Scalar estimate of the log normalizer, initialized to zero.
    """

    def __init__(self, log_weight):
        """Store the scorer and create the log-partition parameter.

        Parameters
        ----------
        log_weight : Callable[[Word], Tensor]
            Maps a string to a scalar floating unnormalized log weight.
        """
        super().__init__()
        self.log_weight = log_weight
        self.log_partition = nn.Parameter(torch.zeros(()))

    def loss(self, observations, noise_draws, noise_model):
        """Compute the noise-contrastive binary classification loss.

        For a string `w`, the log odds that it is data and not noise are

            log_weight(w) - log_partition - log q(w) - log(n_noise / n_data)

        with `q` the noise distribution, so the class prior is the empirical ratio
        of noise to data. The loss is the mean, over all data and noise strings,
        of `softplus(-odds)` for data and `softplus(odds)` for noise. The noise
        scores carry no gradient.

        Parameters
        ----------
        observations : Iterable[Word]
            Observed strings, at least one.
        noise_draws : Iterable[Word]
            Independent draws from the noise distribution, at least one.
        noise_model : StringScorer
            The noise distribution, which must give every listed string positive
            probability.

        Returns
        -------
        Tensor
            Scalar loss.

        Raises
        ------
        ValueError
            If either collection is empty, a log weight is NaN or positive
            infinity, the noise distribution gives a string zero probability, or
            the model gives an observation zero weight.
        TypeError
            If a log weight or noise score is not a scalar floating tensor.
        """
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
        """Fit the weights and the log partition by noise contrastive estimation.

        Each batch contributes one update, with `noise_per_word` fresh noise draws
        per observed string.

        Parameters
        ----------
        batches : Iterable[Iterable[Word]]
            Batches of observed strings.
        noise_model : StringScorer and StringSampler
            The noise distribution, used for both sampling and scoring.
        noise_per_word : int, default 1
            Number of noise draws per observed string.
        generator : torch.Generator or None, default None
            Source of randomness for the noise draws.
        **optimizer_options
            Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

        Returns
        -------
        tuple[float, ...]
            The value reported by the SVI driver for each step.

        Raises
        ------
        ValueError
            If `noise_per_word` is not a positive `int`, a batch is empty, a loss
            is undefined, or no optimizer can be built.
        """
        if type(noise_per_word) is not int or noise_per_word < 1:
            raise ValueError("noise_per_word must be a positive integer")

        def loss(model, words):
            """Draw noise for one batch and evaluate the contrastive loss.

            Parameters
            ----------
            model : NoiseContrastiveModel
                The model being fitted.
            words : Iterable[Word]
                One batch of observed strings.

            Returns
            -------
            Tensor
                Scalar noise-contrastive loss.
            """
            words = tuple(words)
            with torch.no_grad():
                draws = [
                    noise_model.sample(generator=generator)
                    for _ in range(len(words) * noise_per_word)
                ]
            return model.loss(words, draws, noise_model)

        return optimize(self, batches, loss, **optimizer_options)
