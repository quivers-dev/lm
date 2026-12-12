"""Inference and estimation from the probability or sampler of a complete string."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import torch
from torch import Tensor, nn

from .model import evaluating, evaluation_mode
from .objectives import optimize, preference_loss


class StringScorer[Word](Protocol):
    def log_mass(self, word: Word) -> Tensor: ...


class StringSampler[Word](Protocol):
    def sample(self, *, generator: torch.Generator | None = None) -> Word: ...


def _log_mass(model, word):
    value = model.log_mass(word)
    if (
        not isinstance(value, Tensor)
        or value.ndim != 0
        or not value.is_floating_point()
    ):
        raise TypeError("log_mass must return a scalar floating tensor")
    if torch.isnan(value) or value > 1e-5:
        raise ValueError("expected the log probability of one complete string")
    return value


def _distinct(outcomes):
    words = tuple(outcomes)
    if len(set(words)) != len(words):
        raise ValueError("each alternative must be a distinct hashable outcome")
    return words


def _scores(model, words):
    words = tuple(words)
    if not words:
        raise ValueError("expected at least one observation")
    return torch.stack([_log_mass(model, word) for word in words])


def event_log_mass[Word](
    model: StringScorer[Word], alternatives: Iterable[Word]
) -> Tensor:
    """Sum distinct complete-string probabilities, e.g. alternative tokenizations."""
    words = _distinct(alternatives)
    if not words:
        return torch.tensor(-torch.inf)
    scores = _scores(model, words)
    if scores.isneginf().all():
        return scores.new_full((), -torch.inf)
    return scores.logsumexp(0)


def conditional_log_probs[Word](
    model: StringScorer[Word], alternatives: Sequence[Word]
) -> Tensor:
    """Condition on membership in a nonempty finite set, preserving its order."""
    scores = _scores(model, _distinct(alternatives))
    if scores.isneginf().all():
        raise ValueError("conditioning event has zero probability")
    return scores.log_softmax(0)


class FiniteLanguageModel(nn.Module):
    """Normalize whole-string scores over a declared finite support.

    With no scorer, fit one logit per string. A callable scorer maps a word
    to one scalar tensor. Pass an nn.Module to register its parameters.
    """

    def __init__(self, words, scorer=None):
        super().__init__()
        self.words = _distinct(words)
        if not self.words:
            raise ValueError("a language model needs nonempty support")
        self.index = {word: i for i, word in enumerate(self.words)}
        self.scorer = scorer
        self.logits = (
            nn.Parameter(torch.zeros(len(self.words))) if scorer is None else None
        )

    def log_probs(self):
        logits = (
            self.logits
            if self.scorer is None
            else torch.stack([self.scorer(w) for w in self.words])
        )
        if logits.shape != (len(self.words),) or not logits.is_floating_point():
            raise ValueError(
                "the scorer must return one floating log weight per string"
            )
        if logits.isnan().any() or logits.isposinf().any() or logits.isneginf().all():
            raise ValueError("finite support must have a finite positive normalizer")
        return logits.log_softmax(0)

    def log_mass(self, word):
        scores = self.log_probs()
        index = self.index.get(word)
        return scores.new_full((), -torch.inf) if index is None else scores[index]

    @torch.no_grad()
    def sample(self, *, generator=None):
        weights = self.log_probs().exp()
        return self.words[torch.multinomial(weights, 1, generator=generator).item()]


class Mixture(nn.Module):
    """Draw one component for the whole string and marginalize it when scoring."""

    def __init__(self, components):
        super().__init__()
        self.components = nn.ModuleList(components)
        if not self.components:
            raise ValueError("a mixture needs at least one component")
        self.logits = nn.Parameter(torch.zeros(len(self.components)))

    def log_mass(self, word):
        masses = torch.stack(
            [_log_mass(component, word) for component in self.components]
        )
        if masses.isneginf().all():
            return masses.new_full((), -torch.inf)
        return (self.logits.log_softmax(0) + masses).logsumexp(0)

    @torch.no_grad()
    def sample(self, *, generator=None):
        index = torch.multinomial(self.logits.softmax(0), 1, generator=generator).item()
        return self.components[index].sample(generator=generator)


def corpus_loss(model, words):
    """Mean negative log probability in nats per complete string."""
    return -_scores(model, words).mean()


def fit_strings(model, batches, **optimizer_options):
    """Maximum likelihood under any differentiable complete-string scorer."""

    def loss(module, words):
        value = corpus_loss(module, words)
        if not value.isfinite():
            raise ValueError("an observed string has zero probability under the model")
        return value

    return optimize(model, batches, loss, **optimizer_options)


@dataclass(frozen=True)
class Preference[Word]:
    chosen: Word
    rejected: Word


def _fixed(model):
    return evaluating(model) if isinstance(model, nn.Module) else torch.no_grad()


def _reference_parameters(model, reference):
    policy_ids = {id(p) for p in model.parameters()}
    shared = isinstance(reference, nn.Module) and any(
        id(p) in policy_ids for p in reference.parameters()
    )
    if model is reference or shared:
        raise ValueError("use a fixed reference with independent parameters")


def fit_preferences(
    model, reference, batches, *, beta=0.1, method="dpo", **optimizer_options
):
    """DPO or hinge on whole strings, with one fixed reference score per outcome."""
    _reference_parameters(model, reference)
    if method not in ("dpo", "hinge"):
        raise ValueError("whole-string preference methods are dpo and hinge")

    def loss(policy, comparisons):
        pairs = tuple(comparisons)
        chosen = [p.chosen for p in pairs]
        rejected = [p.rejected for p in pairs]
        with _fixed(reference):
            ref_chosen = _scores(reference, chosen)
            ref_rejected = _scores(reference, rejected)
        chosen_logs = _scores(policy, chosen)
        rejected_logs = _scores(policy, rejected)
        values = (
            chosen_logs,
            rejected_logs,
            ref_chosen.to(chosen_logs),
            ref_rejected.to(rejected_logs),
        )
        if any(not x.isfinite().all() for x in values):
            raise ValueError("both policies must support each compared string")
        return preference_loss(*values, beta=beta, method=method)

    return optimize(model, batches, loss, **optimizer_options)


def fit_rewards[Word](
    model,
    reward: Callable[[Word], float],
    *,
    steps: int,
    samples_per_step: int,
    generator=None,
    **optimizer_options,
):
    """On-policy whole-string REINFORCE with a leave-one-out reward baseline."""
    if (
        type(steps) is not int
        or type(samples_per_step) is not int
        or steps < 1
        or samples_per_step < 2
    ):
        raise ValueError(
            "expected at least one update and two independent draws per update"
        )

    def loss(policy, _):
        with torch.no_grad():
            draws = tuple(
                policy.sample(generator=generator) for _ in range(samples_per_step)
            )
            rewards = [float(reward(word)) for word in draws]
        if not all(isfinite(r) for r in rewards):
            raise ValueError("rewards must be finite")
        scores = _scores(policy, draws)
        if not scores.isfinite().all():
            raise ValueError("the scorer must assign positive mass to its own draws")
        values = scores.new_tensor(rewards)
        offsets = values - values[0]
        advantages = (offsets - offsets.mean()) * (
            samples_per_step / (samples_per_step - 1)
        )
        return -(advantages * scores).mean()

    with evaluation_mode(model):
        return optimize(model, range(steps), loss, **optimizer_options)


@torch.no_grad()
def estimate_event[Word](
    model: StringSampler[Word],
    predicate: Callable[[Word], bool],
    *,
    samples,
    generator=None,
):
    """Return the number of successes and trials for a sampling-only model."""
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    hits = sum(
        bool(predicate(model.sample(generator=generator))) for _ in range(samples)
    )
    return hits, samples


def fit_rankings(model, reference, batches, *, beta=0.1, **optimizer_options):
    """Listwise direct preference optimization with best-to-worst rankings."""
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    _reference_parameters(model, reference)

    def loss(policy, rankings):
        losses = []
        for ranking in rankings:
            words = _distinct(ranking)
            if len(words) < 2:
                raise ValueError("a ranking needs at least two distinct outcomes")
            current = _scores(policy, words)
            with _fixed(reference):
                fixed = _scores(reference, words).to(current)
            if not (current.isfinite().all() and fixed.isfinite().all()):
                raise ValueError("both models must support every ranked outcome")
            rewards = beta * (current - fixed)
            denominators = rewards.flip([0]).logcumsumexp(0).flip([0])
            losses.append((denominators[:-1] - rewards[:-1]).sum())
        if not losses:
            raise ValueError("a training batch needs at least one ranking")
        return torch.stack(losses).mean()

    return optimize(model, batches, loss, **optimizer_options)


def distill_strings(
    student, teacher, *, steps, samples_per_step, generator=None, **optimizer_options
):
    """Fit a student's string probabilities to independent samples from a fixed teacher."""
    if (
        type(steps) is not int
        or steps < 1
        or type(samples_per_step) is not int
        or samples_per_step < 1
    ):
        raise ValueError("steps and samples_per_step must be positive integers")
    _reference_parameters(student, teacher)

    def batches():
        for _ in range(steps):
            with _fixed(teacher):
                words = tuple(
                    teacher.sample(generator=generator) for _ in range(samples_per_step)
                )
            yield words

    return fit_strings(student, batches(), **optimizer_options)


@dataclass(frozen=True)
class ConditionalExample[Context, Word]:
    context: Context
    word: Word


@dataclass(frozen=True)
class ConditionalPreference[Context, Word]:
    context: Context
    chosen: Word
    rejected: Word


def fit_conditionals(model, batches, given, **optimizer_options):
    """Fit distinct source-conditioned outcome distributions with shared parameters.

    given(module, context) returns a scorer referencing the module's current
    parameters. Each ConditionalExample contributes one target to the loss.
    """

    def loss(module, examples):
        terms = [_log_mass(given(module, row.context), row.word) for row in examples]
        if not terms or not torch.stack(terms).isfinite().all():
            raise ValueError(
                "expected a nonempty batch of supported conditional outcomes"
            )
        return -torch.stack(terms).mean()

    return optimize(model, batches, loss, **optimizer_options)


def fit_conditional_preferences(
    model, reference, batches, given, *, beta=0.1, method="dpo", **optimizer_options
):
    """Fit direct preferences within context using exact conditional string scores."""
    _reference_parameters(model, reference)
    if method not in ("dpo", "hinge"):
        raise ValueError("whole-string preference methods are dpo and hinge")

    def scores(module, pairs):
        chosen, rejected = [], []
        for pair in pairs:
            distribution = given(module, pair.context)
            chosen.append(_log_mass(distribution, pair.chosen))
            rejected.append(_log_mass(distribution, pair.rejected))
        return torch.stack(chosen), torch.stack(rejected)

    def loss(policy, comparisons):
        pairs = tuple(comparisons)
        if not pairs:
            raise ValueError("expected a nonempty batch of conditional preferences")
        chosen, rejected = scores(policy, pairs)
        with _fixed(reference):
            fixed_c, fixed_r = scores(reference, pairs)
        values = (chosen, rejected, fixed_c.to(chosen), fixed_r.to(rejected))
        if any(not v.isfinite().all() for v in values):
            raise ValueError("both policies must support each conditional comparison")
        return preference_loss(*values, beta=beta, method=method)

    return optimize(model, batches, loss, **optimizer_options)
