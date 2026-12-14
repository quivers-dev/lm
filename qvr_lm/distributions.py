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
    """Structural type of a model that scores complete strings."""

    def log_mass(self, word: Word) -> Tensor:
        """Compute the log probability of one complete string.

        Parameters
        ----------
        word : Word
            A complete string in the model's representation.

        Returns
        -------
        Tensor
            Scalar floating log probability in nats, at most zero. Negative
            infinity marks a string outside the support.
        """
        ...


class StringSampler[Word](Protocol):
    """Structural type of a model that draws complete strings."""

    def sample(self, *, generator: torch.Generator | None = None) -> Word:
        """Draw one complete string.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness.

        Returns
        -------
        Word
            One string from the model's distribution.
        """
        ...


def _log_mass(model, word):
    """Score a string and check that the result is a log probability.

    Parameters
    ----------
    model : StringScorer
        The scorer to query.
    word : Word
        A complete string.

    Returns
    -------
    Tensor
        The scalar floating tensor returned by `model.log_mass(word)`, in
        nats.

    Raises
    ------
    TypeError
        If the result is not a scalar floating tensor.
    ValueError
        If the result is NaN or exceeds zero by more than `1e-5`.
    """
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
    """Collect outcomes into a tuple and require them to be distinct.

    Parameters
    ----------
    outcomes : Iterable[Hashable]
        Candidate outcomes.

    Returns
    -------
    tuple
        The outcomes in their original order.

    Raises
    ------
    ValueError
        If two outcomes are equal.
    """
    words = tuple(outcomes)
    if len(set(words)) != len(words):
        raise ValueError("each alternative must be a distinct hashable outcome")
    return words


def _scores(model, words):
    """Score a nonempty collection of strings.

    Parameters
    ----------
    model : StringScorer
        The scorer to query.
    words : Iterable[Word]
        Complete strings.

    Returns
    -------
    Tensor
        Log probabilities in nats, shape `[len(words)]`, in input order.

    Raises
    ------
    ValueError
        If `words` is empty or a score is not a valid log probability.
    TypeError
        If a score is not a scalar floating tensor.
    """
    words = tuple(words)
    if not words:
        raise ValueError("expected at least one observation")
    return torch.stack([_log_mass(model, word) for word in words])


def event_log_mass[Word](
    model: StringScorer[Word], alternatives: Iterable[Word]
) -> Tensor:
    """Compute the log probability of a finite set of complete strings.

    The value is `log sum_w p(w)` over the distinct alternatives, for instance
    the alternative tokenizations of one text.

    Parameters
    ----------
    model : StringScorer[Word]
        The scorer to query.
    alternatives : Iterable[Word]
        Distinct hashable strings making up the event.

    Returns
    -------
    Tensor
        Scalar log probability in nats. It is negative infinity for an empty
        event or one whose members all have probability zero.

    Raises
    ------
    ValueError
        If two alternatives are equal or a score is not a valid log
        probability.
    TypeError
        If a score is not a scalar floating tensor.
    """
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
    """Condition the model on membership in a nonempty finite set.

    The value for alternative `w` is `log p(w) - log sum_v p(v)`, the sum
    ranging over the set.

    Parameters
    ----------
    model : StringScorer[Word]
        The scorer to query.
    alternatives : Sequence[Word]
        Distinct hashable strings.

    Returns
    -------
    Tensor
        Conditional log probabilities in nats, shape `[len(alternatives)]`, in
        input order.

    Raises
    ------
    ValueError
        If the set is empty, two alternatives are equal, the set has total
        probability zero, or a score is not a valid log probability.
    TypeError
        If a score is not a scalar floating tensor.
    """
    scores = _scores(model, _distinct(alternatives))
    if scores.isneginf().all():
        raise ValueError("conditioning event has zero probability")
    return scores.log_softmax(0)


class FiniteLanguageModel(nn.Module):
    """Normalize whole-string scores over a declared finite support.

    The probability of a string in the support is the softmax of its log
    weight over the support. Strings outside the support have probability
    zero. Without a scorer, one free logit per string is fitted.

    Parameters
    ----------
    words : Iterable[Hashable]
        The distinct strings of the support, which must be nonempty.
    scorer : Callable[[Word], Tensor] or None, default None
        Maps a string to a scalar floating log weight. Pass a `torch.nn.Module`
        to register its parameters with this model. `None` uses one trainable
        logit per string, initialized to zero.

    Attributes
    ----------
    words : tuple
        The support in declaration order.
    index : dict
        Maps each string to its position in `words`.
    scorer : Callable[[Word], Tensor] or None
        The log-weight function, if any.
    logits : torch.nn.Parameter or None
        The free logits of shape `[len(words)]` when there is no scorer.

    Raises
    ------
    ValueError
        If the support is empty or contains a repeated string.
    """

    def __init__(self, words, scorer=None):
        """Record the support and create free logits when no scorer is given.

        Parameters
        ----------
        words : Iterable[Hashable]
            The distinct strings of the support.
        scorer : Callable[[Word], Tensor] or None, default None
            Maps a string to a scalar floating log weight.

        Raises
        ------
        ValueError
            If the support is empty or contains a repeated string.
        """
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
        """Compute the normalized log probability of every string in the support.

        Returns
        -------
        Tensor
            Log probabilities in nats, shape `[len(words)]`, in support order.

        Raises
        ------
        ValueError
            If the log weights are not one floating value per string, contain NaN
            or positive infinity, or are all negative infinity.
        """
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
        """Compute the log probability of one string.

        Parameters
        ----------
        word : Hashable
            A string, inside or outside the support.

        Returns
        -------
        Tensor
            Scalar log probability in nats, negative infinity outside the support.

        Raises
        ------
        ValueError
            If the log weights do not define a distribution.
        """
        scores = self.log_probs()
        index = self.index.get(word)
        return scores.new_full((), -torch.inf) if index is None else scores[index]

    @torch.no_grad()
    def sample(self, *, generator=None):
        """Draw one string from the support without gradients.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness for `torch.multinomial`.

        Returns
        -------
        Word
            A string from the support.

        Raises
        ------
        ValueError
            If the log weights do not define a distribution.
        """
        weights = self.log_probs().exp()
        return self.words[torch.multinomial(weights, 1, generator=generator).item()]


class Mixture(nn.Module):
    """Mixture of whole-string models with trainable weights.

    One component is drawn for the whole string, and scoring marginalizes it:
    `p(w) = sum_k pi_k p_k(w)` with `pi = softmax(logits)`.

    Parameters
    ----------
    components : Iterable[torch.nn.Module]
        Nonempty collection of models providing `log_mass` and `sample`.

    Attributes
    ----------
    components : torch.nn.ModuleList
        The component models.
    logits : torch.nn.Parameter
        Mixture logits of shape `[len(components)]`, initialized to zero.

    Raises
    ------
    ValueError
        If there is no component.
    """

    def __init__(self, components):
        """Register the components and create uniform mixture logits.

        Parameters
        ----------
        components : Iterable[torch.nn.Module]
            Nonempty collection of models providing `log_mass` and `sample`.

        Raises
        ------
        ValueError
            If there is no component.
        """
        super().__init__()
        self.components = nn.ModuleList(components)
        if not self.components:
            raise ValueError("a mixture needs at least one component")
        self.logits = nn.Parameter(torch.zeros(len(self.components)))

    def log_mass(self, word):
        """Compute the marginal log probability of one string.

        Parameters
        ----------
        word : Word
            A complete string in the components' representation.

        Returns
        -------
        Tensor
            Scalar `logsumexp_k (log pi_k + log p_k(word))` in nats, or negative
            infinity when every component assigns probability zero.

        Raises
        ------
        TypeError
            If a component score is not a scalar floating tensor.
        ValueError
            If a component score is not a valid log probability.
        """
        masses = torch.stack(
            [_log_mass(component, word) for component in self.components]
        )
        if masses.isneginf().all():
            return masses.new_full((), -torch.inf)
        return (self.logits.log_softmax(0) + masses).logsumexp(0)

    @torch.no_grad()
    def sample(self, *, generator=None):
        """Draw a component, then one string from it, without gradients.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness shared by both draws.

        Returns
        -------
        Word
            One string from the chosen component.
        """
        index = torch.multinomial(self.logits.softmax(0), 1, generator=generator).item()
        return self.components[index].sample(generator=generator)


def corpus_loss(model, words):
    """Compute the mean negative log probability per complete string.

    Parameters
    ----------
    model : StringScorer
        The scorer to query.
    words : Iterable[Word]
        Observed strings, at least one.

    Returns
    -------
    Tensor
        Scalar `-mean_w log p(w)` in nats per string.

    Raises
    ------
    ValueError
        If `words` is empty or a score is not a valid log probability.
    TypeError
        If a score is not a scalar floating tensor.
    """
    return -_scores(model, words).mean()


def fit_strings(model, batches, **optimizer_options):
    """Fit a differentiable whole-string scorer by maximum likelihood.

    Each batch contributes one update on its mean negative log probability.

    Parameters
    ----------
    model : torch.nn.Module
        A module providing a differentiable `log_mass`.
    batches : Iterable[Iterable[Word]]
        Batches of observed strings.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If a batch is empty, an observed string has probability zero, or no
        optimizer can be built.
    """

    def loss(module, words):
        """Evaluate the corpus loss and require it to be finite.

        Parameters
        ----------
        module : torch.nn.Module
            The model being fitted.
        words : Iterable[Word]
            One batch of observed strings.

        Returns
        -------
        Tensor
            Scalar mean negative log probability in nats.

        Raises
        ------
        ValueError
            If the batch is empty or a string has probability zero.
        """
        value = corpus_loss(module, words)
        if not value.isfinite():
            raise ValueError("an observed string has zero probability under the model")
        return value

    return optimize(model, batches, loss, **optimizer_options)


@dataclass(frozen=True)
class Preference[Word]:
    """One pairwise comparison between two complete strings.

    Attributes
    ----------
    chosen : Word
        The preferred string.
    rejected : Word
        The other string.
    """

    chosen: Word
    rejected: Word


def _fixed(model):
    """Choose the context in which a fixed model is evaluated.

    Parameters
    ----------
    model : torch.nn.Module or StringScorer
        The model to hold fixed.

    Returns
    -------
    contextlib.AbstractContextManager
        Evaluation mode without gradients for a module, and `torch.no_grad()`
        for any other scorer.
    """
    return evaluating(model) if isinstance(model, nn.Module) else torch.no_grad()


def _reference_parameters(model, reference):
    """Require a reference that shares no parameter with the policy.

    Parameters
    ----------
    model : torch.nn.Module
        The policy being trained.
    reference : torch.nn.Module or StringScorer
        The fixed comparison model.

    Raises
    ------
    ValueError
        If the two are the same object or the reference is a module holding
        one of the policy's parameter tensors.
    """
    policy_ids = {id(p) for p in model.parameters()}
    shared = isinstance(reference, nn.Module) and any(
        id(p) in policy_ids for p in reference.parameters()
    )
    if model is reference or shared:
        raise ValueError("use a fixed reference with independent parameters")


def fit_preferences(
    model, reference, batches, *, beta=0.1, method="dpo", **optimizer_options
):
    """Fit pairwise preferences on whole strings against a fixed reference.

    Each batch contributes one update on `preference_loss` applied to the
    whole-string log probabilities of the chosen and rejected strings under
    the policy and the reference.

    Parameters
    ----------
    model : torch.nn.Module
        The policy, providing a differentiable `log_mass`.
    reference : torch.nn.Module or StringScorer
        Fixed scorer with parameters independent of the policy.
    batches : Iterable[Iterable[Preference]]
        Batches of comparisons.
    beta : float, default 0.1
        Positive scale of the preference margin.
    method : {"dpo", "hinge"}, default "dpo"
        Loss applied to the margin.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If the reference shares parameters with the policy, `method` is not
        `"dpo"` or `"hinge"`, a batch is empty, either model assigns a compared
        string zero probability, or `beta` is not positive and finite.
    """
    _reference_parameters(model, reference)
    if method not in ("dpo", "hinge"):
        raise ValueError("whole-string preference methods are dpo and hinge")

    def loss(policy, comparisons):
        """Evaluate the preference loss on one batch of comparisons.

        Parameters
        ----------
        policy : torch.nn.Module
            The model being fitted.
        comparisons : Iterable[Preference]
            One batch of comparisons.

        Returns
        -------
        Tensor
            Scalar mean preference loss.

        Raises
        ------
        ValueError
            If the batch is empty or a compared string has probability zero under
            the policy or the reference.
        """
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
    """Maximize expected reward with on-policy whole-string REINFORCE.

    At each step, `samples_per_step` strings are drawn from the model. With
    rewards `r_i` and the leave-one-out advantage
    `a_i = r_i - mean_{j != i} r_j`, the loss is `-mean_i a_i log p(w_i)`.
    The model is kept in evaluation mode for the whole fit.

    Parameters
    ----------
    model : torch.nn.Module
        A module providing `sample` and a differentiable `log_mass`.
    reward : Callable[[Word], float]
        Returns a finite reward for a sampled string.
    steps : int
        Number of updates, at least one.
    samples_per_step : int
        Number of independent draws per update, at least two.
    generator : torch.Generator or None, default None
        Source of randomness for sampling.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If `steps` is not an `int` of at least one, `samples_per_step` is not
        an `int` of at least two, a reward is nonfinite, the model assigns one
        of its own draws zero probability, or no optimizer can be built.
    """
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
        """Draw strings, score them, and form the REINFORCE loss.

        Parameters
        ----------
        policy : torch.nn.Module
            The model being fitted.
        _ : int
            The step index, which is not used.

        Returns
        -------
        Tensor
            Scalar loss `-mean_i a_i log p(w_i)`.

        Raises
        ------
        ValueError
            If a reward is nonfinite or a draw has probability zero under the
            policy.
        """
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
    """Count how often sampled strings satisfy a predicate.

    The ratio of the two returned counts is a Monte Carlo estimate of the
    probability of the event. Only sampling is required of the model.
    Gradients are disabled.

    Parameters
    ----------
    model : StringSampler[Word]
        The sampler to query.
    predicate : Callable[[Word], bool]
        Decides whether a string belongs to the event.
    samples : int
        Number of independent draws, at least one.
    generator : torch.Generator or None, default None
        Source of randomness for sampling.

    Returns
    -------
    hits : int
        Number of draws satisfying the predicate.
    samples : int
        Number of draws.

    Raises
    ------
    ValueError
        If `samples` is not a positive `int`.
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    hits = sum(
        bool(predicate(model.sample(generator=generator))) for _ in range(samples)
    )
    return hits, samples


def fit_rankings(model, reference, batches, *, beta=0.1, **optimizer_options):
    """Fit best-to-worst rankings with a listwise preference objective.

    With `u_k = beta * (log p(w_k) - log p_ref(w_k))` for a ranking
    `w_1, ..., w_n` from best to worst, the loss of the ranking is the
    Plackett-Luce negative log likelihood

        sum_{k < n} (log sum_{j >= k} exp(u_j) - u_k)

    and a batch contributes the mean over its rankings.

    Parameters
    ----------
    model : torch.nn.Module
        The policy, providing a differentiable `log_mass`.
    reference : torch.nn.Module or StringScorer
        Fixed scorer with parameters independent of the policy.
    batches : Iterable[Iterable[Sequence[Word]]]
        Batches of rankings, each listing at least two distinct strings from
        best to worst.
    beta : float, default 0.1
        Positive finite scale of the log ratio.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If `beta` is not finite and positive, the reference shares parameters
        with the policy, a batch is empty, a ranking has fewer than two
        outcomes or a repeated one, or either model assigns a ranked string
        zero probability.
    """
    if not isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    _reference_parameters(model, reference)

    def loss(policy, rankings):
        """Evaluate the mean listwise loss on one batch of rankings.

        Parameters
        ----------
        policy : torch.nn.Module
            The model being fitted.
        rankings : Iterable[Sequence[Word]]
            One batch of best-to-worst rankings.

        Returns
        -------
        Tensor
            Scalar mean Plackett-Luce negative log likelihood.

        Raises
        ------
        ValueError
            If the batch is empty, a ranking has fewer than two outcomes or a
            repeated one, or a ranked string has probability zero under the policy
            or the reference.
        """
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
    """Fit a student to independent samples from a fixed teacher.

    Each step draws `samples_per_step` strings from the teacher, held in
    evaluation mode without gradients, and takes one maximum-likelihood step
    of the student on them.

    Parameters
    ----------
    student : torch.nn.Module
        A module providing a differentiable `log_mass`.
    teacher : torch.nn.Module or StringSampler
        The sampler to imitate, with parameters independent of the student.
    steps : int
        Number of updates, at least one.
    samples_per_step : int
        Number of teacher draws per update, at least one.
    generator : torch.Generator or None, default None
        Source of randomness for sampling.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If `steps` or `samples_per_step` is not a positive `int`, the teacher
        shares parameters with the student, the student assigns a teacher draw
        zero probability, or no optimizer can be built.
    """
    if (
        type(steps) is not int
        or steps < 1
        or type(samples_per_step) is not int
        or samples_per_step < 1
    ):
        raise ValueError("steps and samples_per_step must be positive integers")
    _reference_parameters(student, teacher)

    def batches():
        """Generate one batch of teacher samples per step.

        Yields
        ------
        tuple[Word, ...]
            `samples_per_step` strings drawn from the teacher.
        """
        for _ in range(steps):
            with _fixed(teacher):
                words = tuple(
                    teacher.sample(generator=generator) for _ in range(samples_per_step)
                )
            yield words

    return fit_strings(student, batches(), **optimizer_options)


@dataclass(frozen=True)
class ConditionalExample[Context, Word]:
    """One observed outcome together with its conditioning context.

    Attributes
    ----------
    context : Context
        The value the outcome distribution is conditioned on.
    word : Word
        The observed complete string.
    """

    context: Context
    word: Word


@dataclass(frozen=True)
class ConditionalPreference[Context, Word]:
    """One pairwise comparison between two outcomes in a shared context.

    Attributes
    ----------
    context : Context
        The value both outcome distributions are conditioned on.
    chosen : Word
        The preferred string.
    rejected : Word
        The other string.
    """

    context: Context
    chosen: Word
    rejected: Word


def fit_conditionals(model, batches, given, **optimizer_options):
    """Fit context-conditioned outcome distributions with shared parameters.

    Each batch contributes one update on the mean of
    `-log p(word | context)` over its examples.

    Parameters
    ----------
    model : torch.nn.Module
        The module holding the shared parameters.
    batches : Iterable[Iterable[ConditionalExample]]
        Batches of observed outcomes with their contexts.
    given : Callable[[torch.nn.Module, Context], StringScorer]
        `given(module, context)` returns a scorer for the outcome distribution
        in that context, referencing the module's current parameters.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If a batch is empty, an observed outcome has probability zero in its
        context, or no optimizer can be built.
    """

    def loss(module, examples):
        """Evaluate the mean conditional negative log probability of a batch.

        Parameters
        ----------
        module : torch.nn.Module
            The model being fitted.
        examples : Iterable[ConditionalExample]
            One batch of observed outcomes.

        Returns
        -------
        Tensor
            Scalar mean of `-log p(word | context)` in nats.

        Raises
        ------
        ValueError
            If the batch is empty or an outcome has zero or invalid probability.
        TypeError
            If a score is not a scalar floating tensor.
        """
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
    """Fit pairwise preferences within contexts against a fixed reference.

    Both strings of a comparison are scored by the exact conditional
    distribution of their shared context, under the policy and under the
    reference, and `preference_loss` is applied to the four score vectors.

    Parameters
    ----------
    model : torch.nn.Module
        The policy holding the trainable parameters.
    reference : torch.nn.Module or other object accepted by `given`
        Fixed model with parameters independent of the policy.
    batches : Iterable[Iterable[ConditionalPreference]]
        Batches of comparisons.
    given : Callable[[torch.nn.Module, Context], StringScorer]
        `given(module, context)` returns a scorer for the outcome distribution
        in that context. It is called with the policy and with the reference.
    beta : float, default 0.1
        Positive scale of the preference margin.
    method : {"dpo", "hinge"}, default "dpo"
        Loss applied to the margin.
    **optimizer_options
        Keyword arguments for `optimize` (`optimizer` or `learning_rate`).

    Returns
    -------
    tuple[float, ...]
        The value reported by the SVI driver for each step.

    Raises
    ------
    ValueError
        If the reference shares parameters with the policy, `method` is not
        `"dpo"` or `"hinge"`, a batch is empty, either model assigns a compared
        outcome zero probability, or `beta` is not positive and finite.
    """
    _reference_parameters(model, reference)
    if method not in ("dpo", "hinge"):
        raise ValueError("whole-string preference methods are dpo and hinge")

    def scores(module, pairs):
        """Score both sides of every comparison under one model.

        Parameters
        ----------
        module : torch.nn.Module
            The policy or the reference.
        pairs : Sequence[ConditionalPreference]
            A nonempty batch of comparisons.

        Returns
        -------
        chosen : Tensor
            Conditional log probabilities of the preferred outcomes, shape
            `[len(pairs)]`.
        rejected : Tensor
            Conditional log probabilities of the other outcomes, same shape.

        Raises
        ------
        TypeError
            If a score is not a scalar floating tensor.
        ValueError
            If a score is not a valid log probability.
        """
        chosen, rejected = [], []
        for pair in pairs:
            distribution = given(module, pair.context)
            chosen.append(_log_mass(distribution, pair.chosen))
            rejected.append(_log_mass(distribution, pair.rejected))
        return torch.stack(chosen), torch.stack(rejected)

    def loss(policy, comparisons):
        """Evaluate the preference loss on one batch of conditional comparisons.

        Parameters
        ----------
        policy : torch.nn.Module
            The model being fitted.
        comparisons : Iterable[ConditionalPreference]
            One batch of comparisons.

        Returns
        -------
        Tensor
            Scalar mean preference loss.

        Raises
        ------
        ValueError
            If the batch is empty or a compared outcome has probability zero
            under the policy or the reference.
        """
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
