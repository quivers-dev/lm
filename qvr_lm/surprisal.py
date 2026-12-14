"""Surprisal, word surprisal, and next-symbol entropy for autoregressive models."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite, log
import re

import torch
from torch import Tensor

from .autoregressive import AutoregressiveLM, _CheckpointLogits
from .model import Checkpoint, evaluating

_WORD = re.compile(r"\S+")


def renyi_entropy(log_probs: Tensor, order: float = 1.0) -> Tensor:
    """Compute the Rényi entropy of each distribution along the last axis.

    For order `a` other than one the entropy is `log(sum_x p(x)^a) / (1 - a)`,
    evaluated in log space. At order one it is the Shannon entropy
    `-sum_x p(x) log p(x)` with `0 log 0 = 0`, the limit of the former as `a`
    tends to one. Gradients flow to `log_probs`.

    Parameters
    ----------
    log_probs : Tensor
        Floating log probabilities in nats of shape `(..., outcomes)`. An entry
        of negative infinity is an outcome of probability zero.
    order : float
        A finite positive order. One selects the Shannon entropy.

    Returns
    -------
    Tensor
        Entropies in nats of shape `(...)`.

    Raises
    ------
    TypeError
        If `log_probs` is not a floating tensor with at least one axis.
    ValueError
        If `order` is not finite and positive, or a row of `log_probs` contains
        NaN or does not sum to one within `1e-4` in log space.
    """
    if (
        not isinstance(log_probs, Tensor)
        or not log_probs.is_floating_point()
        or log_probs.ndim < 1
    ):
        raise TypeError("expected a floating tensor of log probabilities")
    if isinstance(order, bool) or not isinstance(order, (int, float)):
        raise ValueError("the order must be a finite positive number")
    if not isfinite(order) or order <= 0:
        raise ValueError("the order must be a finite positive number")
    excess = log_probs.detach().logsumexp(-1)
    if log_probs.isnan().any() or (excess.abs() > 1e-4).any():
        raise ValueError("each row must be a normalized log probability vector")
    if order == 1:
        floor = torch.finfo(log_probs.dtype).min
        return -(log_probs.exp() * log_probs.clamp_min(floor)).sum(-1)
    return (order * log_probs).logsumexp(-1) / (1.0 - order)


def _lengths(lengths: Iterable[int], size: int) -> tuple[int, ...]:
    """Check that word lengths partition a token sequence.

    Parameters
    ----------
    lengths : Iterable[int]
        The number of tokens in each consecutive word.
    size : int
        The number of tokens to be covered.

    Returns
    -------
    tuple[int, ...]
        The validated lengths.

    Raises
    ------
    ValueError
        If a length is not a positive `int` or the lengths do not sum to `size`.
    """
    spans = tuple(lengths)
    if any(type(n) is not int or n < 1 for n in spans) or sum(spans) != size:
        raise ValueError("word lengths must be positive and cover every token once")
    return spans


@dataclass(frozen=True)
class SurprisalProfile:
    """Per-position surprisal and entropy of one string under a next-symbol model.

    For a string of `n` tokens every tensor has `n + 1` entries. Entry `t`
    describes the distribution after the first `t` tokens: the first `n`
    entries of `surprisal` score the observed tokens and the last scores the
    stop decision.

    Attributes
    ----------
    tokens : tuple[int, ...]
        The ordinary token IDs of the string.
    surprisal : Tensor
        Negative log probability in nats of each token and of the stop.
    entropy : Tensor
        Rényi entropy in nats of the next-outcome distribution at each prefix,
        with all stop IDs merged into one outcome.
    boundary : Tensor | None
        Negative log of the boundary mass at each prefix, that is, of the
        probability that the next outcome is a word-initial token or the stop.
        `None` when no word-initial set was supplied.
    word_initial : frozenset[int] | None
        The word-initial token IDs used for `boundary`.
    """

    tokens: tuple[int, ...]
    surprisal: Tensor
    entropy: Tensor
    boundary: Tensor | None = None
    word_initial: frozenset[int] | None = None

    def total(self) -> Tensor:
        """Sum the profile into the surprisal of the complete string.

        Returns
        -------
        Tensor
            A scalar equal to the negative of the model's `log_mass` in nats.
        """
        return self.surprisal.sum()

    def bits(self) -> Tensor:
        """Convert the surprisals from nats to bits.

        Returns
        -------
        Tensor
            `surprisal / log(2)`, with the shape of `surprisal`.
        """
        return self.surprisal / log(2)

    def words(self, lengths: Iterable[int], *, boundaries: bool = False) -> Tensor:
        """Aggregate token surprisals into word surprisals.

        Without `boundaries`, the surprisal of a word is the sum over its
        tokens. With `boundaries`, a word spanning positions `a` to `b - 1`
        also receives `boundary[b] - boundary[a]`, and the stop receives
        `-boundary[n]`: the correction of Pimentel and Meister (2024,
        Theorem 2) for vocabularies that mark the beginning of a word.

        Parameters
        ----------
        lengths : Iterable[int]
            The number of tokens in each consecutive word. The lengths must be
            positive and sum to the number of tokens.
        boundaries : bool
            Whether to apply the word-boundary correction.

        Returns
        -------
        Tensor
            One surprisal in nats per word, followed by the surprisal of the
            stop decision.

        Raises
        ------
        ValueError
            If the lengths do not partition the tokens. With `boundaries`,
            also if the profile has no boundary masses, if a word does not
            begin with a word-initial token or contains another one, or if a
            boundary mass at a word edge is zero.
        """
        spans = _lengths(lengths, len(self.tokens))
        edges = [0]
        for n in spans:
            edges.append(edges[-1] + n)
        sums = [self.surprisal[a:b].sum() for a, b in zip(edges, edges[1:])]
        values = torch.stack([*sums, self.surprisal[-1]])
        if not boundaries:
            return values
        if self.boundary is None or self.word_initial is None:
            raise ValueError("the profile was computed without word-initial tokens")
        starts = {i for i, t in enumerate(self.tokens) if t in self.word_initial}
        if starts != set(edges[:-1]):
            raise ValueError("each word must begin with its only word-initial token")
        marks = self.boundary[edges]
        if not marks.isfinite().all():
            raise ValueError("a word edge has zero boundary mass")
        correction = torch.cat((marks[1:] - marks[:-1], -marks[-1:]))
        return values + correction


def _step_log_probs(model: AutoregressiveLM, word: tuple[int, ...]) -> Tensor:
    """Evaluate the next-symbol log probabilities at every prefix of a string.

    Parameters
    ----------
    model : AutoregressiveLM
        The next-symbol model.
    word : tuple[int, ...]
        A validated string of ordinary token IDs.

    Returns
    -------
    Tensor
        Log probabilities of shape `(len(word) + 1, vocabulary)`. Row `t` is
        the distribution after the first `t` tokens.

    Raises
    ------
    ValueError
        If the model's `next_logits` returns an invalid distribution.
    """
    if isinstance(model.next_logits, _CheckpointLogits):
        return model.next_logits.sequence_logits(word).float().log_softmax(-1)
    return torch.stack([model._transition(word[:t]) for t in range(len(word) + 1)])


def surprisal_profile(
    model: AutoregressiveLM,
    word: Iterable[int],
    *,
    order: float = 1.0,
    word_initial: Iterable[int] | None = None,
) -> SurprisalProfile:
    """Compute the surprisal and entropy at each position of a string.

    The stop IDs of the model are merged into a single stop outcome, whose
    probability is the sum of theirs. When the model has a `max_length` and
    the string reaches it, the stop is forced there: its surprisal, the
    entropy, and the boundary surprisal at that position are all zero. The
    profile then sums to the negative of `model.log_mass(word)`.

    Parameters
    ----------
    model : AutoregressiveLM
        The next-symbol model. Use evaluation mode for stochastic layers.
    word : Iterable[int]
        The ordinary token IDs of the string, without a stop ID.
    order : float
        The finite positive order of the Rényi entropy. One selects Shannon.
    word_initial : Iterable[int] | None
        Ordinary token IDs that begin a word. When given, the profile also
        records the boundary surprisal at each prefix.

    Returns
    -------
    SurprisalProfile
        Tensors with `len(word) + 1` entries that retain gradients to the
        model parameters.

    Raises
    ------
    ValueError
        If the string contains a stop ID or an ID outside the vocabulary, if
        it is longer than the model's `max_length`, if `word_initial` contains
        a stop ID or an ID outside the vocabulary, or if `order` is invalid.
    """
    tokens = model._word(word)
    if model.max_length is not None and len(tokens) > model.max_length:
        raise ValueError("the string is longer than the model's maximum length")
    steps = _step_log_probs(model, tokens)
    stops = list(model.stops)
    ordinary = [i for i in range(model.vocabulary) if i not in model.stops]
    stop = steps[:, stops].logsumexp(-1)
    merged = torch.cat((steps[:, ordinary], stop[:, None]), dim=-1)
    initial = None
    boundary = None
    if word_initial is not None:
        initial = frozenset(word_initial)
        model._check_ids(sorted(initial))
        if initial.intersection(model.stops):
            raise ValueError("a stop ID cannot begin a word")
        boundary = torch.cat(
            (steps[:, sorted(initial)], stop[:, None]), dim=-1
        ).logsumexp(-1)
    if model.max_length == len(tokens):
        forced = torch.full_like(merged[-1], -torch.inf)
        forced[-1] = 0.0
        merged = torch.cat((merged[:-1], forced[None]))
        stop = torch.cat((stop[:-1], stop.new_zeros(1)))
        if boundary is not None:
            boundary = torch.cat((boundary[:-1], boundary.new_zeros(1)))
    positions = torch.arange(len(tokens), device=steps.device)
    chosen = steps[
        positions, torch.tensor(tokens, device=steps.device, dtype=torch.long)
    ]
    return SurprisalProfile(
        tokens,
        -torch.cat((chosen, stop[-1:])),
        renyi_entropy(merged, order),
        None if boundary is None else -boundary,
        initial,
    )


def whitespace_initial(tokenizer) -> frozenset[int]:
    """Collect the token IDs whose decoded text begins with whitespace.

    These are the word-initial tokens of a vocabulary that attaches the
    space before a word to the word's first token.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizerBase
        A tokenizer with `decode` and a length.

    Returns
    -------
    frozenset[int]
        The IDs `i` for which `tokenizer.decode([i])` starts with a
        whitespace character, excluding the special tokens.
    """
    special = set(tokenizer.all_special_ids)
    return frozenset(
        i
        for i in range(len(tokenizer))
        if i not in special and tokenizer.decode([i])[:1].isspace()
    )


@dataclass(frozen=True)
class TextSurprisal:
    """Word-level surprisal of a text under a checkpoint.

    Attributes
    ----------
    words : tuple[str, ...]
        The whitespace-delimited words of the text, in order.
    surprisal : Tensor
        One surprisal in nats per word.
    stop : Tensor
        The scalar surprisal in nats of ending the text after its last word.
    lengths : tuple[int, ...]
        The number of tokens assigned to each word.
    profile : SurprisalProfile
        The token-level profile from which the word values were aggregated.
    """

    words: tuple[str, ...]
    surprisal: Tensor
    stop: Tensor
    lengths: tuple[int, ...]
    profile: SurprisalProfile

    def bits(self) -> Tensor:
        """Convert the word surprisals from nats to bits.

        Returns
        -------
        Tensor
            `surprisal / log(2)`, one entry per word.
        """
        return self.surprisal / log(2)


def _word_lengths(text: str, offsets: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    """Count the tokens that fall in each whitespace-delimited word of a text.

    A token belongs to the word that contains its non-whitespace characters.
    A token consisting only of whitespace belongs to the word that follows it.

    Parameters
    ----------
    text : str
        The tokenized text.
    offsets : Sequence[tuple[int, int]]
        The half-open character span of each token, in order.

    Returns
    -------
    tuple[int, ...]
        The number of tokens in each word.

    Raises
    ------
    ValueError
        If a token spans characters of two words, if whitespace-only tokens
        follow the last word, or if a word receives no token.
    """
    spans = [match.span() for match in _WORD.finditer(text)]
    counts = [0] * len(spans)
    current = 0
    for start, end in offsets:
        inked = [i for i in range(start, end) if not text[i].isspace()]
        anchor = inked[0] if inked else end
        while current < len(spans) and spans[current][1] <= anchor:
            current += 1
        if current == len(spans):
            raise ValueError("a token follows the last word of the text")
        if inked and not spans[current][0] <= inked[0] <= inked[-1] < spans[current][1]:
            raise ValueError("a token spans more than one word")
        counts[current] += 1
    if not all(counts):
        raise ValueError("a word of the text received no token")
    return tuple(counts)


def text_surprisals(
    checkpoint: Checkpoint,
    text: str,
    *,
    context: str = "",
    order: float = 1.0,
    word_initial: Iterable[int] | None = None,
    start: int | None = None,
    stops: Iterable[int] | int | None = None,
) -> TextSurprisal:
    """Compute one surprisal per whitespace-delimited word of a text.

    The text is encoded without special tokens and scored as a continuation
    under `checkpoint.as_distribution(context)`: after the prompt for a causal
    checkpoint, or given the source for an encoder-decoder checkpoint. Token
    surprisals are summed within each word. With `word_initial`, the sums
    receive the word-boundary correction of `SurprisalProfile.words`.

    Parameters
    ----------
    checkpoint : Checkpoint
        A causal or encoder-decoder checkpoint with a fast tokenizer.
    text : str
        The text to score. It must contain at least one word.
    context : str
        The prompt or source on which the text is conditioned.
    order : float
        The order of the Rényi entropy recorded in the token profile.
    word_initial : Iterable[int] | None
        Token IDs that begin a word, for instance `whitespace_initial` of the
        tokenizer. Every word of the text must then begin with one of them.
    start : int | None
        The decoder start ID, as for `Checkpoint.as_distribution`.
    stops : Iterable[int] | int | None
        The stop IDs, as for `Checkpoint.as_distribution`.

    Returns
    -------
    TextSurprisal
        The words, their surprisals, the stop surprisal, and the token profile.
        The tensors are computed in evaluation mode without gradients.

    Raises
    ------
    ValueError
        If the checkpoint is a masked-token predictor, the tokenizer provides
        no character offsets, the text has no word, the tokenization does not
        align with the words, or the text exceeds the context window.
    """
    if not getattr(checkpoint.tokenizer, "is_fast", False):
        raise ValueError("word alignment needs a fast tokenizer with offsets")
    encoded = checkpoint.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True
    )
    ids = tuple(encoded["input_ids"])
    if not _WORD.search(text) or not ids:
        raise ValueError("the text must contain at least one word")
    lengths = _word_lengths(text, [tuple(span) for span in encoded["offset_mapping"]])
    model = checkpoint.as_distribution(context, start=start, stops=stops)
    with evaluating(checkpoint.model):
        profile = surprisal_profile(model, ids, order=order, word_initial=word_initial)
        values = profile.words(lengths, boundaries=word_initial is not None)
    return TextSurprisal(
        tuple(match.group() for match in _WORD.finditer(text)),
        values[:-1],
        values[-1],
        lengths,
        profile,
    )
