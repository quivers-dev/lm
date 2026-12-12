"""Trainable distributions on finite strings with latent paths or binary trees."""

from __future__ import annotations

from collections.abc import Iterable
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _size(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parameter(*dimensions: int) -> nn.Parameter:
    return nn.Parameter(torch.randn(dimensions) * 0.1)


def _valid_word(word: tuple[int, ...], vocabulary: int) -> bool:
    if not isinstance(word, tuple) or any(type(token) is not int for token in word):
        raise TypeError("word must be a tuple of integer token IDs")
    return all(0 <= token < vocabulary for token in word)


def _choice(probabilities: Tensor, generator: torch.Generator | None) -> int:
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def _trial(probability: Tensor, generator: torch.Generator | None) -> bool:
    uniform = torch.rand(
        (), device=probability.device, dtype=probability.dtype, generator=generator
    )
    return bool(uniform < probability)


class HiddenMarkovModel(nn.Module):
    """Emit from a hidden state, then stop or transition to the next state.

    The first stopping logit applies before the first emission, and the rest
    apply after an emission from the corresponding state. Every stopping
    probability is at least `min_stop`.
    """

    def __init__(self, vocabulary: int, states: int, *, min_stop: float = 0.05):
        super().__init__()
        self.vocabulary = _size(vocabulary, "vocabulary")
        self.states = _size(states, "states")
        if not 0 < min_stop < 1:
            raise ValueError("min_stop must lie strictly between zero and one")
        self.min_stop = float(min_stop)
        self.initial_logits = _parameter(states)
        self.transition_logits = _parameter(states, states)
        self.emission_logits = _parameter(states, vocabulary)
        self.stop_logits = nn.Parameter(torch.zeros(states + 1))

    def _log_parameters(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        optional = math.log1p(-self.min_stop)
        log_stop = torch.logaddexp(
            self.stop_logits.new_tensor(math.log(self.min_stop)),
            optional + F.logsigmoid(self.stop_logits),
        )
        log_continue = optional + F.logsigmoid(-self.stop_logits)
        initial = log_continue[0] + self.initial_logits.log_softmax(0)
        moves = log_continue[1:, None] + self.transition_logits.log_softmax(1)
        emissions = self.emission_logits.log_softmax(1)
        return log_stop[0], initial, moves, emissions, log_stop[1:]

    @staticmethod
    def _forward(word, initial, moves, emissions, history=None):
        alpha = initial + emissions[:, word[0]]
        for token in word[1:]:
            if history is not None:
                history.append(alpha)
            alpha = torch.logsumexp(alpha[:, None] + moves, dim=0) + emissions[:, token]
        return alpha

    def log_mass(self, word: tuple[int, ...]) -> Tensor:
        """Log probability of the complete word, including its final stop."""
        if not _valid_word(word, self.vocabulary):
            return self.initial_logits.new_tensor(-torch.inf)
        empty, initial, moves, emissions, stop = self._log_parameters()
        if not word:
            return empty
        alpha = self._forward(word, initial, moves, emissions)
        return torch.logsumexp(alpha + stop, dim=0)

    def state_posterior(self, word: tuple[int, ...]) -> Tensor:
        """Posterior state probabilities at each token, conditioned on termination."""
        if not _valid_word(word, self.vocabulary):
            raise ValueError("a word outside the vocabulary has no posterior")
        if not word:
            return self.initial_logits.new_empty((0, self.states))
        _, initial, moves, emissions, stop = self._log_parameters()
        alphas = []
        final = self._forward(word, initial, moves, emissions, alphas)
        beta = stop
        posterior = [(final + beta).softmax(0)]
        for i in range(len(word) - 1, 0, -1):
            beta = torch.logsumexp(moves + emissions[:, word[i]] + beta, dim=1)
            posterior.append((alphas[i - 1] + beta).softmax(0))
        return torch.stack(posterior[::-1])

    @property
    def lexical_logits(self) -> nn.Parameter:
        return self.emission_logits

    @torch.no_grad()
    def lexical_counts(self, word: tuple[int, ...]) -> Tensor:
        """Expected number of occurrences of each state-token pair, given the word."""
        states = self.state_posterior(word)
        tokens = torch.tensor(word, device=states.device, dtype=torch.long)
        counts = torch.zeros_like(self.lexical_logits)
        return counts.index_add_(1, tokens, states.T)

    @torch.no_grad()
    def sample(self, *, generator: torch.Generator | None = None) -> tuple[int, ...]:
        """Draw one complete word using a generator on the model's device."""
        empty, _, _, emissions, stop = self._log_parameters()
        if _trial(empty.exp(), generator):
            return ()
        state = _choice(self.initial_logits.softmax(0), generator)
        transitions = self.transition_logits.softmax(1)
        emissions = emissions.exp()
        stops = stop.exp()
        tokens = []
        while True:
            tokens.append(_choice(emissions[state], generator))
            if _trial(stops[state], generator):
                return tuple(tokens)
            state = _choice(transitions[state], generator)


class ProbabilisticGrammar(nn.Module):
    """A binary PCFG with lexical rules and a separate start-to-empty rule.

    Given a nonterminal, each expansion branches with probability at most
    `max_branch`. Binary children may include their parent category.
    """

    def __init__(self, vocabulary: int, nonterminals: int, *, max_branch: float = 0.45):
        super().__init__()
        self.vocabulary = _size(vocabulary, "vocabulary")
        self.nonterminals = _size(nonterminals, "nonterminals")
        if not 0 < max_branch < 0.5:
            raise ValueError("max_branch must lie strictly between zero and one half")
        self.max_branch = float(max_branch)
        self.empty_logit = nn.Parameter(torch.zeros(()))
        self.root_logits = _parameter(nonterminals)
        self.branch_logits = nn.Parameter(torch.zeros(nonterminals))
        self.binary_logits = _parameter(nonterminals, nonterminals, nonterminals)
        self.lexical_logits = _parameter(nonterminals, vocabulary)

    def _log_rules(self) -> tuple[Tensor, Tensor]:
        branch = math.log(self.max_branch) + F.logsigmoid(self.branch_logits)
        pairs = (
            self.binary_logits.flatten(1).log_softmax(1).reshape_as(self.binary_logits)
        )
        binary = branch[:, None, None] + pairs
        lexical = torch.log1p(-branch.exp())[:, None] + self.lexical_logits.log_softmax(
            1
        )
        return binary, lexical

    @staticmethod
    def _inside(word: tuple[int, ...], binary: Tensor, lexical: Tensor) -> Tensor:
        chart = {(i, i + 1): lexical[:, token] for i, token in enumerate(word)}
        for width in range(2, len(word) + 1):
            for i in range(len(word) - width + 1):
                j = i + width
                # First sum the products of the two child masses over split points.
                children = torch.stack(
                    [
                        chart[i, k][:, None] + chart[k, j][None, :]
                        for k in range(i + 1, j)
                    ]
                ).logsumexp(0)
                chart[i, j] = (binary + children).logsumexp((1, 2))
        return chart[0, len(word)]

    def log_mass(self, word: tuple[int, ...]) -> Tensor:
        """Log probability of a yield, summing every compatible binary parse."""
        if not _valid_word(word, self.vocabulary):
            return self.root_logits.new_tensor(-torch.inf)
        if not word:
            return F.logsigmoid(self.empty_logit)
        root = self.root_logits.log_softmax(0) + self._inside(word, *self._log_rules())
        return F.logsigmoid(-self.empty_logit) + root.logsumexp(0)

    def root_posterior(self, word: tuple[int, ...]) -> Tensor:
        """Posterior distribution on the root category of a nonempty yield."""
        if not _valid_word(word, self.vocabulary) or not word:
            raise ValueError(
                "a root posterior requires a nonempty word in the vocabulary"
            )
        return (self.root_logits + self._inside(word, *self._log_rules())).softmax(0)

    def lexical_counts(self, word: tuple[int, ...]) -> Tensor:
        """Expected number of uses of each lexical rule across compatible trees."""
        if not _valid_word(word, self.vocabulary):
            raise ValueError("a word outside the vocabulary has no posterior")
        if not word:
            return torch.zeros_like(self.lexical_logits)
        with torch.no_grad():
            binary, lexical = self._log_rules()
            root = self.root_logits.log_softmax(0)
        with torch.enable_grad():
            lexical.requires_grad_()
            inside = self._inside(word, binary, lexical)
            log_mass = (root + inside).logsumexp(0)
            return torch.autograd.grad(log_mass, lexical)[0]

    @torch.no_grad()
    def sample(self, *, generator: torch.Generator | None = None) -> tuple[int, ...]:
        """Expand the start symbol, returning the terminal yield in reading order."""
        if _trial(self.empty_logit.sigmoid(), generator):
            return ()
        pending = [_choice(self.root_logits.softmax(0), generator)]
        branches = self.max_branch * self.branch_logits.sigmoid()
        pairs = self.binary_logits.flatten(1).softmax(1)
        emissions = self.lexical_logits.softmax(1)
        tokens = []
        while pending:
            parent = pending.pop()
            if _trial(branches[parent], generator):
                left, right = divmod(
                    _choice(pairs[parent], generator), self.nonterminals
                )
                pending.extend((right, left))
            else:
                tokens.append(_choice(emissions[parent], generator))
        return tuple(tokens)


@torch.no_grad()
def lexical_em_step(
    model: HiddenMarkovModel | ProbabilisticGrammar,
    words: Iterable[tuple[int, ...]],
    *,
    rate: float = 0.5,
) -> Tensor:
    """Take a generalized EM step on emissions and return the posterior counts.

    A fraction `rate` of each occupied row is replaced by its normalized counts.
    The remainder keeps every initially supported token in support. Transition,
    branching and stopping parameters are fixed during this update.
    """
    if not 0 < rate < 1:
        raise ValueError("rate must lie strictly between zero and one")
    counts = torch.zeros_like(model.lexical_logits)
    for word in words:
        counts += model.lexical_counts(word)
    total = counts.sum(1, keepdim=True)
    occupied = total[:, 0] > 0
    if occupied.any():
        target = counts[occupied].log() - total[occupied].log()
        previous = model.lexical_logits[occupied].log_softmax(1)
        model.lexical_logits[occupied] = torch.logaddexp(
            previous + math.log1p(-rate), target + math.log(rate)
        )
    return counts
