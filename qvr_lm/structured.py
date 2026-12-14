"""Trainable distributions on finite strings with latent paths or binary trees."""

from __future__ import annotations

from collections.abc import Iterable
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _size(value: int, name: str) -> int:
    """Require a positive integer size.

    Parameters
    ----------
    value : int
        The size to check.
    name : str
        Argument name used in the error message.

    Returns
    -------
    int
        The validated size.

    Raises
    ------
    ValueError
        If `value` is not an `int` greater than zero.
    """
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _parameter(*dimensions: int) -> nn.Parameter:
    """Create a parameter with small Gaussian initial values.

    Parameters
    ----------
    *dimensions : int
        Shape of the parameter.

    Returns
    -------
    nn.Parameter
        Tensor of the given shape drawn from a normal distribution with mean
        zero and standard deviation 0.1.
    """
    return nn.Parameter(torch.randn(dimensions) * 0.1)


def _valid_word(word: tuple[int, ...], vocabulary: int) -> bool:
    """Decide whether a word lies inside a vocabulary.

    Parameters
    ----------
    word : tuple[int, ...]
        Candidate token IDs.
    vocabulary : int
        Number of token IDs.

    Returns
    -------
    bool
        Whether every token is in `[0, vocabulary)`.

    Raises
    ------
    TypeError
        If `word` is not a tuple or contains a value that is not an `int`.
    """
    if not isinstance(word, tuple) or any(type(token) is not int for token in word):
        raise TypeError("word must be a tuple of integer token IDs")
    return all(0 <= token < vocabulary for token in word)


def _choice(probabilities: Tensor, generator: torch.Generator | None) -> int:
    """Draw one index from a categorical distribution.

    Parameters
    ----------
    probabilities : Tensor
        Nonnegative weights of shape `[categories]`.
    generator : torch.Generator or None
        Source of randomness.

    Returns
    -------
    int
        The sampled index.
    """
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def _trial(probability: Tensor, generator: torch.Generator | None) -> bool:
    """Draw one Bernoulli outcome.

    Parameters
    ----------
    probability : Tensor
        Scalar success probability.
    generator : torch.Generator or None
        Source of randomness, on the device of `probability`.

    Returns
    -------
    bool
        True with the given probability.
    """
    uniform = torch.rand(
        (), device=probability.device, dtype=probability.dtype, generator=generator
    )
    return bool(uniform < probability)


class HiddenMarkovModel(nn.Module):
    """Hidden Markov model over finite strings with explicit stopping.

    Generation first decides whether to stop with the empty string. Otherwise
    it draws an initial state and then repeats: emit a token from the current
    state, then stop or move to the next state. With stopping logit `s`, the
    stopping probability is `min_stop + (1 - min_stop) * sigmoid(s)`, so it is
    never below `min_stop` and the model terminates almost surely. The first
    stopping logit applies before the first emission, and logit `i + 1` applies
    after an emission from state `i`.

    Parameters
    ----------
    vocabulary : int
        Number of token IDs.
    states : int
        Number of hidden states.
    min_stop : float, default 0.05
        Lower bound on every stopping probability, strictly between zero and
        one.

    Attributes
    ----------
    vocabulary : int
        Number of token IDs.
    states : int
        Number of hidden states.
    min_stop : float
        Lower bound on every stopping probability.
    initial_logits : nn.Parameter
        Logits of the initial state, shape `[states]`.
    transition_logits : nn.Parameter
        Logits of the next state given the current one, shape
        `[states, states]`.
    emission_logits : nn.Parameter
        Logits of the token given the state, shape `[states, vocabulary]`.
    stop_logits : nn.Parameter
        Stopping logits, shape `[states + 1]`, initialized to zero.

    Raises
    ------
    ValueError
        If a size is not a positive `int` or `min_stop` is outside `(0, 1)`.
    """

    def __init__(self, vocabulary: int, states: int, *, min_stop: float = 0.05):
        """Validate the sizes and create the parameters.

        Parameters
        ----------
        vocabulary : int
            Number of token IDs.
        states : int
            Number of hidden states.
        min_stop : float, default 0.05
            Lower bound on every stopping probability.

        Raises
        ------
        ValueError
            If a size is not a positive `int` or `min_stop` is outside `(0, 1)`.
        """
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
        """Compute the log probabilities that define the generative process.

        Returns
        -------
        empty : Tensor
            Scalar log probability of stopping before any emission.
        initial : Tensor
            Log probability of continuing and starting in each state, shape
            `[states]`.
        moves : Tensor
            Log probability of continuing from state `i` and moving to state `j`,
            shape `[states, states]`.
        emissions : Tensor
            Log probability of each token given the state, shape
            `[states, vocabulary]`.
        stop : Tensor
            Log probability of stopping after an emission from each state, shape
            `[states]`.
        """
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
        """Run the forward recursion over a nonempty word.

        The recursion is `alpha_1(j) = initial(j) + emissions(j, w_1)` and
        `alpha_t(j) = logsumexp_i(alpha_{t-1}(i) + moves(i, j)) + emissions(j, w_t)`,
        so `alpha_t(j)` is the log probability of the first `t` tokens with state
        `j` at position `t` and no stop so far.

        Parameters
        ----------
        word : tuple[int, ...]
            Nonempty token IDs.
        initial : Tensor
            Initial log probabilities, shape `[states]`.
        moves : Tensor
            Transition log probabilities, shape `[states, states]`.
        emissions : Tensor
            Emission log probabilities, shape `[states, vocabulary]`.
        history : list[Tensor] or None, default None
            If given, receives `alpha_1, ..., alpha_{n-1}` in order.

        Returns
        -------
        Tensor
            The final forward vector `alpha_n`, shape `[states]`.
        """
        alpha = initial + emissions[:, word[0]]
        for token in word[1:]:
            if history is not None:
                history.append(alpha)
            alpha = torch.logsumexp(alpha[:, None] + moves, dim=0) + emissions[:, token]
        return alpha

    def log_mass(self, word: tuple[int, ...]) -> Tensor:
        """Compute the log probability of a complete word, including its stop.

        The value is `logsumexp_j(alpha_n(j) + stop(j))`, summing over all state
        paths, in nats. The empty word has the log probability of stopping at
        once.

        Parameters
        ----------
        word : tuple[int, ...]
            Token IDs.

        Returns
        -------
        Tensor
            Scalar log probability, negative infinity when a token is outside the
            vocabulary.

        Raises
        ------
        TypeError
            If `word` is not a tuple of `int` values.
        """
        if not _valid_word(word, self.vocabulary):
            return self.initial_logits.new_tensor(-torch.inf)
        empty, initial, moves, emissions, stop = self._log_parameters()
        if not word:
            return empty
        alpha = self._forward(word, initial, moves, emissions)
        return torch.logsumexp(alpha + stop, dim=0)

    def state_posterior(self, word: tuple[int, ...]) -> Tensor:
        """Compute the posterior over states at each token of a complete word.

        The forward and backward recursions give
        `p(state_t = j | word, termination)` for every position.

        Parameters
        ----------
        word : tuple[int, ...]
            Token IDs inside the vocabulary.

        Returns
        -------
        Tensor
            Probabilities of shape `[len(word), states]`, each row summing to
            one. The empty word gives a tensor of shape `[0, states]`.

        Raises
        ------
        ValueError
            If a token is outside the vocabulary.
        TypeError
            If `word` is not a tuple of `int` values.
        """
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
        """Expose the emission logits under the name shared by lexical models.

        Returns
        -------
        nn.Parameter
            `emission_logits`, shape `[states, vocabulary]`.
        """
        return self.emission_logits

    @torch.no_grad()
    def lexical_counts(self, word: tuple[int, ...]) -> Tensor:
        """Compute the expected count of each state-token pair given a word.

        Entry `(j, v)` is the sum, over positions whose token is `v`, of the
        posterior probability of state `j` there. Gradients are disabled.

        Parameters
        ----------
        word : tuple[int, ...]
            Token IDs inside the vocabulary.

        Returns
        -------
        Tensor
            Expected counts of shape `[states, vocabulary]`.

        Raises
        ------
        ValueError
            If a token is outside the vocabulary.
        TypeError
            If `word` is not a tuple of `int` values.
        """
        states = self.state_posterior(word)
        tokens = torch.tensor(word, device=states.device, dtype=torch.long)
        counts = torch.zeros_like(self.lexical_logits)
        return counts.index_add_(1, tokens, states.T)

    @torch.no_grad()
    def sample(self, *, generator: torch.Generator | None = None) -> tuple[int, ...]:
        """Draw one complete word without gradients.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness, on the model's device.

        Returns
        -------
        tuple[int, ...]
            The emitted token IDs, possibly empty.
        """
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
    """A binary probabilistic context-free grammar with lexical rules.

    The start symbol yields the empty string with probability
    `sigmoid(empty_logit)` and otherwise rewrites to a root nonterminal. A
    nonterminal `A` branches with probability
    `b_A = max_branch * sigmoid(branch_logit_A)`, choosing a pair of children
    `B C` from a softmax over all pairs (which may include `A` itself), and
    otherwise emits one token from a softmax over the vocabulary. Since
    `max_branch` is below one half, every expansion terminates almost surely.

    Parameters
    ----------
    vocabulary : int
        Number of token IDs.
    nonterminals : int
        Number of nonterminal categories.
    max_branch : float, default 0.45
        Upper bound on every branching probability, strictly between zero and
        one half.

    Attributes
    ----------
    vocabulary : int
        Number of token IDs.
    nonterminals : int
        Number of nonterminal categories.
    max_branch : float
        Upper bound on every branching probability.
    empty_logit : nn.Parameter
        Scalar logit of the empty string, initialized to zero.
    root_logits : nn.Parameter
        Logits of the root category, shape `[nonterminals]`.
    branch_logits : nn.Parameter
        Branching logits, shape `[nonterminals]`, initialized to zero.
    binary_logits : nn.Parameter
        Logits of child pairs given the parent, shape
        `[nonterminals, nonterminals, nonterminals]`.
    lexical_logits : nn.Parameter
        Logits of tokens given the category, shape
        `[nonterminals, vocabulary]`.

    Raises
    ------
    ValueError
        If a size is not a positive `int` or `max_branch` is outside
        `(0, 0.5)`.
    """

    def __init__(self, vocabulary: int, nonterminals: int, *, max_branch: float = 0.45):
        """Validate the sizes and create the parameters.

        Parameters
        ----------
        vocabulary : int
            Number of token IDs.
        nonterminals : int
            Number of nonterminal categories.
        max_branch : float, default 0.45
            Upper bound on every branching probability.

        Raises
        ------
        ValueError
            If a size is not a positive `int` or `max_branch` is outside
            `(0, 0.5)`.
        """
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
        """Compute the log probability of every rule.

        Returns
        -------
        binary : Tensor
            Log probability of `A -> B C`, shape
            `[nonterminals, nonterminals, nonterminals]`, equal to `log b_A` plus
            the log-softmax over child pairs.
        lexical : Tensor
            Log probability of `A -> token`, shape `[nonterminals, vocabulary]`,
            equal to `log(1 - b_A)` plus the log-softmax over tokens.
        """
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
        """Run the inside algorithm over a nonempty word.

        For each span `(i, j)` and category `A`, the chart holds the log of the
        total probability that `A` derives tokens `i .. j - 1`: the lexical rule
        for a single token, and otherwise

            logsumexp_{B, C, k}(binary[A, B, C] + chart[i, k][B] + chart[k, j][C])

        Parameters
        ----------
        word : tuple[int, ...]
            Nonempty token IDs inside the vocabulary.
        binary : Tensor
            Binary rule log probabilities, shape `[N, N, N]`.
        lexical : Tensor
            Lexical rule log probabilities, shape `[N, vocabulary]`.

        Returns
        -------
        Tensor
            Inside log probabilities of the whole word for each category, shape
            `[N]`.
        """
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
        """Compute the log probability of a yield, summing every binary parse.

        For a nonempty word the value is
        `log(1 - p_empty) + logsumexp_A(log root(A) + inside_A(word))`, in nats.
        The empty word has log probability `log p_empty`.

        Parameters
        ----------
        word : tuple[int, ...]
            Token IDs.

        Returns
        -------
        Tensor
            Scalar log probability, negative infinity when a token is outside the
            vocabulary.

        Raises
        ------
        TypeError
            If `word` is not a tuple of `int` values.
        """
        if not _valid_word(word, self.vocabulary):
            return self.root_logits.new_tensor(-torch.inf)
        if not word:
            return F.logsigmoid(self.empty_logit)
        root = self.root_logits.log_softmax(0) + self._inside(word, *self._log_rules())
        return F.logsigmoid(-self.empty_logit) + root.logsumexp(0)

    def root_posterior(self, word: tuple[int, ...]) -> Tensor:
        """Compute the posterior over the root category of a nonempty yield.

        Parameters
        ----------
        word : tuple[int, ...]
            Nonempty token IDs inside the vocabulary.

        Returns
        -------
        Tensor
            Probabilities of shape `[nonterminals]`, proportional to
            `root(A) * inside_A(word)`.

        Raises
        ------
        ValueError
            If the word is empty or contains a token outside the vocabulary.
        TypeError
            If `word` is not a tuple of `int` values.
        """
        if not _valid_word(word, self.vocabulary) or not word:
            raise ValueError(
                "a root posterior requires a nonempty word in the vocabulary"
            )
        return (self.root_logits + self._inside(word, *self._log_rules())).softmax(0)

    def lexical_counts(self, word: tuple[int, ...]) -> Tensor:
        """Compute the expected number of uses of each lexical rule given a word.

        The counts are the gradient of the log probability of the word with
        respect to the lexical rule log probabilities, which equals the posterior
        expectation over all compatible trees. The result carries no gradient to
        the parameters.

        Parameters
        ----------
        word : tuple[int, ...]
            Token IDs inside the vocabulary.

        Returns
        -------
        Tensor
            Expected counts of shape `[nonterminals, vocabulary]`, all zero for
            the empty word.

        Raises
        ------
        ValueError
            If a token is outside the vocabulary.
        TypeError
            If `word` is not a tuple of `int` values.
        """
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
        """Expand the start symbol and return the terminal yield.

        Nonterminals are expanded depth first, left child before right, so tokens
        come out in reading order. Gradients are disabled.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness, on the model's device.

        Returns
        -------
        tuple[int, ...]
            The emitted token IDs, possibly empty.
        """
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
    """Take a generalized EM step on the lexical distributions.

    Posterior lexical counts are summed over the words. For each row (state
    or nonterminal) with a positive total, the new token distribution is

        (1 - rate) * previous + rate * counts / total

    stored as log probabilities in `model.lexical_logits`. The retained
    fraction keeps every initially supported token in the support. Rows
    without counts, and the transition, branching, and stopping parameters,
    are left unchanged. Gradients are disabled.

    Parameters
    ----------
    model : HiddenMarkovModel or ProbabilisticGrammar
        The model to update in place.
    words : Iterable[tuple[int, ...]]
        Observed words inside the vocabulary.
    rate : float, default 0.5
        Fraction of each occupied row replaced by its normalized counts,
        strictly between zero and one.

    Returns
    -------
    Tensor
        The summed posterior counts, shape `[rows, vocabulary]`.

    Raises
    ------
    ValueError
        If `rate` is outside `(0, 1)` or a word contains a token outside the
        vocabulary.
    TypeError
        If a word is not a tuple of `int` values.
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
