"""Finite-string queries from a user-defined next-symbol distribution."""

import torch
from torch import nn


class SamplingLimit(RuntimeError):
    """Signal that the token budget ran out before a stop symbol was drawn."""


class AutoregressiveLM(nn.Module):
    """Distribution on finite token strings defined by a next-symbol law.

    The model wraps `next_logits(prefix)` and treats the listed stop IDs as
    termination. A string `w = w_1 ... w_n` of ordinary (non-stop) tokens has

        log p(w) = sum_t log p(w_t | w_<t) + log sum_{s in stops} p(s | w)

    in nats. The transition law must stop almost surely to define a language
    model. A fresh call to `next_logits` on the same prefix must describe the
    same distribution, so stochastic network layers belong in evaluation mode.

    Parameters
    ----------
    next_logits : Callable[[tuple[int, ...]], torch.Tensor]
        Maps a prefix of ordinary token IDs to a floating tensor of shape
        `(vocabulary,)` holding unnormalized next-symbol log weights. Entries
        may be negative infinity, but not all of them.
    stops : Iterable[int]
        Vocabulary IDs that end a string. Duplicates are merged.
    vocabulary : int
        Number of vocabulary IDs, including the stop IDs.
    max_length : int or None, default None
        Largest number of ordinary tokens in a string. A string that reaches
        this length terminates with probability one. `None` leaves the length
        unbounded.

    Attributes
    ----------
    next_logits : Callable[[tuple[int, ...]], torch.Tensor]
        The wrapped next-symbol function.
    vocabulary : int
        Vocabulary size.
    stops : tuple[int, ...]
        Sorted distinct stop IDs.
    max_length : int or None
        Length bound, if any.

    Raises
    ------
    ValueError
        If `vocabulary` is not a positive `int`, no stop ID is given, a stop ID
        is not an `int` in `[0, vocabulary)`, or `max_length` is neither `None`
        nor a nonnegative `int`.
    """

    def __init__(self, next_logits, *, stops, vocabulary, max_length=None):
        """Store the transition function and validate the vocabulary description.

        Parameters
        ----------
        next_logits : Callable[[tuple[int, ...]], torch.Tensor]
            Maps a prefix to a floating `(vocabulary,)` tensor of logits.
        stops : Iterable[int]
            Vocabulary IDs that end a string.
        vocabulary : int
            Number of vocabulary IDs, including the stop IDs.
        max_length : int or None, default None
            Largest number of ordinary tokens in a string.

        Raises
        ------
        ValueError
            If `vocabulary` is not a positive `int`, no stop ID is given, a stop ID
            is not an `int` in `[0, vocabulary)`, or `max_length` is neither `None`
            nor a nonnegative `int`.
        """
        super().__init__()
        self.next_logits = next_logits
        self.vocabulary = vocabulary
        self.stops = tuple(sorted(set(stops)))
        if type(vocabulary) is not int or vocabulary < 1 or not self.stops:
            raise ValueError(
                "specify a positive vocabulary size and at least one stop ID"
            )
        self._check_ids(self.stops)
        if max_length is not None and (type(max_length) is not int or max_length < 0):
            raise ValueError("max_length must be a nonnegative integer")
        self.max_length = max_length

    def _check_ids(self, ids):
        """Require every ID to be an `int` inside the vocabulary.

        Parameters
        ----------
        ids : Iterable[int]
            Candidate token IDs.

        Raises
        ------
        ValueError
            If an ID is not exactly of type `int` or lies outside
            `[0, vocabulary)`.
        """
        if any(type(i) is not int or not 0 <= i < self.vocabulary for i in ids):
            raise ValueError("token IDs must be integers in the vocabulary")

    def _word(self, word):
        """Normalize a string to a tuple of ordinary token IDs.

        Parameters
        ----------
        word : Iterable[int]
            Token IDs of a string or prefix, without a stop symbol.

        Returns
        -------
        tuple[int, ...]
            The validated IDs.

        Raises
        ------
        ValueError
            If an ID is not an `int` in the vocabulary or is a stop ID.
        """
        word = tuple(word)
        self._check_ids(word)
        if set(self.stops).intersection(word):
            raise ValueError("a string contains only ordinary tokens")
        return word

    def _transition(self, prefix):
        """Evaluate the normalized next-symbol distribution after a prefix.

        Parameters
        ----------
        prefix : tuple[int, ...]
            Ordinary token IDs generated so far.

        Returns
        -------
        torch.Tensor
            Log probabilities of shape `(vocabulary,)`, in nats, obtained by a
            log-softmax over the logits.

        Raises
        ------
        ValueError
            If `next_logits` does not return a floating tensor of shape
            `(vocabulary,)`, or if the logits contain NaN or positive infinity or
            are all negative infinity.
        """
        logits = self.next_logits(prefix)
        if (
            not isinstance(logits, torch.Tensor)
            or not logits.is_floating_point()
            or logits.shape != (self.vocabulary,)
        ):
            raise ValueError(
                "next_logits must return one floating logit per vocabulary ID"
            )
        if logits.isnan().any() or logits.isposinf().any() or logits.isneginf().all():
            raise ValueError("the next-symbol distribution has no finite normalizer")
        return logits.log_softmax(0)

    def prefix_log_mass(self, prefix):
        """Compute the log probability that a string starts with a prefix.

        The value is `sum_t log p(w_t | w_<t)` over the prefix tokens, in nats,
        with no stopping term. The empty prefix has log probability zero, and a
        prefix longer than `max_length` has log probability negative infinity.
        Evaluation stops at the first token of probability zero.

        Parameters
        ----------
        prefix : Iterable[int]
            Ordinary token IDs.

        Returns
        -------
        torch.Tensor
            Scalar log probability in nats, differentiable through `next_logits`.

        Raises
        ------
        ValueError
            If the prefix contains an invalid or stop ID, or if `next_logits`
            returns an invalid distribution.
        """
        prefix = self._word(prefix)
        if self.max_length is not None and len(prefix) > self.max_length:
            return self._transition(()).new_full((), -torch.inf)
        if not prefix:
            return self._transition(()).new_zeros(())
        scores = []
        for i, token in enumerate(prefix):
            score = self._transition(prefix[:i])[token]
            scores.append(score)
            if score.isneginf():
                break
        return torch.stack(scores).sum()

    def log_mass(self, word):
        """Compute the log probability of a complete string.

        The value is the prefix log probability plus the log of the total
        probability of the stop IDs after the last token, in nats. A string whose
        length is at least `max_length` terminates with certainty, so its value is
        the prefix log probability alone (negative infinity past the bound). When
        the transition function is a checkpoint wrapper, all steps are read from a
        single forward pass.

        Parameters
        ----------
        word : Iterable[int]
            Ordinary token IDs of the string, without a stop symbol.

        Returns
        -------
        torch.Tensor
            Scalar log probability in nats. It is negative infinity when a token
            or every stop ID has probability zero.

        Raises
        ------
        ValueError
            If the string contains an invalid or stop ID, or if `next_logits`
            returns an invalid distribution.
        """
        word = self._word(word)
        if self.max_length is not None and len(word) >= self.max_length:
            return self.prefix_log_mass(word)
        if isinstance(self.next_logits, _CheckpointLogits):
            steps = self.next_logits.sequence_logits(word).log_softmax(-1)
            tokens = torch.tensor(word, device=steps.device, dtype=torch.long)
            prefix_mass = steps[:-1].gather(1, tokens[:, None]).sum()
            stop_logs = steps[-1, list(self.stops)]
        else:
            prefix_mass = self.prefix_log_mass(word) if word else 0.0
            if word and prefix_mass.isneginf():
                return prefix_mass
            stop_logs = self._transition(word)[list(self.stops)]
        if stop_logs.isneginf().all():
            return stop_logs.new_full((), -torch.inf)
        return prefix_mass + stop_logs.logsumexp(0)

    @torch.no_grad()
    def complete(self, prefix, *, generator=None, max_new_tokens=None):
        """Draw a suffix conditional on a prefix of positive probability.

        Tokens are drawn one at a time from the next-symbol distribution until a
        stop ID is drawn or the total length reaches `max_length`. The stop symbol
        is not part of the result. Gradients are disabled.

        Parameters
        ----------
        prefix : Iterable[int]
            Ordinary token IDs to condition on.
        generator : torch.Generator or None, default None
            Source of randomness for `torch.multinomial`.
        max_new_tokens : int or None, default None
            Largest suffix length. `None` imposes no budget.

        Returns
        -------
        tuple[int, ...]
            The sampled suffix, excluding the prefix and the stop symbol.

        Raises
        ------
        ValueError
            If the prefix is invalid or has probability zero, if `max_new_tokens`
            is neither `None` nor a nonnegative `int`, or if `next_logits` returns
            an invalid distribution.
        SamplingLimit
            If an ordinary token is drawn after `max_new_tokens` suffix tokens.
        """
        prefix = self._word(prefix)
        if max_new_tokens is not None and (
            type(max_new_tokens) is not int or max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if not self.prefix_log_mass(prefix).isfinite():
            raise ValueError("conditioning prefix has zero probability")
        suffix = []
        while True:
            if self.max_length == len(prefix) + len(suffix):
                return tuple(suffix)
            weights = self._transition(prefix + tuple(suffix)).exp()
            token = torch.multinomial(weights, 1, generator=generator).item()
            if token in self.stops:
                return tuple(suffix)
            if len(suffix) == max_new_tokens:
                raise SamplingLimit("sample exceeded max_new_tokens before termination")
            suffix.append(token)

    def sample(self, *, generator=None, max_new_tokens=None):
        """Draw one complete string from the model.

        Parameters
        ----------
        generator : torch.Generator or None, default None
            Source of randomness for `torch.multinomial`.
        max_new_tokens : int or None, default None
            Largest string length. `None` imposes no budget.

        Returns
        -------
        tuple[int, ...]
            The sampled ordinary token IDs, excluding the stop symbol.

        Raises
        ------
        ValueError
            If `max_new_tokens` is neither `None` nor a nonnegative `int`, or if
            `next_logits` returns an invalid distribution.
        SamplingLimit
            If no stop symbol is drawn within `max_new_tokens` tokens.
        """
        return self.complete((), generator=generator, max_new_tokens=max_new_tokens)


class _CheckpointLogits(nn.Module):
    """Expose the raw next-token logits of one checkpoint under a fixed input.

    For a seq2seq checkpoint the context is the encoder source (encoded with
    special tokens) and decoding begins from the start token alone. For a
    causal checkpoint the context is encoded without special tokens and
    follows the start token, if there is one, in the decoder prefix.

    Parameters
    ----------
    checkpoint : Checkpoint
        A causal or seq2seq checkpoint.
    context : str
        Conditioning text.
    start : int or None
        Start token ID. `None` selects the decoder start token of a seq2seq
        model or the tokenizer's beginning-of-sequence token of a causal one.

    Attributes
    ----------
    model : torch.nn.Module
        The checkpoint's network.
    seq2seq : bool
        Whether the checkpoint is an encoder-decoder model.
    source_ids : torch.Tensor
        Buffer of shape `[1, source length]` with the encoded context.
    decoder_prefix : torch.Tensor
        Buffer of shape `[1, prefix length]` with the fixed decoder input.

    Raises
    ------
    ValueError
        If a seq2seq checkpoint has no start token or an empty encoded source,
        or if a causal checkpoint has neither a start token nor a nonempty
        encoded context.
    """

    def __init__(self, checkpoint, context, start):
        """Encode the fixed input and register it as buffers on the model device.

        Parameters
        ----------
        checkpoint : Checkpoint
            A causal or seq2seq checkpoint.
        context : str
            Conditioning text.
        start : int or None
            Start token ID, or `None` for the checkpoint's default.

        Raises
        ------
        ValueError
            If a seq2seq checkpoint has no start token or an empty encoded source,
            or if a causal checkpoint has neither a start token nor a nonempty
            encoded context.
        """
        super().__init__()
        self.model = checkpoint.model
        self.seq2seq = checkpoint.task == "seq2seq"
        if self.seq2seq:
            ids = checkpoint.tokenizer.encode(context, add_special_tokens=True)
            if start is None:
                start = self.model.config.decoder_start_token_id
            if start is None or not ids:
                raise ValueError(
                    "encoder–decoder scoring needs a source and a decoder start token"
                )
            decoder = [start]
        else:
            ids = checkpoint.tokenizer.encode(context, add_special_tokens=False)
            if start is None:
                start = checkpoint.tokenizer.bos_token_id
            if start is None and not ids:
                raise ValueError("provide a start token or a nonempty causal context")
            decoder = ([start] if start is not None else []) + ids
        self.register_buffer(
            "source_ids",
            torch.tensor([ids], device=checkpoint.device, dtype=torch.long),
        )
        self.register_buffer(
            "decoder_prefix",
            torch.tensor([decoder], device=checkpoint.device, dtype=torch.long),
        )

    def sequence_logits(self, prefix):
        """Run one forward pass over the fixed input followed by a token prefix.

        Parameters
        ----------
        prefix : Sequence[int]
            Token IDs generated after the fixed decoder input.

        Returns
        -------
        torch.Tensor
            Logits of shape `[len(prefix) + 1, vocabulary]`. Row `i` holds the
            next-token logits after the first `i` tokens of `prefix`.
        """
        ids = torch.cat(
            (self.decoder_prefix, self.decoder_prefix.new_tensor([prefix])), dim=1
        )
        if self.seq2seq:
            output = self.model(
                input_ids=self.source_ids,
                attention_mask=torch.ones_like(self.source_ids),
                decoder_input_ids=ids,
            )
        else:
            output = self.model(input_ids=ids, attention_mask=torch.ones_like(ids))
        return output.logits[0, self.decoder_prefix.size(1) - 1 :]

    def forward(self, prefix):
        """Return the next-token logits after a token prefix.

        Parameters
        ----------
        prefix : Sequence[int]
            Token IDs generated after the fixed decoder input.

        Returns
        -------
        torch.Tensor
            Logits of shape `[vocabulary]` for the symbol that follows `prefix`.
        """
        return self.sequence_logits(prefix)[-1]


def checkpoint_distribution(
    checkpoint, context="", *, start=None, stops=None, max_length=None
):
    """Build the distribution of complete token suffixes under a fixed input.

    The result scores and samples token strings that continue a causal context
    or decode from a seq2seq source, ending at a stop ID. When the model
    configuration or tokenizer declares a finite context window, the completion
    length is bounded by the room left after the fixed decoder input.

    Parameters
    ----------
    checkpoint : Checkpoint
        A causal or seq2seq checkpoint.
    context : str, default ""
        Causal prompt or seq2seq source text.
    start : int or None, default None
        Start token ID. `None` selects the checkpoint's default.
    stops : int, Iterable[int], or None, default None
        Stop IDs. `None` selects the end-of-sequence ID of the generation
        configuration, then that of the tokenizer.
    max_length : int or None, default None
        Largest number of completion tokens. `None` selects the remaining
        context window when one is known, and no bound otherwise.

    Returns
    -------
    AutoregressiveLM
        Distribution over completion token tuples whose vocabulary is the
        width of the output embedding.

    Raises
    ------
    ValueError
        If the checkpoint is masked, no stop ID can be determined, the fixed
        input cannot be built or exceeds the context window, or `max_length`
        exceeds the remaining window or fails the `AutoregressiveLM`
        validation.
    """
    if checkpoint.task not in ("causal", "seq2seq"):
        raise ValueError(
            "a masked conditional predictor has no terminated string score"
        )
    if stops is None:
        stops = checkpoint.model.generation_config.eos_token_id
    if stops is None:
        stops = checkpoint.tokenizer.eos_token_id
    if isinstance(stops, int):
        stops = (stops,)
    if stops is None:
        raise ValueError("specify at least one stop ID")
    width = checkpoint.model.get_output_embeddings().weight.shape[0]
    step = _CheckpointLogits(checkpoint, context, start)
    config = checkpoint.model.config
    limits = (
        getattr(config, "max_position_embeddings", None),
        getattr(config, "n_positions", None),
        getattr(checkpoint.tokenizer, "model_max_length", None),
    )
    # Transformers uses an enormous sentinel when no tokenizer length limit is known.
    finite_limits = [n for n in limits if type(n) is int and 0 < n < 10**12]
    if finite_limits:
        capacity = min(finite_limits)
        available = capacity - step.decoder_prefix.size(1)
        if available < 0 or (step.seq2seq and step.source_ids.size(1) > capacity):
            raise ValueError("input exceeds the checkpoint context window")
        if max_length is None:
            max_length = available
        elif max_length > available:
            raise ValueError("completion horizon exceeds the checkpoint context window")
    return AutoregressiveLM(step, stops=stops, vocabulary=width, max_length=max_length)
