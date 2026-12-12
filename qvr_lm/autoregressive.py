"""Finite-string queries from a user-defined next-symbol distribution."""

import torch
from torch import nn


class SamplingLimit(RuntimeError):
    """The budget was exhausted before sampling a stop symbol."""


class AutoregressiveLM(nn.Module):
    """Wrap next_logits(prefix), with explicit vocabulary IDs for stopping.

    The caller's transition law must stop almost surely to define a language
    model. A fresh call to next_logits on the same prefix must describe the
    same distribution. Use evaluation mode for stochastic network layers.
    """

    def __init__(self, next_logits, *, stops, vocabulary, max_length=None):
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
        if any(type(i) is not int or not 0 <= i < self.vocabulary for i in ids):
            raise ValueError("token IDs must be integers in the vocabulary")

    def _word(self, word):
        word = tuple(word)
        self._check_ids(word)
        if set(self.stops).intersection(word):
            raise ValueError("a string contains only ordinary tokens")
        return word

    def _transition(self, prefix):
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
        """Probability that a generated string starts with the given prefix."""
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
        """Draw the suffix conditional on a positive-mass prefix, excluding EOS."""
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
        return self.complete((), generator=generator, max_new_tokens=max_new_tokens)


class _CheckpointLogits(nn.Module):
    """Expose the raw next-token logits for one checkpoint and fixed input."""

    def __init__(self, checkpoint, context, start):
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
        return self.sequence_logits(prefix)[-1]


def checkpoint_distribution(
    checkpoint, context="", *, start=None, stops=None, max_length=None
):
    """Distribution of complete token suffixes under a fixed causal or source input."""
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
