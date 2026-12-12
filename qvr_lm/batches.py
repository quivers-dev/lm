"""Token, attention and supervision masks for language modeling."""

from dataclasses import dataclass
from typing import Literal

import torch

Task = Literal["causal", "masked", "seq2seq"]
IGNORE = -100


@dataclass(frozen=True)
class Batch:
    """Right-padded model inputs and target IDs. A label of -100 omits a target."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor

    def __post_init__(self):
        if (
            self.input_ids.ndim != 2
            or self.input_ids.shape != self.attention_mask.shape
        ):
            raise ValueError(
                "input_ids and attention_mask must have shape [batch, time]"
            )
        if self.labels.ndim != 2 or self.labels.shape[0] != self.input_ids.shape[0]:
            raise ValueError("labels must have one row per input")
        if self.input_ids.dtype != torch.long or self.labels.dtype != torch.long:
            raise ValueError(
                "input_ids and labels must contain integer token IDs (long)"
            )
        if not self.attention_mask.eq(0).logical_or(self.attention_mask.eq(1)).all():
            raise ValueError("attention_mask must contain zeros and ones")
        if (self.input_ids < 0).any() or (
            (self.labels < 0) & (self.labels != IGNORE)
        ).any():
            raise ValueError("token IDs must be nonnegative, except ignored labels")

    def to(self, device):
        return Batch(
            *(x.to(device) for x in (self.input_ids, self.attention_mask, self.labels))
        )

    @classmethod
    def from_rows(cls, inputs, targets, pad_id):
        if not inputs or len(inputs) != len(targets) or any(not row for row in inputs):
            raise ValueError("provide one nonempty input per target row")

        def pad(rows, value):
            return torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row, dtype=torch.long) for row in rows],
                batch_first=True,
                padding_value=value,
            )

        return cls(
            pad(inputs, pad_id),
            pad([[1] * len(x) for x in inputs], 0),
            pad(targets, IGNORE),
        )


def align(logits, batch, task):
    """Align a logit row with each candidate target before applying its mask."""
    labels = batch.labels
    if logits.ndim != 3 or logits.shape[:2] != labels.shape:
        raise ValueError("one vocabulary distribution is required per label position")
    valid = labels != IGNORE
    if task != "seq2seq":
        if labels.shape != batch.input_ids.shape:
            raise ValueError("token labels must match the input shape")
        valid = valid & batch.attention_mask.bool()
    if task == "causal":
        return (
            logits[:, :-1],
            labels[:, 1:],
            valid[:, 1:] & batch.attention_mask[:, :-1].bool(),
        )
    return logits, labels, valid
