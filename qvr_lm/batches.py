"""Token, attention and supervision masks for language modeling."""

from dataclasses import dataclass
from typing import Literal

import torch

Task = Literal["causal", "masked", "seq2seq"]
IGNORE = -100


@dataclass(frozen=True)
class Batch:
    """Right-padded model inputs and target IDs.

    A label equal to `IGNORE` (-100) omits the position from supervision.

    Attributes
    ----------
    input_ids : torch.Tensor
        Token IDs of dtype `torch.long` and shape `[batch, time]`.
    attention_mask : torch.Tensor
        Tensor of shape `[batch, time]` holding one at each real token and zero
        at each padding position.
    labels : torch.Tensor
        Target IDs of dtype `torch.long` with one row per input. Entries are
        nonnegative token IDs or `IGNORE`.

    Raises
    ------
    ValueError
        If the shapes, dtypes, mask values, or ID ranges violate the
        constraints above.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor

    def __post_init__(self):
        """Validate the shapes, dtypes, and value ranges of the three tensors.

        Raises
        ------
        ValueError
            If `input_ids` is not two-dimensional or differs in shape from
            `attention_mask`, if `labels` is not two-dimensional with one row per
            input, if `input_ids` or `labels` is not `torch.long`, if
            `attention_mask` holds a value other than zero or one, or if an input
            ID is negative or a label is negative and not `IGNORE`.
        """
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
        """Copy the batch to a device.

        Parameters
        ----------
        device : torch.device or str
            Target device, passed to `torch.Tensor.to` for each field.

        Returns
        -------
        Batch
            A batch whose three tensors live on `device`.
        """
        return Batch(
            *(x.to(device) for x in (self.input_ids, self.attention_mask, self.labels))
        )

    @classmethod
    def from_rows(cls, inputs, targets, pad_id):
        """Pad variable-length rows of token IDs into one batch.

        Inputs are padded on the right with `pad_id`, targets with `IGNORE`, and
        the attention mask is one exactly at the positions of each input row.

        Parameters
        ----------
        inputs : Sequence[Sequence[int]]
            One nonempty row of input token IDs per example.
        targets : Sequence[Sequence[int]]
            One row of target IDs per example. Entries may be `IGNORE`. A row need
            not have the length of its input row.
        pad_id : int
            Nonnegative ID written at padded input positions.

        Returns
        -------
        Batch
            Batch with `input_ids` and `attention_mask` of shape
            `[len(inputs), max input length]` and `labels` of shape
            `[len(inputs), max target length]`.

        Raises
        ------
        ValueError
            If `inputs` is empty, differs in length from `targets`, or contains an
            empty row, or if the padded tensors fail the `Batch` validation.
        """
        if not inputs or len(inputs) != len(targets) or any(not row for row in inputs):
            raise ValueError("provide one nonempty input per target row")

        def pad(rows, value):
            """Stack rows into a right-padded `torch.long` tensor.

            Parameters
            ----------
            rows : Sequence[Sequence[int]]
                Integer rows of possibly different lengths.
            value : int
                Fill value for positions past the end of a row.

            Returns
            -------
            torch.Tensor
                Tensor of shape `[len(rows), max row length]`.
            """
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
    """Align one logit row with each candidate target and build its mask.

    For a causal task, position `t` predicts token `t + 1`: the logits lose
    their last time step, the labels lose their first, and a target counts only
    when both it and the position that predicts it are attended. For a masked
    task, logits and labels are returned unshifted and a target counts when it
    is attended. For a seq2seq task, the labels index decoder positions and the
    attention mask (which covers the source) is not applied.

    Parameters
    ----------
    logits : torch.Tensor
        Floating tensor of shape `[batch, positions, vocabulary]` with
        `positions` equal to the label width.
    batch : Batch
        The inputs and labels that produced `logits`.
    task : {"causal", "masked", "seq2seq"}
        How predictions relate to label positions.

    Returns
    -------
    logits : torch.Tensor
        Logits of shape `[batch, positions - 1, vocabulary]` for a causal task,
        and the unmodified input otherwise.
    labels : torch.Tensor
        Labels aligned with the returned logits, still containing `IGNORE`.
    valid : torch.Tensor
        Boolean mask with the shape of the returned labels, true at the
        supervised positions.

    Raises
    ------
    ValueError
        If `logits` is not three-dimensional or its leading two dimensions
        differ from the label shape, or if a causal or masked task has labels
        whose shape differs from `input_ids`.
    """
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
