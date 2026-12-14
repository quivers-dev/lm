"""Quivers token-likelihood updates for pretrained and newly initialized models."""

from importlib.resources import files

import torch
from quivers.dsl import load
from quivers.inference import AutoDeltaGuide, SVI
from quivers.inference.objectives import Objective


class _TokenMean(Objective):
    """Objective equal to the mean negative log joint over rows."""

    def forward(self, model, guide, x, observations):
        """Compute the mean negative log probability of the observations.

        Parameters
        ----------
        model : quivers morphism
            The observation program, providing `log_joint`.
        guide : quivers guide
            The variational guide, which is not used.
        x : torch.Tensor
            Program inputs, one row per scored position.
        observations : dict[str, torch.Tensor]
            Observed values keyed by site name.

        Returns
        -------
        torch.Tensor
            Scalar `-mean(log_joint(x, observations))`, in nats per row.
        """
        return -model.log_joint(x, observations).mean()


class TokenTrainer:
    """One persistent optimizer over the unfrozen parameters of a checkpoint.

    Each step minimizes the mean negative log probability of the supervised
    tokens through the QVR emission program in `lm/likelihood.qvr.md`.

    Parameters
    ----------
    lm : Checkpoint
        The checkpoint to train.
    learning_rate : float, default 3e-5
        Learning rate of the AdamW optimizer created when none is given.
    optimizer : torch.optim.Optimizer or None, default None
        Optimizer to use in place of the default.

    Attributes
    ----------
    lm : Checkpoint
        The checkpoint being trained.
    optimizer : torch.optim.Optimizer
        The optimizer shared by all steps.

    Raises
    ------
    ValueError
        If the model has no trainable parameters.
    """

    def __init__(self, lm, *, learning_rate=3e-5, optimizer=None):
        """Create the optimizer and load the likelihood program.

        Parameters
        ----------
        lm : Checkpoint
            The checkpoint to train.
        learning_rate : float, default 3e-5
            Learning rate of the AdamW optimizer created when none is given.
        optimizer : torch.optim.Optimizer or None, default None
            Optimizer to use in place of the default.

        Raises
        ------
        ValueError
            If the model has no trainable parameters.
        """
        self.lm = lm
        parameters = [p for p in lm.model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("the model has no trainable parameters")
        self.optimizer = (
            optimizer
            if optimizer is not None
            else torch.optim.AdamW(parameters, lr=learning_rate)
        )
        self._template = load(files("lm").joinpath("likelihood.qvr.md"))
        self._driver = None
        self._width = None

    def step(self, batch):
        """Run one update on a batch.

        The model is put in training mode. The logits at the supervised positions
        are converted to `float32` and passed, one row per position, to the
        emission program, whose driver is rebuilt when the vocabulary width
        changes.

        Parameters
        ----------
        batch : Batch
            Inputs and labels built for the checkpoint's task.

        Returns
        -------
        float
            Negative log likelihood before the update, in nats per supervised
            token.

        Raises
        ------
        ValueError
            If the batch has no supervised token or cannot be aligned with the
            model's logits.
        """
        self.lm.model.train()
        logits, labels, selected = self.lm.predictions(batch)
        if not selected.any():
            raise ValueError("the batch contains no supervised tokens")
        width = logits.shape[-1]
        if self._width != width:
            emission = self._template.emission(vocab=width).morphism
            guide = AutoDeltaGuide(emission, {"token"})
            self._driver = SVI(emission, guide, self.optimizer, _TokenMean())
            self._width = width
        # Each retained position is a row of the checked QVR observation program.
        scores = logits[selected].float()
        x = scores.new_zeros((len(scores), 1))
        return self._driver.step(x, {"scores": scores, "token": labels[selected]})

    def fit(self, batches):
        """Run one update per batch.

        Parameters
        ----------
        batches : Iterable[Batch]
            Batches to train on, in order.

        Returns
        -------
        list[float]
            The loss of each step, in nats per supervised token.

        Raises
        ------
        ValueError
            If a batch has no supervised token.
        """
        return [self.step(batch) for batch in batches]


def mask_tokens(lm, texts, *, probability=0.15, generator=None):
    """Build a masked-language-modeling batch by random token corruption.

    Each text is encoded with special tokens. Every non-special token is
    selected independently with the given probability and becomes a
    prediction target. Of the selected tokens, 80% are replaced by the mask
    token, 10% by an ID drawn uniformly from the tokenizer's vocabulary, and
    10% are left unchanged.

    Parameters
    ----------
    lm : Checkpoint
        A masked model whose tokenizer has a mask token.
    texts : str or Iterable[str]
        Input texts. A single string is a batch of one.
    probability : float, default 0.15
        Selection probability, in `(0, 1]`.
    generator : torch.Generator or None, default None
        CPU source of randomness.

    Returns
    -------
    Batch
        Corrupted inputs with labels equal to the original IDs at selected
        positions and `IGNORE` elsewhere.

    Raises
    ------
    ValueError
        If the model is not masked, the tokenizer has no mask token,
        `probability` is outside `(0, 1]`, or `texts` is empty.
    """
    if lm.task != "masked" or lm.tokenizer.mask_token_id is None:
        raise ValueError("mask_tokens needs a masked model and a mask token")
    if not 0 < probability <= 1:
        raise ValueError("probability must be in (0, 1]")
    if isinstance(texts, str):
        texts = [texts]
    from .batches import Batch, IGNORE

    inputs, targets = [], []
    special = set(lm.tokenizer.all_special_ids)
    for text in texts:
        ids = torch.tensor(lm.tokenizer.encode(text), dtype=torch.long)
        chosen = torch.rand(ids.shape, generator=generator) < probability
        chosen &= torch.tensor(
            [i not in special for i in ids.tolist()], dtype=torch.bool
        )
        labels = ids.masked_fill(~chosen, IGNORE)
        draw = torch.rand(ids.shape, generator=generator)
        ids[chosen & (draw < 0.8)] = lm.tokenizer.mask_token_id
        randomized = chosen & (draw >= 0.8) & (draw < 0.9)
        ids[randomized] = torch.randint(
            len(lm.tokenizer), (int(randomized.sum()),), generator=generator
        )
        inputs.append(ids.tolist())
        targets.append(labels.tolist())
    return Batch.from_rows(inputs, targets, lm.pad_id)


def span_corruption(tokens, spans, sentinels, *, eos):
    """Build one source and target pair by replacing spans with sentinels.

    In the source, each span is replaced by its sentinel. The target lists
    each sentinel followed by the tokens it replaced, then the next unused
    sentinel to end the reconstruction. Both sequences end with `eos`.

    Parameters
    ----------
    tokens : Iterable[int]
        Token IDs of the original sequence.
    spans : Iterable[tuple[int, int]]
        Nonempty half-open `[start, end)` spans, ordered and disjoint.
    sentinels : Iterable[int]
        Sentinel IDs, at least one more than the number of spans.
    eos : int
        End-of-sequence ID.

    Returns
    -------
    source : list[int]
        The sequence with each span replaced by its sentinel, then `eos`.
    target : list[int]
        The sentinels with their spans, the closing sentinel, then `eos`.

    Raises
    ------
    ValueError
        If there is no span, there are too few sentinels, a used sentinel is
        repeated or equals an input token or `eos`, or the spans are out of
        order, overlapping, empty, or out of range.
    """
    tokens, spans, sentinels = list(tokens), list(spans), list(sentinels)
    if not spans or len(sentinels) <= len(spans):
        raise ValueError("provide at least one span and one more sentinel than spans")
    used = sentinels[: len(spans) + 1]
    if len(set(used)) != len(used) or set(used).intersection([*tokens, eos]):
        raise ValueError(
            "sentinel IDs must be distinct from one another, the input and EOS"
        )
    source, target, previous = [], [], 0
    for (start, end), sentinel in zip(spans, used):
        if not previous <= start < end <= len(tokens):
            raise ValueError(
                "spans must be ordered, nonoverlapping and within the sequence"
            )
        source.extend([*tokens[previous:start], sentinel])
        target.extend([sentinel, *tokens[start:end]])
        previous = end
    return source + tokens[previous:] + [eos], target + [used[-1], eos]
