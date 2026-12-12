"""Quivers token-likelihood updates for pretrained and newly initialized models."""

from importlib.resources import files

import torch
from quivers.dsl import load
from quivers.inference import AutoDeltaGuide, SVI
from quivers.inference.objectives import Objective


class _TokenMean(Objective):
    def forward(self, model, guide, x, observations):
        return -model.log_joint(x, observations).mean()


class TokenTrainer:
    """One persistent optimizer over the unfrozen parameters of a Checkpoint."""

    def __init__(self, lm, *, learning_rate=3e-5, optimizer=None):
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
        """Run one update and return pre-update NLL in nats per supervised token."""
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
        return [self.step(batch) for batch in batches]


def mask_tokens(lm, texts, *, probability=0.15, generator=None):
    """Select ordinary tokens independently, then mask 80%, randomize 10%, keep 10%."""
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
    """Construct one source/target pair from disjoint nonempty [start, end) spans.

    Each omitted span starts with its sentinel in the target. The next unused
    sentinel ends the reconstruction, and EOS terminates each sequence.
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
