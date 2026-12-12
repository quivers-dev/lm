"""An Elman language model whose recurrence and observation are written in QVR."""

from functools import lru_cache
from importlib.resources import as_file, files
from math import sqrt

import torch
from quivers.dsl import load
from quivers.inference import AutoDeltaGuide, ELBO, SVI
from torch import Tensor, nn


@lru_cache(maxsize=1)
def _templates():
    with as_file(files("lm").joinpath("recurrent.qvr.md")) as source:
        return load(source)


class RecurrentLM(nn.Module):
    """Predict the token following each equal-length prefix in a batch."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        for name, size in (("vocab_size", vocab_size), ("hidden_size", hidden_size)):
            if type(size) is not int or size < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embedding = nn.Parameter(torch.empty(vocab_size, hidden_size))
        self.transition = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.readout = nn.Parameter(torch.empty(hidden_size, vocab_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.offset = nn.Parameter(torch.zeros(vocab_size))
        self.register_buffer("start", torch.zeros(hidden_size))
        for weight in (self.embedding, self.transition, self.readout):
            nn.init.uniform_(weight, -1 / sqrt(hidden_size), 1 / sqrt(hidden_size))
        self._programs = {}

    def _check_ids(self, ids: Tensor, name: str) -> None:
        if ids.dtype != torch.long:
            raise ValueError(f"{name} must contain torch.long token IDs")
        if ids.device != self.embedding.device:
            raise ValueError(f"{name} and the model must be on the same device")
        if ((ids < 0) | (ids >= self.vocab_size)).any():
            raise ValueError(f"{name} contains an ID outside the vocabulary")

    def _batch(self, prefixes: Tensor, targets: Tensor | None = None):
        if prefixes.ndim != 2 or min(prefixes.shape) == 0:
            raise ValueError(
                "prefixes must have shape (batch, time) with both extents positive"
            )
        self._check_ids(prefixes, "prefixes")
        batch, time = prefixes.shape
        if targets is None:
            # Clamping the observation leaves deterministic logits independent of RNG.
            targets = prefixes[:, 0]
        if targets.shape != (batch,):
            raise ValueError("targets must contain one token ID per prefix")
        self._check_ids(targets, "targets")
        if time not in self._programs:
            self._programs[time] = (
                _templates()
                .recurrent(time=time, vocab=self.vocab_size, hidden=self.hidden_size)
                .morphism
            )
        inputs = self.embedding.new_zeros(batch, 1)
        data = dict(self.named_parameters())
        data.update(tokens=prefixes, start=self.start, target=targets)
        return self._programs[time], inputs, data

    def forward(self, prefixes: Tensor) -> Tensor:
        """Return one row of next-token logits per prefix."""
        program, inputs, data = self._batch(prefixes)
        return program.rsample(inputs, observations=data)

    def fit_batch(
        self,
        prefixes: Tensor,
        targets: Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        steps: int = 1,
    ) -> tuple[float, ...]:
        """Fit observed targets with Quivers and return the summed loss at each step."""
        program, inputs, data = self._batch(prefixes, targets)
        guide = AutoDeltaGuide(program, {"target"})
        trainer = SVI(program, guide, optimizer, ELBO())
        return trainer.run(inputs, data, num_steps=steps)
