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
    """Load the packaged QVR source of the recurrent program, once per process.

    Returns
    -------
    quivers module
        The loaded `lm/recurrent.qvr.md`, whose `recurrent` template is
        instantiated per prefix length.
    """
    with as_file(files("lm").joinpath("recurrent.qvr.md")) as source:
        return load(source)


class RecurrentLM(nn.Module):
    """An Elman language model whose recurrence is a QVR program.

    After reading token `x_t` the state is
    `h_t = tanh(E[x_t] + h_{t-1} W + b)` with `h_0 = start`, and the
    next-token logits after the last token of a prefix are `h_T U + c`. Every
    row of a batch is an independent prefix of the same length.

    Parameters
    ----------
    vocab_size : int
        Number of token IDs.
    hidden_size : int
        Width of the recurrent state.

    Attributes
    ----------
    vocab_size : int
        Number of token IDs.
    hidden_size : int
        Width of the recurrent state.
    embedding : torch.nn.Parameter
        `E`, shape `[vocab_size, hidden_size]`.
    transition : torch.nn.Parameter
        `W`, shape `[hidden_size, hidden_size]`.
    readout : torch.nn.Parameter
        `U`, shape `[hidden_size, vocab_size]`.
    bias : torch.nn.Parameter
        `b`, shape `[hidden_size]`, initialized to zero.
    offset : torch.nn.Parameter
        `c`, shape `[vocab_size]`, initialized to zero.
    start : torch.Tensor
        Buffer holding the zero initial state, shape `[hidden_size]`.

    Raises
    ------
    ValueError
        If either size is not a positive `int`.
    """

    def __init__(self, vocab_size: int, hidden_size: int):
        """Create the parameters with uniform initial weights.

        The three weight matrices are drawn uniformly from
        `[-1 / sqrt(hidden_size), 1 / sqrt(hidden_size)]`.

        Parameters
        ----------
        vocab_size : int
            Number of token IDs.
        hidden_size : int
            Width of the recurrent state.

        Raises
        ------
        ValueError
            If either size is not a positive `int`.
        """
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
        """Require token IDs of the right dtype, device, and range.

        Parameters
        ----------
        ids : Tensor
            Candidate token IDs.
        name : str
            Argument name used in error messages.

        Raises
        ------
        ValueError
            If `ids` is not `torch.long`, is on a different device from the
            model, or contains a value outside `[0, vocab_size)`.
        """
        if ids.dtype != torch.long:
            raise ValueError(f"{name} must contain torch.long token IDs")
        if ids.device != self.embedding.device:
            raise ValueError(f"{name} and the model must be on the same device")
        if ((ids < 0) | (ids >= self.vocab_size)).any():
            raise ValueError(f"{name} contains an ID outside the vocabulary")

    def _batch(self, prefixes: Tensor, targets: Tensor | None = None):
        """Assemble the program, inputs, and data for one batch of prefixes.

        The QVR program is instantiated once per prefix length and cached. When no
        targets are given, the first token of each prefix stands in for the
        observation, which leaves the deterministic logits unaffected.

        Parameters
        ----------
        prefixes : Tensor
            `torch.long` token IDs of shape `[batch, time]`, both positive.
        targets : Tensor or None, default None
            `torch.long` next-token IDs of shape `[batch]`.

        Returns
        -------
        program : quivers morphism
            The recurrent program for this prefix length.
        inputs : Tensor
            Zero tensor of shape `[batch, 1]`, the program's unit input.
        data : dict[str, Tensor]
            The named parameters together with `tokens`, `start`, and `target`.

        Raises
        ------
        ValueError
            If `prefixes` is not two-dimensional with positive extents, `targets`
            does not hold one ID per prefix, or an ID tensor has the wrong dtype,
            device, or range.
        """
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
        """Compute the next-token logits after each prefix.

        Parameters
        ----------
        prefixes : Tensor
            `torch.long` token IDs of shape `[batch, time]`.

        Returns
        -------
        Tensor
            Logits of shape `[batch, vocab_size]`, differentiable.

        Raises
        ------
        ValueError
            If `prefixes` has the wrong shape, dtype, device, or range.
        """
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
        """Fit observed next tokens with the Quivers SVI driver.

        The objective is the summed negative log probability of the targets under
        the categorical distribution given by the logits. Pass the same optimizer
        to successive calls to keep its state across batches and prefix lengths.

        Parameters
        ----------
        prefixes : Tensor
            `torch.long` token IDs of shape `[batch, time]`.
        targets : Tensor
            `torch.long` next-token IDs of shape `[batch]`.
        optimizer : torch.optim.Optimizer
            Optimizer over this model's parameters.
        steps : int, default 1
            Number of updates on this batch.

        Returns
        -------
        tuple[float, ...]
            The summed loss reported at each step.

        Raises
        ------
        ValueError
            If `prefixes` or `targets` has the wrong shape, dtype, device, or
            range.
        """
        program, inputs, data = self._batch(prefixes, targets)
        guide = AutoDeltaGuide(program, {"target"})
        trainer = SVI(program, guide, optimizer, ELBO())
        return trainer.run(inputs, data, num_steps=steps)
