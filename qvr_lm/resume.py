"""Checkpoint training at completed batch boundaries."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from itertools import islice
import os
from pathlib import Path
import random
import tempfile

import torch


@dataclass
class BatchCursor:
    """Position in a replayable stream with a caller-chosen data identity."""

    identity: str
    completed: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.identity, str)
            or not self.identity
            or type(self.completed) is not int
            or self.completed < 0
        ):
            raise ValueError(
                "a cursor needs a stream identity and a nonnegative batch count"
            )


def train_batches(
    step: Callable,
    batches: Iterable,
    cursor: BatchCursor,
    *,
    max_steps: int | None = None,
    scheduler=None,
):
    """Yield one loss per completed update, starting at the saved batch position."""
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("max_steps must be a nonnegative integer")
    if max_steps == 0:
        return
    stream = iter(batches)
    for _ in range(cursor.completed):
        try:
            next(stream)
        except StopIteration:
            raise ValueError(
                "the stream ends before its saved batch position"
            ) from None
    for batch in islice(stream, max_steps):
        loss = step(batch)
        if scheduler is not None:
            scheduler.step()
        cursor.completed += 1
        yield loss


def _numpy_rng():
    try:
        from numpy import random as numpy_rng
    except ImportError:
        return None
    return numpy_rng


def _rng_state(model, generators):
    numpy_rng = _numpy_rng()
    numpy_state = None
    if numpy_rng is not None:
        algorithm, keys, position, gaussian, cached = numpy_rng.get_state()
        numpy_state = (algorithm, keys.tolist(), position, gaussian, cached)
    uses_mps = model is not None and any(
        tensor.device.type == "mps"
        for tensor in model.state_dict().values()
        if isinstance(tensor, torch.Tensor)
    )
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": numpy_state,
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        "mps": torch.mps.get_rng_state() if uses_mps else None,
        "generators": {
            name: (str(generator.device), generator.get_state())
            for name, generator in generators.items()
        },
    }


def _check_rng(state, generators):
    devices = {name: device for name, (device, _) in state["generators"].items()}
    if devices != {
        name: str(generator.device) for name, generator in generators.items()
    }:
        raise ValueError("restore with the same named generators and their devices")
    if state["cuda"] is not None and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("restoring the CUDA RNG requires the same device count")
    if state["mps"] is not None and not torch.backends.mps.is_available():
        raise ValueError("restoring the MPS RNG requires an MPS device")
    if state["numpy"] is not None and _numpy_rng() is None:
        raise ValueError("restoring the NumPy RNG requires NumPy")


def _restore_rng(state, generators):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["numpy"] is not None:
        _numpy_rng().set_state(state["numpy"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if state["mps"] is not None:
        torch.mps.set_rng_state(state["mps"])
    for name, generator in generators.items():
        generator.set_state(state["generators"][name][1])


def save_training_state(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cursor: BatchCursor,
    *,
    scheduler=None,
    generators: Mapping[str, torch.Generator] | None = None,
):
    """Atomically replace a checkpoint with state from a completed update."""
    path = Path(path)
    rng = _rng_state(model, generators or {})
    checkpoint = {
        "format": 1,
        "cursor": asdict(cursor),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_training_state(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    identity: str,
    scheduler=None,
    generators: Mapping[str, torch.Generator] | None = None,
) -> BatchCursor:
    """Restore training state into matching objects and return the batch cursor."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != 1:
        raise ValueError("unsupported training checkpoint format")
    cursor = BatchCursor(**checkpoint["cursor"])
    if cursor.identity != identity:
        raise ValueError("the checkpoint belongs to a different batch stream")
    if (scheduler is None) != (checkpoint["scheduler"] is None):
        raise ValueError("restore with the same scheduler configuration")
    generators = generators or {}
    _check_rng(checkpoint["rng"], generators)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    _restore_rng(checkpoint["rng"], generators)
    return cursor
