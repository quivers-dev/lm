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
    """Position in a replayable batch stream with a caller-chosen identity.

    Attributes
    ----------
    identity : str
        Nonempty name of the data stream, checked when a checkpoint is loaded.
    completed : int
        Number of batches whose updates have finished.

    Raises
    ------
    ValueError
        If `identity` is not a nonempty string or `completed` is not a
        nonnegative `int`.
    """

    identity: str
    completed: int = 0

    def __post_init__(self):
        """Validate the identity and the batch count.

        Raises
        ------
        ValueError
            If `identity` is not a nonempty string or `completed` is not a
            nonnegative `int`.
        """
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
    """Run updates from the saved batch position, one loss per update.

    The first `cursor.completed` batches of the stream are skipped. After each
    update the scheduler (if any) is stepped and the cursor is advanced, both
    before the loss is yielded, so a checkpoint saved by the consumer
    describes a completed update.

    Parameters
    ----------
    step : Callable
        Performs one update on a batch and returns its loss.
    batches : Iterable
        A stream that replays identically across runs.
    cursor : BatchCursor
        Position in the stream, updated in place.
    max_steps : int or None, default None
        Largest number of updates in this call. `None` runs to the end of the
        stream.
    scheduler : torch.optim.lr_scheduler.LRScheduler or None, default None
        Learning-rate scheduler stepped after each update.

    Yields
    ------
    float
        The value returned by `step` for each completed update.

    Raises
    ------
    ValueError
        If `max_steps` is neither `None` nor a nonnegative `int`, or the
        stream ends before the saved position. The error is raised when
        iteration starts.
    """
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
    """Import NumPy's random module if NumPy is installed.

    Returns
    -------
    types.ModuleType or None
        `numpy.random`, or `None` when NumPy is unavailable.
    """
    try:
        from numpy import random as numpy_rng
    except ImportError:
        return None
    return numpy_rng


def _rng_state(model, generators):
    """Capture the state of every global and named random generator.

    Parameters
    ----------
    model : torch.nn.Module or None
        Model whose tensors decide whether the MPS generator is in use.
    generators : Mapping[str, torch.Generator]
        Named generators owned by the caller.

    Returns
    -------
    dict
        The keys `python`, `torch`, `numpy`, `cuda`, `mps`, and `generators`.
        An entry is `None` when its source is unavailable or unused. Each
        named generator is stored as its device string and state.
    """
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
    """Check that a saved random state can be restored in this process.

    Parameters
    ----------
    state : dict
        A state captured by `_rng_state`.
    generators : Mapping[str, torch.Generator]
        The generators that will receive the saved states.

    Raises
    ------
    ValueError
        If the generator names or devices differ from the saved ones, the
        CUDA device count differs, an MPS state was saved and MPS is
        unavailable, or a NumPy state was saved and NumPy is not installed.
    """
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
    """Restore every random generator from a captured state.

    Parameters
    ----------
    state : dict
        A state captured by `_rng_state`.
    generators : Mapping[str, torch.Generator]
        Named generators with the same names as when the state was captured.
    """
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
    """Atomically replace a checkpoint with the state of a completed update.

    The model, optimizer, scheduler, cursor, and random states are written to
    a temporary file in the destination directory, flushed to disk, and then
    renamed over `path`, so an interrupted save leaves the earlier checkpoint
    intact.

    Parameters
    ----------
    path : str or Path
        Destination file.
    model : torch.nn.Module
        Model whose `state_dict` is saved.
    optimizer : torch.optim.Optimizer
        Optimizer whose `state_dict` is saved.
    cursor : BatchCursor
        Position in the batch stream.
    scheduler : torch.optim.lr_scheduler.LRScheduler or None, default None
        Scheduler whose `state_dict` is saved.
    generators : Mapping[str, torch.Generator] or None, default None
        Named generators whose states are saved with the global ones.
    """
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
    """Restore training state into matching objects.

    The checkpoint is read onto the CPU with weights-only unpickling. The
    model, optimizer, scheduler, and random states are restored only after
    every compatibility check has passed.

    Parameters
    ----------
    path : str or Path
        Checkpoint written by `save_training_state`.
    model : torch.nn.Module
        Model to load parameters into.
    optimizer : torch.optim.Optimizer
        Optimizer to load state into.
    identity : str
        Identity of the batch stream about to be replayed.
    scheduler : torch.optim.lr_scheduler.LRScheduler or None, default None
        Scheduler to load state into. It must be given exactly when one was
        saved.
    generators : Mapping[str, torch.Generator] or None, default None
        Generators to restore, with the saved names and devices.

    Returns
    -------
    BatchCursor
        The saved position in the batch stream.

    Raises
    ------
    ValueError
        If the checkpoint format is unsupported, the stream identity differs,
        a scheduler is present on one side only, or the saved random state
        cannot be restored in this process.
    """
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
