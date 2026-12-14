"""Held-out likelihood and reproducible benchmark reports."""

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from math import exp, fsum, inf, isfinite, isnan
from pathlib import Path

import torch

from .model import Checkpoint, evaluating, evaluation_mode
from .resume import _restore_rng, _rng_state


def fingerprint_files(paths) -> str:
    """Hash the ordered contents of a corpus or model's component files.

    The result is the SHA-256 digest of the concatenated SHA-256 digests of
    the files, so it depends on both the contents and the order.

    Parameters
    ----------
    paths : Iterable[str | Path]
        Files to read in binary mode, in order.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    digest = sha256()
    for path in map(Path, paths):
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def fingerprint_tokenizer(tokenizer) -> str:
    """Identify a fast tokenizer by a hash of its behavior-defining settings.

    The hash covers the serialized backend tokenizer, the special-token map,
    the chat template, the padding and truncation sides, and the maximum
    model length.

    Parameters
    ----------
    tokenizer : transformers.PreTrainedTokenizerFast
        A tokenizer with a `backend_tokenizer`.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest of the canonical JSON encoding.
    """
    payload = {
        "backend": json.loads(tokenizer.backend_tokenizer.to_str()),
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template": getattr(tokenizer, "chat_template", None),
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
        "model_max_length": tokenizer.model_max_length,
    }
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationSpec:
    """Identify what was evaluated and under which settings.

    Attributes
    ----------
    model : str
        Nonempty model identifier.
    revision : str
        Nonempty model revision.
    tokenizer : str
        Nonempty tokenizer identifier or fingerprint.
    dataset : str
        Nonempty dataset identifier or fingerprint.
    split : str
        Nonempty split name.
    settings : dict
        Further settings as a JSON object. The value is replaced by its JSON
        round trip, so tuples become lists and keys become strings.

    Raises
    ------
    ValueError
        If an identifying field is not a nonempty string, `settings` is not a
        `dict`, or `settings` contains a nonfinite float.
    TypeError
        If `settings` contains a value that JSON cannot encode.
    """

    model: str
    revision: str
    tokenizer: str
    dataset: str
    split: str
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate the identifying fields and normalize the settings to JSON.

        Raises
        ------
        ValueError
            If an identifying field is not a nonempty string, `settings` is not a
            `dict`, or `settings` contains a nonfinite float.
        TypeError
            If `settings` contains a value that JSON cannot encode.
        """
        fields = (self.model, self.revision, self.tokenizer, self.dataset, self.split)
        if any(not isinstance(value, str) or not value for value in fields):
            raise ValueError(
                "identify the model, revision, tokenizer, dataset, and split"
            )
        if not isinstance(self.settings, dict):
            raise ValueError("evaluation settings must be a JSON object")
        object.__setattr__(
            self, "settings", json.loads(json.dumps(self.settings, allow_nan=False))
        )


@dataclass(frozen=True)
class LikelihoodReport:
    """Total held-out log probability with its unit of observation.

    Attributes
    ----------
    spec : EvaluationSpec
        What was evaluated.
    unit : str
        The kind of observation counted: `"token"`, `"masked_token"`, or
        `"string"`.
    observations : int
        Number of scored units.
    log_probability : float
        Summed log probability of all units, in nats.
    """

    spec: EvaluationSpec
    unit: str
    observations: int
    log_probability: float

    @property
    def cross_entropy(self) -> float | None:
        """Compute the mean negative log probability per observation.

        Returns
        -------
        float or None
            `-log_probability / observations` in nats per unit, or `None` when
            there are no observations.
        """
        return -self.log_probability / self.observations if self.observations else None

    @property
    def perplexity(self) -> float | None:
        """Compute the exponential of the cross entropy.

        Returns
        -------
        float or None
            `exp(cross_entropy)`, positive infinity when the exponential
            overflows, or `None` when there are no observations.
        """
        entropy = self.cross_entropy
        if entropy is None:
            return None
        try:
            return exp(entropy)
        except OverflowError:
            return inf

    def as_dict(self):
        """Convert the report and its derived metrics to plain containers.

        Returns
        -------
        dict
            The fields (with `spec` as a nested `dict`) plus `cross_entropy` and
            `perplexity`.
        """
        return {
            **asdict(self),
            "cross_entropy": self.cross_entropy,
            "perplexity": self.perplexity,
        }


def _log_probability(value) -> float:
    """Convert a score to a float and check that it is a log probability.

    Parameters
    ----------
    value : float or torch.Tensor
        A number or scalar tensor in nats.

    Returns
    -------
    float
        The value, with positive rounding error of at most `1e-6` clamped to
        zero.

    Raises
    ------
    ValueError
        If the value is NaN or greater than `1e-6`.
    """
    result = float(value)
    if isnan(result) or result > 1e-6:
        raise ValueError("expected a log probability in nats")
    return min(result, 0.0)


def evaluate_batches(checkpoint: Checkpoint, batches: Iterable, spec: EvaluationSpec):
    """Compute the token-level held-out likelihood of a checkpoint.

    The selected token log probabilities of each batch are summed in double
    precision, and the batch totals are added with exact floating summation,
    so the mean is taken once over all selected tokens and not per batch. The
    model runs in evaluation mode without gradients.

    Parameters
    ----------
    checkpoint : Checkpoint
        The model to score with.
    batches : Iterable[Batch]
        Batches with labels built for the checkpoint's task.
    spec : EvaluationSpec
        Identification stored in the report.

    Returns
    -------
    LikelihoodReport
        Report whose unit is `"masked_token"` for a masked model and `"token"`
        otherwise.

    Raises
    ------
    ValueError
        If a batch total is NaN or positive, or a batch cannot be aligned with
        the model's logits.
    """
    count = 0

    def scores():
        """Generate the total log probability of each batch while counting tokens.

        Yields
        ------
        float
            Summed log probability in nats of one batch's selected tokens.
        """
        nonlocal count
        with evaluating(checkpoint.model):
            for batch in batches:
                values, mask = checkpoint.log_probs(batch)
                count += int(mask.sum())
                yield _log_probability(values.sum(dtype=torch.float64))

    logp = fsum(scores())
    unit = "masked_token" if checkpoint.task == "masked" else "token"
    return LikelihoodReport(spec, unit, count, logp)


def evaluate_strings(model, strings: Iterable, spec: EvaluationSpec):
    """Compute the string-level held-out likelihood of a whole-string scorer.

    Each string is scored by `model.log_mass`, which may return a number or a
    scalar tensor in nats. A module is scored in evaluation mode without
    gradients.

    Parameters
    ----------
    model : StringScorer
        Any object with `log_mass(word)`.
    strings : Iterable
        Complete strings in the model's representation.
    spec : EvaluationSpec
        Identification stored in the report.

    Returns
    -------
    LikelihoodReport
        Report with unit `"string"`.

    Raises
    ------
    ValueError
        If a score is NaN or greater than `1e-6`.
    """
    count = 0
    mode = evaluating(model) if isinstance(model, torch.nn.Module) else nullcontext()

    def scores():
        """Generate the log probability of each string while counting strings.

        Yields
        ------
        float
            Log probability in nats of one string.
        """
        nonlocal count
        with mode:
            for word in strings:
                count += 1
                yield _log_probability(model.log_mass(word))

    logp = fsum(scores())
    return LikelihoodReport(spec, "string", count, logp)


def evaluate_benchmarks(
    model,
    tasks: Iterable[str],
    spec: EvaluationSpec,
    *,
    batch_size: int = 1,
    fewshot: int = 0,
    seed: int = 0,
    limit: int | float | None = None,
    task_manager=None,
):
    """Run LM Evaluation Harness tasks and record the settings used.

    A `Checkpoint` is wrapped in the `lm_eval` Hugging Face backend and held
    in evaluation mode. Any other model is passed to `lm_eval` as given. The
    Python, NumPy, and PyTorch random states are restored afterwards, so the
    call does not disturb the caller's random streams.

    Parameters
    ----------
    model : Checkpoint or lm_eval.api.model.LM or str
        A loaded causal or seq2seq checkpoint, or a model accepted by
        `lm_eval.simple_evaluate`.
    tasks : str or Iterable[str]
        One or more `lm_eval` task names.
    spec : EvaluationSpec
        Identification stored in the result.
    batch_size : int, default 1
        Batch size of the backend built for a `Checkpoint`.
    fewshot : int, default 0
        Number of in-context examples per request.
    seed : int, default 0
        Seed for every random source of `lm_eval`.
    limit : int, float, or None, default None
        Cap on the examples per task, as a count or a fraction.
    task_manager : lm_eval.tasks.TaskManager or None, default None
        Task registry to resolve names with.

    Returns
    -------
    dict
        The keys `spec`, `harness_version`, `tasks`, `batch_size`, `fewshot`,
        `seed`, and `limit`, plus the `lm_eval` output under `harness`.

    Raises
    ------
    ValueError
        If no task is named, a task name is not a nonempty string, or the
        checkpoint is a masked model.
    """
    from lm_eval import simple_evaluate

    names = [tasks] if isinstance(tasks, str) else list(tasks)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("choose one or more named benchmark tasks")
    module = model.model if isinstance(model, Checkpoint) else None
    mode = evaluation_mode(module) if module is not None else nullcontext()
    rng = _rng_state(module, {})
    try:
        with mode:
            if isinstance(model, Checkpoint):
                if model.task == "masked":
                    raise ValueError(
                        "the benchmark backend needs a causal or encoder–decoder checkpoint"
                    )
                from lm_eval.models.huggingface import HFLM

                model = HFLM(
                    pretrained=module,
                    tokenizer=model.tokenizer,
                    backend=model.task,
                    batch_size=batch_size,
                )
            results = simple_evaluate(
                model=model,
                tasks=names,
                num_fewshot=fewshot,
                limit=limit,
                random_seed=seed,
                numpy_random_seed=seed,
                torch_random_seed=seed,
                fewshot_random_seed=seed,
                task_manager=task_manager,
                confirm_run_unsafe_code=False,
            )
    finally:
        _restore_rng(rng, {})
    return {
        "spec": asdict(spec),
        "harness_version": version("lm_eval"),
        "tasks": names,
        "batch_size": getattr(model, "batch_size", None),
        "fewshot": fewshot,
        "seed": seed,
        "limit": limit,
        "harness": results,
    }


def _json_values(value):
    """Convert a nested result to values that strict JSON can encode.

    Nonfinite floats, dtypes, and devices become their string names. Tuples
    become lists. Objects with a `tolist` method (tensors and arrays) are
    converted through it. Other values pass through unchanged.

    Parameters
    ----------
    value : JSON-like value, torch.Tensor, torch.dtype, or torch.device
        The value to convert, possibly nested in dicts, lists, and tuples.

    Returns
    -------
    dict, list, str, int, float, bool, or None
        The converted value.
    """
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_values(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_values(value.tolist())
    return value


def write_report(path: str | Path, report: LikelihoodReport | dict):
    """Write a report as indented JSON with sorted keys.

    Nonfinite metric values are written as their names (for instance `"inf"`).
    The file is UTF-8 and ends with a newline.

    Parameters
    ----------
    path : str or Path
        Destination file, overwritten if present.
    report : LikelihoodReport or dict
        A likelihood report or the result of `evaluate_benchmarks`.
    """
    values = report.as_dict() if isinstance(report, LikelihoodReport) else report
    Path(path).write_text(
        json.dumps(_json_values(values), allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
