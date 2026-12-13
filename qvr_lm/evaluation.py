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
    """Hash the ordered contents of a corpus or model's component files."""
    digest = sha256()
    for path in map(Path, paths):
        with path.open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def fingerprint_tokenizer(tokenizer) -> str:
    """Identify a fast tokenizer's tokenization, special tokens, and chat template."""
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
    model: str
    revision: str
    tokenizer: str
    dataset: str
    split: str
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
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
    spec: EvaluationSpec
    unit: str
    observations: int
    log_probability: float

    @property
    def cross_entropy(self) -> float | None:
        return -self.log_probability / self.observations if self.observations else None

    @property
    def perplexity(self) -> float | None:
        entropy = self.cross_entropy
        if entropy is None:
            return None
        try:
            return exp(entropy)
        except OverflowError:
            return inf

    def as_dict(self):
        return {
            **asdict(self),
            "cross_entropy": self.cross_entropy,
            "perplexity": self.perplexity,
        }


def _log_probability(value) -> float:
    result = float(value)
    if isnan(result) or result > 1e-6:
        raise ValueError("expected a log probability in nats")
    return min(result, 0.0)


def evaluate_batches(checkpoint: Checkpoint, batches: Iterable, spec: EvaluationSpec):
    """Sum selected token scores before dividing by the number of selected tokens."""
    count = 0

    def scores():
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
    """Score complete strings in nats, allowing numeric or tensor-valued scorers."""
    count = 0
    mode = evaluating(model) if isinstance(model, torch.nn.Module) else nullcontext()

    def scores():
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
    """Run LM Evaluation Harness tasks with a loaded checkpoint or harness LM."""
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
    """Write JSON, representing nonfinite metric values by their names."""
    values = report.as_dict() if isinstance(report, LikelihoodReport) else report
    Path(path).write_text(
        json.dumps(_json_values(values), allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
