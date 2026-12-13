import json
from math import exp, inf
import random

import pytest

from qvr_lm.evaluation import (
    EvaluationSpec,
    evaluate_batches,
    evaluate_benchmarks,
    evaluate_strings,
    fingerprint_files,
    fingerprint_tokenizer,
    write_report,
)
from qvr_lm.ngram import fit_kneser_ney


def _spec(tokenizer, unit):
    return EvaluationSpec(
        "test model", "fixture-1", tokenizer, "corpus fixture", "test", {"unit": unit}
    )


def test_heldout_token_scores_are_weighted_by_positions(make_lm, tmp_path):
    lm = make_lm("causal")
    batches = [
        lm.batch("the child", targets="slept"),
        lm.batch("child", targets="fell asleep"),
    ]
    spec = _spec(fingerprint_tokenizer(lm.tokenizer), "token")
    lm.model.train()
    report = evaluate_batches(lm, iter(batches), spec)
    logp = sum(lm.score(batch)[0].item() for batch in batches)
    assert report.observations == 3
    assert report.log_probability == pytest.approx(logp, rel=1e-6)
    assert report.cross_entropy == pytest.approx(-logp / 3)
    assert report.perplexity == pytest.approx(exp(-logp / 3))
    assert lm.model.training
    path = tmp_path / "report.json"
    write_report(path, report)
    assert json.loads(path.read_text())["spec"]["revision"] == "fixture-1"
    assert len(fingerprint_files([path])) == 64
    assert spec.tokenizer == fingerprint_tokenizer(make_lm("causal").tokenizer)
    lm.tokenizer.padding_side = "left"
    assert spec.tokenizer != fingerprint_tokenizer(lm.tokenizer)


def test_string_scores_include_termination_and_preserve_empty_and_zero_mass(tmp_path):
    model = fit_kneser_ney(["the child slept", "child slept"], order=2)
    sentences = ["the child slept", ""]
    spec = _spec("whitespace", "string")
    report = evaluate_strings(model, sentences, spec)
    assert report.observations == 2
    assert report.log_probability == pytest.approx(sum(map(model.log_mass, sentences)))
    empty = evaluate_strings(model, [], spec)
    assert empty.observations == empty.log_probability == 0
    assert empty.cross_entropy is empty.perplexity is None

    class PointMass:
        def log_mass(self, word):
            return 0 if word == "yes" else -inf

    impossible = evaluate_strings(PointMass(), ["yes", "no"], spec)
    assert impossible.cross_entropy == impossible.perplexity == inf
    path = tmp_path / "zero-mass.json"
    write_report(path, impossible)
    assert json.loads(path.read_text())["log_probability"] == "-inf"


def test_masked_scores_identify_the_unit(make_lm):
    lm = make_lm("masked")
    batch = lm.batch("the child slept", mask_positions=[[2]])
    report = evaluate_batches(lm, [batch], _spec("fixture", "masked_token"))
    assert report.unit == "masked_token" and report.observations == 1


def test_harness_on_local_multiple_choice_task(make_lm, tmp_path, monkeypatch):
    pytest.importorskip("lm_eval")
    from lm_eval.tasks import TaskManager

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    data = tmp_path / "evaluation.jsonl"
    data.write_text(
        json.dumps(
            {"question": "the child", "choices": ["slept", "fell asleep"], "answer": 0}
        )
        + "\n"
    )
    task = tmp_path / "qvr_lm_fixture.yaml"
    task.write_text(f'''task: qvr_lm_fixture
dataset_path: json
dataset_kwargs:
  data_files:
    test: "{data}"
test_split: test
output_type: multiple_choice
doc_to_text: question
doc_to_choice: choices
doc_to_target: answer
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
''')
    spec = _spec("fixture", "accuracy")
    lm = make_lm("causal")
    lm.model.train()
    random.seed(221)
    state = random.getstate()
    report = evaluate_benchmarks(
        lm,
        ["qvr_lm_fixture"],
        spec,
        seed=7,
        task_manager=TaskManager(include_path=str(tmp_path), include_defaults=False),
    )
    assert report["seed"] == 7 and report["harness_version"].startswith("0.4.")
    assert report["harness"]["results"]["qvr_lm_fixture"]["acc,none"] in {0.0, 1.0}
    path = tmp_path / "evaluation.json"
    write_report(path, report)
    assert json.loads(path.read_text())["tasks"] == ["qvr_lm_fixture"]
    assert lm.model.training and random.getstate() == state
