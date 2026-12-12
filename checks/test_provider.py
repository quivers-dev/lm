from pathlib import Path

import pytest
from quivers.dsl import load
from quivers.qiec import CoreRuntimeProvider, RuntimeConfiguration, run_named
from quivers.qiec.numbers import host_value
from qvr_lm.provider import CheckpointProvider, from_options

ROOT = Path(__file__).resolve().parents[1]


def run(lm, module, name, *args):
    runtime = RuntimeConfiguration(
        selections=(),
        providers=(CoreRuntimeProvider(), CheckpointProvider(lm, learning_rate=0.01)),
    )
    return host_value(
        run_named(
            load(ROOT / "lm" / f"{module}.qvr.md").qiec, name, args, runtime=runtime
        ).value
    )


@pytest.mark.parametrize("task", ["causal", "masked", "seq2seq"])
def test_checked_qvr_queries_use_real_checkpoint(make_lm, task):
    lm = make_lm(task)
    context = "the child [MASK]" if task == "masked" else "the child"
    name = "masked_log_probability" if task == "masked" else "log_probability"
    assert run(lm, "checkpoint", name, context, "slept") == pytest.approx(
        getattr(lm, name)(context, "slept")
    )
    if task == "causal":
        assert run(lm, "checkpoint", "terminated_encoding", "") == pytest.approx(
            lm.terminated_log_probability([])
        )
    if task == "masked":
        assert run(lm, "checkpoint", "fill_mask", context) == lm.fill_mask(context)
    else:
        assert run(lm, "checkpoint", "complete", context, 2) == lm.complete(context, 2)


def test_adaptation_updates_the_bound_model(make_lm):
    lm = make_lm("causal")
    before = lm.log_probability("the child", "slept")
    gain = run(lm, "adaptation", "transfer", "the child", "slept", "the child", "slept")
    assert gain > 0
    assert gain == pytest.approx(lm.log_probability("the child", "slept") - before)


def test_runtime_rejects_unknown_options():
    with pytest.raises(ValueError, match="source"):
        from_options({})
    with pytest.raises(ValueError, match="unknown"):
        from_options({"source": "unused", "typo": 2})


def test_imported_handlers_resolve_in_a_consumer(make_lm):
    lm = make_lm("causal")
    program = load(ROOT / "lm/examples/query.qvr.md")
    runtime = RuntimeConfiguration(
        selections=(), providers=(CoreRuntimeProvider(), CheckpointProvider(lm))
    )
    assert host_value(
        run_named(program.qiec, "opening", ("the child",), runtime=runtime).value
    ) == lm.complete("the child", 8)
    assert isinstance(
        host_value(
            run_named(program.qiec, "adaptation_gain", (), runtime=runtime).value
        ),
        float,
    )
