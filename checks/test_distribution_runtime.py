"""Use a consumer's installed Python factory from an ordinary QVR program."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
from qvr_lm.distribution_provider import from_options


def test_installed_model_factory_exposes_qvr_training_and_sampling(tmp_path):
    root = Path(__file__).resolve().parents[1]
    package = tmp_path / "example_distribution-1.0.dist-info"
    package.mkdir()
    (package / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: example-distribution\nVersion: 1.0\n"
    )
    (package / "entry_points.txt").write_text(
        "[qvr_lm.distributions]\ncustom = example_dist:load\n"
    )
    (tmp_path / "example_dist.py").write_text(
        "from qvr_lm import FiniteLanguageModel\n"
        "def load(words):\n    return FiniteLanguageModel(words)\n"
    )
    (tmp_path / "runtime.json").write_text(
        json.dumps(
            {
                "providers": [
                    "core",
                    {
                        "name": "lm_distribution",
                        "options": {
                            "model": "custom",
                            "options": {"words": ["", "sleep", "slept"]},
                            "learning_rate": 0.05,
                        },
                    },
                ]
            }
        )
    )
    source = tmp_path / "consumer.qvr.md"
    source.write_text(
        "# Queries\n```qvr\nimport lm.runtime as R\nimport std.data as D\n"
        "export define trial() : Real !{} =\n"
        '    let first <- R.observe("slept")\n'
        '    let cost <- R.prefer("slept", "sleep")\n'
        "    let drawn <- R.sample(18)\n"
        "    let seen <- R.log_mass(drawn)\n"
        '    let absent <- R.log_mass("other")\n'
        "    case (seen, absent)\n"
        "        (D.Some(value), D.None) =>\n            return first + cost\n"
        "        (_, _) =>\n            return -1.0\n```\n"
    )
    (tmp_path / "qvr.toml").write_text(
        '[package]\nname="consumer"\nversion="0.1.0"\nmodules=["consumer"]\n'
        f"[dependencies]\nlm={{path={json.dumps(str(root))}}}\n"
    )

    def run(*args):
        call = [
            sys.executable,
            "-c",
            "from quivers.cli import main; raise SystemExit(main())",
            *args,
        ]
        return subprocess.run(
            call, cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout

    from math import log

    run("lock", "--jobs", "2")
    output = run("run", source.name, "trial", "--runtime", "runtime.json", "--json")
    assert json.loads(output)["value"] == pytest.approx(log(3) + log(2))


@pytest.mark.parametrize(
    "settings",
    [
        {"model": "missing-for-this-test"},
        {"model": "lexicon", "options": {"words": []}},
        {"model": "lexicon", "options": {"words": ["a", "a"]}},
        {"model": "lexicon", "extra": True},
    ],
)
def test_runtime_requires_an_unambiguous_model_factory(settings):
    with pytest.raises(ValueError):
        from_options(settings)
