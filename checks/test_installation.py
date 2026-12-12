"""Exercise a path dependency and provider discovery through the public CLI."""

import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import tomllib


def test_locked_consumer_can_call_an_installed_checkpoint_provider(tmp_path, make_lm):
    root = Path(__file__).resolve().parents[1]
    manifest = tomllib.loads((root / "qvr.toml").read_text())
    (tmp_path / "qvr.toml").write_text(
        '[package]\nname = "consumer"\nversion = "0.1.0"\nmodules = ["consumer"]\n'
        f"[dependencies]\nlm = {{path = {json.dumps(str(root))}}}\n"
    )
    (tmp_path / "consumer.qvr.md").write_text(
        "# A completion score\n```qvr\nimport lm.checkpoint as C\n"
        'export define trial() : Real !{} =\n    C.log_probability("the child", "slept")\n```\n'
    )
    lm = make_lm("causal")
    lm.save(tmp_path / "model")
    (tmp_path / "runtime.json").write_text(
        json.dumps(
            {
                "providers": [
                    "core",
                    {
                        "name": "lm",
                        "options": {
                            "source": str(tmp_path / "model"),
                            "local_files_only": True,
                        },
                    },
                ]
            }
        )
    )

    def qvr(*args):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "from quivers.cli import main; raise SystemExit(main())",
                *args,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    qvr("lock", "--jobs", "2")
    lock = tomllib.loads((tmp_path / "qvr.lock").read_text())
    packages = {p["name"]: p for p in lock["package"]}
    assert packages["std"]["version"] == version("quivers")
    assert packages["lm"]["version"] == manifest["package"]["version"]
    qvr("build", "--offline")
    result = json.loads(
        qvr("run", "consumer.qvr.md", "trial", "--json", "--runtime", "runtime.json")
    )
    assert result["value"] == lm.log_probability("the child", "slept")


def test_native_models_load_without_transformers_or_peft():
    script = """
import sys
sys.modules["transformers"] = None
sys.modules["peft"] = None
from qvr_lm import Batch, TokenTrainer
from qvr_lm.recurrent import RecurrentLM
from qvr_lm.objectives import preference_loss
import torch
assert RecurrentLM(5, 3)(torch.tensor([[0, 1]])).shape == (1, 5)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
