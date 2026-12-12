"""Check release gates without sending requests or using credentials."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from quivers.packages import atindex
from quivers.packages.index import IndexEntry
from quivers.packages.lockfile import LockedModule
from quivers.packages.versions import Version

spec = importlib.util.spec_from_file_location(
    "qvr_ci", Path(__file__).with_name("qvr-ci.py")
)
assert spec and spec.loader
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

SHA = "f" * 40
DID = "did:plc:" + "a" * 24
URL = "https://github.com/example/demo.git"
CFG = {
    "release": {
        "publisher": DID,
        "index": DID,
        "repository": "example/demo",
        "branch": "main",
    }
}
MANIFEST = {"package": {"name": "demo", "version": "1.2.3", "modules": ["demo"]}}


@pytest.fixture
def event(tmp_path):
    path = tmp_path / "event.json"
    data = {
        "action": "published",
        "release": {"tag_name": "v1.2.3", "draft": False, "prerelease": False},
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    env = {
        "GITHUB_EVENT_PATH": str(path),
        "GITHUB_EVENT_NAME": "release",
        "GITHUB_SHA": SHA,
        "GITHUB_REPOSITORY": "example/demo",
        "GITHUB_REF": "refs/tags/v1.2.3",
    }
    return path, data, env


def test_release_requires_its_exact_annotated_tag_on_main(event, monkeypatch):
    calls = []

    def git(*args):
        calls.append(args)
        return SHA

    monkeypatch.setattr(ci, "git", git)
    assert ci.release_sha(MANIFEST, CFG["release"], event[2]) == ("v1.2.3", URL, SHA)
    assert calls[-1] == ("merge-base", "--is-ancestor", SHA, "origin/main")
    calls.clear()
    monkeypatch.setattr(ci, "git", lambda *args: next(shas))
    shas = iter((SHA, "1" * 40))
    with pytest.raises(ValueError, match="checkout"):
        ci.release_sha(MANIFEST, CFG["release"], event[2])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("GITHUB_EVENT_NAME", "workflow_dispatch"),
        ("GITHUB_REPOSITORY", "fork/demo"),
        ("GITHUB_REF", "refs/heads/main"),
    ],
)
def test_release_has_no_branch_or_fork_path(event, field, value):
    with pytest.raises(ValueError):
        ci.release_sha(MANIFEST, CFG["release"], {**event[2], field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tag_name", "v1.2.4"),
        ("draft", True),
        ("prerelease", True),
    ],
)
def test_release_has_no_draft_or_prerelease_path(event, field, value):
    path, data, env = event
    data["release"][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="stable release tag"):
        ci.release_sha(MANIFEST, CFG["release"], env)


@pytest.fixture
def registry(monkeypatch, tmp_path):
    from quivers.packages import release

    version = Version.parse("1.2.3")
    entry = IndexEntry(
        name="demo",
        version=version,
        url=URL,
        commit=SHA,
        documentation="https://docs.example/demo",
        modules=(LockedModule(path="demo", core="a" * 64, interface="b" * 64),),
    )
    state = SimpleNamespace(
        existing=False,
        plan=tmp_path / "plan.json",
        yanked=False,
        grant=None,
        calls=[],
        record=SimpleNamespace(
            uri=f"at://{DID}/dev.quivers.package.version/demo:1.2.3",
            cid="cid",
            entry=entry,
        ),
    )
    public = SimpleNamespace(get_record=lambda *_: state.grant)

    def prepare(*args, repository, dry_run):
        assert dry_run is True and repository is public
        state.calls.append(("plan",))
        return entry, state.record.uri

    def publish(entry_to_write):
        assert entry_to_write == entry
        state.calls.append(("write",))
        state.existing = True
        return state.record

    monkeypatch.setattr(ci, "ROOT", tmp_path)
    monkeypatch.setattr(ci, "release_sha", lambda *_: ("v1.2.3", URL, SHA))
    monkeypatch.setattr(
        atindex,
        "Publisher",
        lambda _: SimpleNamespace(
            versions=lambda _: (version,) if state.existing else (),
            available=lambda _: (
                (version,) if state.existing and not state.yanked else ()
            ),
            version=lambda *_: state.record,
            publish=publish,
        ),
    )
    monkeypatch.setattr(atindex, "connect_repository", lambda *_: public)
    monkeypatch.setattr(atindex, "connect_owned_repository", lambda url: ("owned", url))
    monkeypatch.setattr(release, "publish_record", prepare)
    monkeypatch.setattr(ci, "call", lambda *args, **kw: state.calls.append((args, kw)))
    return state


def test_write_uses_approved_plan_without_a_second_build(registry, monkeypatch):
    output = registry.plan.parent / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    ci.record_release("plan", MANIFEST, CFG["release"], registry.plan)
    assert registry.calls == [("plan",)]
    digest = sha256(registry.plan.read_bytes()).hexdigest()
    assert output.read_text() == f"sha256={digest}\n"
    monkeypatch.delenv("QVR_ATPROTO_IDENTIFIER", raising=False)
    monkeypatch.delenv("QVR_ATPROTO_APP_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="release credential"):
        ci.record_release("publish", MANIFEST, CFG["release"], registry.plan)
    monkeypatch.setenv("QVR_ATPROTO_IDENTIFIER", "test.example")
    monkeypatch.setenv("QVR_ATPROTO_APP_PASSWORD", "placeholder")
    monkeypatch.setenv("QVR_PUBLICATION_PLAN_SHA256", digest)
    registry.calls.clear()
    ci.record_release("publish", MANIFEST, CFG["release"], registry.plan)
    assert registry.calls[0] == ("write",)
    assert registry.calls[1][0] == (
        "qvr",
        "request-grant",
        "--index",
        "at://" + DID,
        "demo",
    )
    registry.calls.clear()
    ci.record_release("publish", MANIFEST, CFG["release"], registry.plan)
    assert len(registry.calls) == 1
    assert registry.calls[0][0][:2] == ("qvr", "request-grant")


def test_release_preserves_immutable_pins(registry):
    registry.existing = True
    original = registry.record.entry
    registry.record.entry = original.with_(commit="1" * 40)
    with pytest.raises(ValueError, match="another source"):
        ci.record_release("plan", MANIFEST, CFG["release"], registry.plan)
    registry.record.entry = original
    registry.yanked = True
    with pytest.raises(ValueError, match="yanked"):
        ci.record_release("plan", MANIFEST, CFG["release"], registry.plan)
    assert not registry.calls


@pytest.mark.parametrize(
    ("identity", "versions", "mutate", "message"),
    [
        ({"tag": "v2.0.0"}, {}, False, "another release"),
        ({"tag": "v1.2.3"}, {"1.2.2": "new"}, False, "changed since planning"),
        ({"tag": "v1.2.3"}, {}, True, "registry job's digest"),
    ],
)
def test_publication_plan_rejects_drift(tmp_path, identity, versions, mutate, message):
    plan = tmp_path / "plan.json"
    ci.write_plan(plan, {"tag": "v1.2.3"}, {}, {"record": "plan"})
    digest = sha256(plan.read_bytes()).hexdigest()
    if mutate:
        plan.write_bytes(plan.read_bytes() + b" ")
    with pytest.raises(ValueError, match=message):
        ci.read_plan(plan, identity, versions, digest)


@pytest.mark.parametrize("mismatch", ["sha", "branch", "event", "step", None])
def test_release_requires_executed_source_matrix(monkeypatch, mismatch):
    run = {
        "head_sha": SHA,
        "head_branch": "main",
        "event": "push",
        "status": "completed",
        "conclusion": "success",
        "id": 7,
        "html_url": "https://github.com/example/demo/actions/runs/7",
    }
    if mismatch == "sha":
        run["head_sha"] = "1" * 40
    if mismatch == "branch":
        run["head_branch"] = "topic"
    if mismatch == "event":
        run["event"] = "pull_request"
    jobs = [
        {
            "name": f"Check literate sources ({os})",
            "head_sha": SHA,
            "status": "completed",
            "conclusion": "success",
            "steps": [
                {
                    "name": "Run python .github/qvr-ci.py source",
                    "conclusion": "skipped"
                    if mismatch == "step" and os == "macos-15"
                    else "success",
                }
            ],
        }
        for os in ("ubuntu-latest", "macos-15")
    ]

    def api(path):
        if "/workflows/check.yml/runs?" in path:
            assert f"head_sha={SHA}" in path
            assert "branch=main" in path
            assert "event=push" in path
            return {"workflow_runs": [run]}
        assert path == "repos/example/demo/actions/runs/7/jobs"
        return {"jobs": jobs}

    monkeypatch.setattr(ci, "github_api", api)
    if mismatch is None:
        ci.require_main_ci(CFG["release"], SHA)
    else:
        with pytest.raises(ValueError, match="both source checks"):
            ci.require_main_ci(CFG["release"], SHA)


def test_consumer_replays_the_expected_git_and_record_pins(registry, monkeypatch):
    registry.existing = True
    calls = []

    def call(*args, cwd, env=None):
        calls.append(args)
        if args[:2] == ("qvr", "add"):
            (cwd / "qvr.lock").write_text(
                '[[package]]\nname="demo"\nversion="1.2.3"\nrecord="cid"\ncommit="'
                + SHA
                + '"\n'
            )
        if args[1] == "build":
            assert env["GIT_ALLOW_PROTOCOL"] == ""

    monkeypatch.setattr(ci, "call", call)
    ci.record_release("verify", MANIFEST, CFG["release"], registry.plan)
    assert calls == [
        ("qvr", "add", f"@{DID}/demo@1.2.3"),
        ("qvr", "fetch"),
        ("qvr", "build", "--offline"),
    ]


def test_the_built_checkout_is_still_literate(tmp_path):
    (tmp_path / "qvr.toml").write_text(
        '[package]\nname = "demo"\nversion = "1.2.3"\nmodules = ["demo"]\n'
    )
    (tmp_path / "README.md").write_text("[Source](demo.qvr.md)")
    (tmp_path / "demo.qvr.md").write_text("# Demo")
    cache = tmp_path / ".qvr"
    cache.mkdir()
    (cache / "dependency.qvr").write_text("")
    assert ci.source_manifest(tmp_path)["package"]["modules"] == ["demo"]
    (tmp_path / "demo.qvr").write_text("")
    with pytest.raises(ValueError, match="Generated .qvr"):
        ci.source_manifest(tmp_path)
