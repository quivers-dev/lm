"""Check release gates without sending requests or using credentials."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from quivers.packages import atindex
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
    entry = SimpleNamespace(
        url=URL, commit=SHA, subdir="", documentation="https://docs.example/demo"
    )
    state = SimpleNamespace(
        existing=False,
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

    def publish(*args, repository, dry_run=False):
        state.calls.append(("publish", dry_run, repository))
        if not dry_run:
            state.existing = True
        return entry, state.record.uri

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
        ),
    )
    monkeypatch.setattr(atindex, "connect_repository", lambda *_: public)
    monkeypatch.setattr(atindex, "connect_owned_repository", lambda url: ("owned", url))
    monkeypatch.setattr(release, "publish_record", publish)
    monkeypatch.setattr(ci, "call", lambda *args, **kw: state.calls.append((args, kw)))
    return state


def test_plan_uses_read_only_repository_and_requests_review_once_published(
    registry, monkeypatch
):
    ci.record_release("plan", MANIFEST, CFG["release"])
    assert registry.calls[0][:2] == ("publish", True)
    assert len(registry.calls) == 1
    monkeypatch.delenv("QVR_ATPROTO_IDENTIFIER", raising=False)
    monkeypatch.delenv("QVR_ATPROTO_APP_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="release credential"):
        ci.record_release("publish", MANIFEST, CFG["release"])
    monkeypatch.setenv("QVR_ATPROTO_IDENTIFIER", "test.example")
    monkeypatch.setenv("QVR_ATPROTO_APP_PASSWORD", "placeholder")
    registry.calls.clear()
    ci.record_release("publish", MANIFEST, CFG["release"])
    assert registry.calls[1] == ("publish", False, ("owned", "at://" + DID))
    assert registry.calls[2][0] == (
        "qvr",
        "request-grant",
        "--index",
        "at://" + DID,
        "demo",
    )
    registry.calls.clear()
    ci.record_release("publish", MANIFEST, CFG["release"])
    assert len(registry.calls) == 1
    assert registry.calls[0][0][:2] == ("qvr", "request-grant")


def test_release_preserves_immutable_pins(registry):
    registry.existing = True
    registry.record.entry.commit = "1" * 40
    with pytest.raises(ValueError, match="another source"):
        ci.record_release("plan", MANIFEST, CFG["release"])
    registry.record.entry.commit = SHA
    registry.yanked = True
    with pytest.raises(ValueError, match="yanked"):
        ci.record_release("plan", MANIFEST, CFG["release"])
    assert not registry.calls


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
    ci.record_release("verify", MANIFEST, CFG["release"])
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
