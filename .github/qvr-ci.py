"""Check a literate package and publish an approved GitHub release."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

import tomlkit

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".github" / "qvr-ci.toml"
TAG = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
SHA = re.compile(r"[a-f0-9]{40}")
SLUG = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
DID = re.compile(r"did:(?:plc:[a-z2-7]{24}|web:[A-Za-z0-9.-]+)")


def call(*args: str, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    """Run a check without interpolating any fields through a shell."""
    subprocess.run(args, cwd=cwd, env=env, check=True)


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def source_manifest(root: Path) -> dict:
    manifest = load(root / "qvr.toml")
    package = manifest["package"]
    source = root / package.get("source", ".")
    modules = set(package["modules"])
    if not modules or not source.resolve().is_relative_to(root.resolve()):
        raise ValueError(
            "The manifest must expose at least one public module from its source tree."
        )
    actual = {f for f in source.glob("*.qvr.md")} | set(
        (source / package["name"]).rglob("*.qvr.md")
    )
    private = source / package["name"] / "examples"
    if (actual - {f for f in actual if f.is_relative_to(private)}) != {
        source.joinpath(*m.split(".")).with_suffix(".qvr.md") for m in modules
    }:
        raise ValueError("The manifest and the public literate modules disagree.")
    plain = [*source.glob("*.qvr"), *(source / package["name"]).rglob("*.qvr")]
    if any(path.is_file() for path in plain):
        raise ValueError(
            "Keep the source in .qvr.md. Generated .qvr copies do not belong in Git."
        )
    for page in [*actual, root / "README.md"]:
        for link in re.findall(
            r"\]\((?!https?://|mailto:|#)([^)\s#]+\.md)(?:#[^)\s]*)?\)",
            page.read_text(encoding="utf-8"),
        ):
            if (
                not (page.parent / link).resolve().is_relative_to(root.resolve())
                or not (page.parent / link).is_file()
            ):
                raise ValueError(
                    f"{page.relative_to(root)} links to a missing file: {link}"
                )
    return manifest


def setup_sources(root: Path, config: dict, parent: Path) -> Path:
    """Resolve against reviewed source pins before the dependencies have releases."""
    dest = parent / source_manifest(root)["package"]["name"]
    shutil.copytree(
        root,
        dest,
        ignore=shutil.ignore_patterns(
            ".git", ".qvr", "qvr.lock", ".venv", "__pycache__", ".pytest_cache",
            ".ruff_cache", "build", "dist", "*.egg-info"
        ),
    )
    deps = config.get("bootstrap", {})
    trees = {dest: source_manifest(dest)}
    for name, ref in deps.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name == dest.name:
            raise ValueError(f"Invalid bootstrap dependency name {name}.")
        repo, sha = ref["repository"], ref["commit"]
        if not SLUG.fullmatch(repo) or not SHA.fullmatch(sha):
            raise ValueError(f"Invalid source pin for {name}.")
        directory = parent / name
        directory.mkdir()
        git("init", "-q", cwd=directory)
        git(
            "fetch",
            "-q",
            "--no-tags",
            "--depth=1",
            f"https://github.com/{repo}.git",
            sha,
            cwd=directory,
        )
        git("checkout", "-q", "--detach", sha, cwd=directory)
        trees[directory] = source_manifest(directory)
        if trees[directory]["package"]["name"] != name:
            raise ValueError(f"Source pin for {name} identifies another package.")
    root_deps = set(trees[dest].get("dependencies", {}))
    seen = root_deps.copy()
    frontier = list(root_deps)
    while frontier:
        name = frontier.pop()
        if name not in deps:
            raise ValueError(f"Missing bootstrap source pin for {name}.")
        for indirect in trees[parent / name].get("dependencies", {}):
            if indirect not in seen:
                frontier.append(indirect)
                seen.add(indirect)
    if set(deps) != seen:
        raise ValueError("Remove unused bootstrap pins.")
    from quivers.packages.versions import Version, parse_requirement

    for directory in trees:
        path = directory / "qvr.toml"
        text = tomlkit.parse(path.read_text(encoding="utf-8"))
        for name, declaration in trees[directory].get("dependencies", {}).items():
            if not isinstance(declaration, str):
                raise ValueError(
                    "The source rehearsal expects registry version minima."
                )
            minimum = parse_requirement(declaration)
            selected = Version.parse(trees[parent / name]["package"]["version"])
            if not minimum.compatible(selected) or selected.key() < minimum.key():
                raise ValueError(
                    f"Update the source pin for {name} to satisfy {declaration}."
                )
            text["dependencies"][name] = {"path": f"../{name}"}
        path.write_text(tomlkit.dumps(text), encoding="utf-8")
    return dest


def test_package(root: Path) -> None:
    """Fetch the lock, build from cached pins and run every literate check."""
    call("qvr", "lock", cwd=root)
    call("qvr", "fetch", cwd=root)
    env = dict(os.environ, GIT_ALLOW_PROTOCOL="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HUB_OFFLINE="1")
    call("qvr", "build", "--offline", cwd=root, env=env)
    call("qvr", "test", "--no-cache", ".", cwd=root, env=env)
    if (root / "checks").exists():
        call("python", "-m", "pytest", "-q", "checks", cwd=root, env=env)


def release_sha(
    manifest: dict, cfg: dict, environ: dict[str, str]
) -> tuple[str, str, str]:
    """Require a stable release event, matching manifest, exact tag and main ancestry."""
    tag = "v" + manifest["package"]["version"]
    repo = cfg["repository"]
    if not TAG.fullmatch(tag) or not SLUG.fullmatch(repo):
        raise ValueError(
            "Expected a repository slug and stable vMAJOR.MINOR.PATCH tag."
        )
    if (
        environ["GITHUB_REPOSITORY"] != repo
        or environ["GITHUB_EVENT_NAME"] != "release"
    ):
        raise ValueError("Publication requires a GitHub release from this repository.")
    event = json.loads(Path(environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    release = event["release"]
    if (
        event["action"] != "published"
        or release["tag_name"] != tag
        or release["draft"]
        or release["prerelease"]
        or environ["GITHUB_REF"] != f"refs/tags/{tag}"
    ):
        raise ValueError("The stable release tag must match qvr.toml.")
    head = git("rev-parse", "HEAD")
    if not SHA.fullmatch(environ.get("GITHUB_SHA", "")):
        raise ValueError("Expected a full event commit.")
    if head != git("rev-parse", f"refs/tags/{tag}^{{commit}}") or head != git(
        "rev-parse", environ["GITHUB_SHA"] + "^{commit}"
    ):
        raise ValueError("The checkout, event commit and tag must agree.")
    git("merge-base", "--is-ancestor", head, f"origin/{cfg['branch']}")
    return tag, f"https://github.com/{repo}.git", head


def current_version(release, name: str, version, origin: str, sha: str):
    from quivers.packages.atindex import Publisher, connect_repository

    publisher = Publisher(connect_repository("at://" + release["publisher"]))
    if version not in publisher.versions(name):
        return None
    record = publisher.version(name, version)
    if (
        version not in publisher.available(name)
        or record.entry.url != origin
        or record.entry.commit != sha
        or record.entry.subdir
    ):
        raise ValueError(
            "The version already exists with another source or has been yanked."
        )
    return record


def record_release(mode: str, manifest: dict, cfg: dict) -> None:
    """Plan, publish once, or replay the registry record in a fresh consumer."""
    from quivers.packages import atindex
    from quivers.packages.atnames import ENTRY_COLLECTION, package_uri
    from quivers.packages.git import GitCache
    from quivers.packages.release import publish_record
    from quivers.packages.versions import Version

    _, origin, sha = release_sha(manifest, cfg, os.environ)
    name = manifest["package"]["name"]
    version = Version.parse(manifest["package"]["version"])
    did, index = cfg["publisher"], "at://" + cfg["index"]
    if not DID.fullmatch(did) or not DID.fullmatch(cfg["index"]):
        raise ValueError(
            "Declare the publisher and index by public DID in qvr-ci.toml."
        )
    publisher = "at://" + did
    expected = package_uri(did, name)

    def granted() -> bool:
        grant = atindex.connect_repository(index).get_record(ENTRY_COLLECTION, name)
        if grant is None:
            return False
        if atindex.parse_grant(grant.value, where=index).package != expected:
            raise ValueError("The index already grants this name to another publisher.")
        return True

    exists = current_version(cfg, name, version, origin, sha)
    if mode == "verify":
        if exists is None:
            raise ValueError("The live registry version was not found.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qvr.toml").write_text(
                '[package]\nname = "release_check"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
            (root / "release_check.qvr").write_text(
                f"import {manifest['package']['modules'][0]}\n", encoding="utf-8"
            )
            call("qvr", "add", f"@{did}/{name}@{version.render()}", cwd=root)
            lock = load(root / "qvr.lock")
            choice = next(p for p in lock["package"] if p["name"] == name)
            if (
                choice["commit"] != sha
                or choice["version"] != version.render()
                or choice["record"] != exists.cid
            ):
                raise ValueError("A fresh consumer selected a different release.")
            call("qvr", "fetch", cwd=root)
            call(
                "qvr",
                "build",
                "--offline",
                cwd=root,
                env=dict(os.environ, GIT_ALLOW_PROTOCOL=""),
            )
        print(f"Verified {exists.uri} ({exists.cid}) at {sha}.")
        return

    already_granted = granted()
    if mode == "publish" and not all(
        os.environ.get(key)
        for key in ("QVR_ATPROTO_IDENTIFIER", "QVR_ATPROTO_APP_PASSWORD")
    ):
        raise ValueError(
            "Configure the package-index environment's release credential."
        )

    if exists is None:
        cache = GitCache(ROOT / ".qvr" / "publish")
        entry, uri = publish_record(
            publisher,
            origin,
            sha,
            cache,
            dry_run=True,
            repository=atindex.connect_repository(publisher),
        )
        print(
            f"Plan {uri} at {entry.commit}, with documentation {entry.documentation}."
        )
        if mode == "plan":
            return
        _, uri = publish_record(
            publisher,
            origin,
            sha,
            cache,
            repository=atindex.connect_owned_repository(publisher),
        )
        print(f"Published {uri}.")
    else:
        print(f"{exists.uri} already exists at the expected commit.")
    if mode == "publish" and not already_granted:
        # The request is idempotent. Only the index maintainer grants the name.
        call("qvr", "request-grant", "--index", index, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("source", "registry", "plan", "publish", "verify")
    )
    mode = parser.parse_args().mode
    config = load(CONFIG)
    manifest = source_manifest(ROOT)
    if mode == "source":
        call(
            "python",
            "-m",
            "pytest",
            "-q",
            ".github/test_qvr_ci.py",
            env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            test_package(setup_sources(ROOT, config, Path(tmp)))
    elif mode == "registry":
        test_package(ROOT)
    else:
        record_release(mode, manifest, config["release"])


if __name__ == "__main__":
    main()
