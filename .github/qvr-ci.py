"""Check a literate package and publish an approved GitHub release."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlencode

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


def github_api(path: str) -> dict:
    """Read Actions metadata with the job's read-only token."""
    return json.loads(subprocess.check_output(["gh", "api", path], text=True))


def require_main_ci(cfg: dict, sha: str) -> None:
    """Require both source checks from this workflow's push run for the commit."""
    repo = cfg["repository"]
    query = urlencode(
        {"head_sha": sha, "branch": cfg["branch"], "event": "push", "status": "success"}
    )
    actions = f"repos/{repo}/actions"
    runs = github_api(f"{actions}/workflows/check.yml/runs?{query}")["workflow_runs"]
    required = {
        "Check literate sources (ubuntu-latest)",
        "Check literate sources (macos-15)",
    }
    for run in runs:
        if (
            run["head_sha"] != sha
            or run["head_branch"] != cfg["branch"]
            or run["event"] != "push"
            or run["status"] != "completed"
            or run["conclusion"] != "success"
        ):
            continue
        jobs = github_api(f"{actions}/runs/{run['id']}/jobs")["jobs"]
        checked = {
            job["name"]
            for job in jobs
            if job["head_sha"] == sha
            and job["status"] == "completed"
            and job["conclusion"] == "success"
            and any(
                step["name"] == "Run python .github/qvr-ci.py source"
                and step["conclusion"] == "success"
                for step in job["steps"]
            )
        }
        if required <= checked:
            print(f"Source checks passed for {sha} at {run['html_url']}.")
            return
    raise ValueError(f"Wait for both source checks on {cfg['branch']} at {sha}.")


def current_version(publisher, name: str, version, origin: str, sha: str):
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


def earlier_records(publisher, name: str, version) -> dict[str, str]:
    """The record identities considered when checking a version bump."""
    return {
        earlier.render(): publisher.version(name, earlier).cid
        for earlier in publisher.versions(name)
        if earlier != version
    }


def write_plan(path: Path, identity: dict, versions: dict, record: dict) -> None:
    plan = json.dumps(
        {"identity": identity, "versions": versions, "record": record}, sort_keys=True
    ).encode("utf-8")
    path.write_bytes(plan)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(f"sha256={sha256(plan).hexdigest()}\n")


def read_plan(path: Path, identity: dict, versions: dict, digest: str) -> dict:
    plan = path.read_bytes()
    if sha256(plan).hexdigest() != digest:
        raise ValueError("The publication plan must match the registry job's digest.")
    data = json.loads(plan)
    if data["identity"] != identity:
        raise ValueError("The publication plan belongs to another release.")
    if data["versions"] != versions:
        raise ValueError("The package's published versions changed since planning.")
    return data["record"]


def record_release(mode: str, manifest: dict, cfg: dict, plan_path: Path) -> None:
    """Plan, publish once, or replay the registry record in a fresh consumer."""
    from quivers.packages import atindex
    from quivers.packages.atnames import ENTRY_COLLECTION, package_uri
    from quivers.packages.git import GitCache
    from quivers.packages.release import publish_record
    from quivers.packages.versions import Version

    tag, origin, sha = release_sha(manifest, cfg, os.environ)
    name = manifest["package"]["name"]
    version = Version.parse(manifest["package"]["version"])
    did, index = cfg["publisher"], "at://" + cfg["index"]
    if not DID.fullmatch(did) or not DID.fullmatch(cfg["index"]):
        raise ValueError(
            "Declare the publisher and index by public DID in qvr-ci.toml."
        )
    publisher_url = "at://" + did
    repository = atindex.connect_repository(publisher_url)
    publisher = atindex.Publisher(repository)
    expected = package_uri(did, name)
    identity = {"tag": tag, "origin": origin, "commit": sha, "package": expected}

    def granted() -> bool:
        directory = (
            repository if index == publisher_url else atindex.connect_repository(index)
        )
        grant = directory.get_record(ENTRY_COLLECTION, name)
        if grant is None:
            return False
        if atindex.parse_grant(grant.value, where=index).package != expected:
            raise ValueError("The index already grants this name to another publisher.")
        return True

    exists = current_version(publisher, name, version, origin, sha)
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
    versions = earlier_records(publisher, name, version)
    if mode == "plan":
        if exists is None:
            entry, uri = publish_record(
                publisher_url,
                origin,
                sha,
                GitCache(ROOT / ".qvr" / "publish"),
                dry_run=True,
                repository=repository,
            )
            if (
                earlier_records(atindex.Publisher(repository), name, version)
                != versions
            ):
                raise ValueError(
                    "The package's published versions changed during planning."
                )
        else:
            entry, uri = exists.entry, exists.uri
        # The authenticated publisher fills in the package CID when writing.
        package = atindex.PublishedPackage(
            name=name, uri=expected, cid="", source=origin
        )
        write_plan(
            plan_path, identity, versions, atindex.entry_record(entry, package=package)
        )
        print(
            f"Plan {uri} at {entry.commit}, with documentation {entry.documentation}."
        )
        return

    if not all(
        os.environ.get(key)
        for key in ("QVR_ATPROTO_IDENTIFIER", "QVR_ATPROTO_APP_PASSWORD")
    ):
        raise ValueError(
            "Configure the package-index environment's release credential."
        )
    plan = read_plan(
        plan_path, identity, versions, os.environ["QVR_PUBLICATION_PLAN_SHA256"]
    )
    entry = atindex.parse_record(plan, where=str(plan_path), package=expected)
    if (
        entry.name != name
        or entry.version != version
        or entry.url != origin
        or entry.commit != sha
        or entry.subdir
        or {module.path for module in entry.modules}
        != set(manifest["package"]["modules"])
    ):
        raise ValueError("The publication plan disagrees with the checked-out package.")
    if exists is None:
        owned = atindex.connect_owned_repository(publisher_url)
        result = atindex.Publisher(owned).publish(entry)
        print(f"Published {result.uri}.")
    elif exists.entry != entry:
        raise ValueError("The published version disagrees with the approved pins.")
    else:
        print(f"{exists.uri} already exists at the expected commit.")
    if not already_granted:
        call("qvr", "request-grant", "--index", index, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("source", "require-main-ci", "registry", "plan", "publish", "verify"),
    )
    parser.add_argument("--plan", type=Path, default=ROOT / "qvr-publication-plan.json")
    args = parser.parse_args()
    mode = args.mode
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
    elif mode == "require-main-ci":
        _, _, sha = release_sha(manifest, config["release"], os.environ)
        require_main_ci(config["release"], sha)
    elif mode == "registry":
        test_package(ROOT)
    else:
        record_release(mode, manifest, config["release"], args.plan)


if __name__ == "__main__":
    main()
