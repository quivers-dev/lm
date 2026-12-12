# Releasing lm

The [workflow](.github/workflows/check.yml) checks the literate sources
on Linux and macOS with Python 3.14 and Quivers 0.88.0. It compares the
manifest with the public module inventory, checks the local documentation
links, generates a package lock, fetches the dependencies, builds offline,
and runs the QVR examples and Python comparisons. The checkpoint tests
use local models. The [setup action](.github/actions/setup-qvr/action.yml)
installs the Python provider and adapter extra in the same environment as QVR.

The workflow's **Check the manifest against released dependencies** option
rehearses the registry build. The [release configuration](.github/qvr-ci.toml)
names the intended repository and the Quivers publishing account.
The package currently depends only on the bundled standard library.

## Configure the repository

In `quivers-dev/lm`, create a GitHub Actions environment named
`package-index`. Require review by a maintainer. Under deployment branches
and tags, choose **Selected branches and tags** and add a single tag rule,
`v*`. Store a dedicated app password for the `quivers.dev` account in
the environment secret `QVR_ATPROTO_APP_PASSWORD`. Only the publish
step receives this credential.

## Publish a version

1. Set the version in `qvr.toml` and `pyproject.toml` and merge to `main`.
   Wait for the Linux and macOS checks on that commit to pass, then tag
   it `vMAJOR.MINOR.PATCH` and publish the stable GitHub release.
2. The registry job verifies the tag and both checks on its commit,
   builds and tests against the public index, and saves the proposed
   version record. Review the source commit, version, and documentation
   link in the plan before approving the `package-index` deployment.
3. On approval the publish job checks the saved plan's SHA-256 digest,
   confirms that it matches the tagged package, and checks whether the
   package's version history has changed since planning. It writes the
   approved version record and requests the `lm` short name if needed.
   The verify job installs the publisher-qualified
   release in a fresh consumer, compares the locked version, commit, and
   record with the published entry, then fetches and builds offline.
4. For the first release, the index maintainer inspects
   `qvr info @quivers.dev/lm` and grants the name with
   `qvr grant @quivers.dev/lm`. Check `qvr info lm` for the publisher and
   released version. A consumer can then install the package with `qvr add lm`.

A rerun checks for an existing release of the same source commit before
requesting the grant. The registry release distributes the QVR modules.
For checkpoint operations, install the Python provider from the same
checkout as described in the [README](README.md).
