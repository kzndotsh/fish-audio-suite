# The gates CI runs, under the same names, so a local run matches CI.
# `just` lists the recipes. `just check` runs every Python gate.

set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Install every workspace member with the dev and test groups.
sync:
    uv sync --all-packages --extra cli --extra mcp --group dev --group test

# Install the git hooks in lefthook.yml: lint on commit, the message check, the gate on push.
hooks:
    uv run lefthook install

# Ruff check and the format check, as CI runs them.
lint:
    uv run ruff check packages .github/scripts plugins scripts examples tests
    uv run ruff format --check packages .github/scripts plugins scripts examples tests

# Rewrite the code in the project's format.
fmt:
    uv run ruff format packages .github/scripts plugins scripts examples tests

# Docstrings that match their signatures. Ruff's D rules already run in `lint`.
docstrings:
    uv run pydoclint --config=pyproject.toml packages plugins

# Strict type check.
types:
    uv run basedpyright

# How fully typed each package's public API is, against the floors in .github/verifytypes-floors.json.
types-public:
    uv run python .github/scripts/verifytypes.py

# Tests without coverage, plus the kit doctests. Extra arguments go to pytest, e.g. `just test -k barge`.
test *args:
    uv run pytest {{ args }}

# Tests and kit doctests with branch coverage and the CI floors. Keep the numbers in step with .github/actions/gates.
cov:
    uv run pytest -n auto --cov --cov-report=term-missing --cov-fail-under=89
    uv run coverage report --include="packages/kit/*" --fail-under=94 --skip-covered
    uv run coverage report --include="packages/proxy/*" --fail-under=94 --skip-covered
    uv run coverage report --include="packages/voice/*" --fail-under=85 --skip-covered
    uv run coverage report --include="packages/daemon/*" --fail-under=95 --skip-covered
    uv run coverage report --include="plugins/*" --fail-under=95 --skip-covered

# The import contracts in pyproject.toml: which package and voice module may import which.
layers:
    uv run lint-imports --no-cache

# Every Python gate CI runs, in CI's order (the steps of .github/actions/gates).
check: lint docstrings types types-public layers cov

# Lint the GitHub workflows with zizmor and actionlint (in Docker). Set GH_TOKEN to include zizmor's online checks.
workflows:
    uvx zizmor==1.33.1 --no-progress .github
    docker run --rm -v "$PWD:/repo" -w /repo rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667 -no-color

# Check the locked dependencies for known vulnerabilities.
audit:
    uv export --frozen --all-packages --no-emit-workspace --extra cli --extra mcp --group dev --group test --output-file "${TMPDIR:-/tmp}/fish-audit-requirements.txt"
    uvx pip-audit==2.10.1 --requirement "${TMPDIR:-/tmp}/fish-audit-requirements.txt" --disable-pip --progress-spinner off

# The hands-free mod: the claude CLI validates the marketplace and the plugin and runs the mod's tests (no session, no network).
mod:
    claude plugin validate .
    claude plugin validate plugins/fish-voice
    cd plugins/fish-voice && claude plugin test

# Build the four wheels and check their metadata and the data files they ship.
build:
    uv build --all --clear --out-dir dist
    uvx twine check --strict dist/*
    python3 scripts/check_wheels.py dist

# Set a new version everywhere and draft its CHANGELOG.md section, e.g. `just release-prep 0.2.0`.
release-prep version:
    uv run python scripts/release_prep.py {{ version }}
