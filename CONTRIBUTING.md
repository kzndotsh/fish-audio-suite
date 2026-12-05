# Contributing

Thanks for helping. This is a uv workspace of three packages under `packages/`:
`kit` (shared text and error code), `proxy` (the OpenAI-compatible server) and
`voice` (the live voice client). Read the [invariants in ARCHITECTURE.md](docs/ARCHITECTURE.md#9-invariants)
first. They are the boundaries between the packages and the rules most easily broken,
each with its reason.

## Set up

```sh
uv sync --all-packages --extra cli --group dev --group test
```

Python 3.12 or newer. Use uv for everything; there is no pip or requirements file.

With Nix, `nix develop` gives a shell with Python 3.12, uv, just and the audio libraries,
and installs the git hooks the first time. Run the same `uv sync` (or `just sync`) inside it.

## Run the checks

`just check` runs every Python gate that CI runs. Without `just`, the commands are:

```sh
uv run ruff check packages .github/scripts scripts examples tests
uv run ruff format --check packages .github/scripts scripts examples tests
uv run pydoclint --config=pyproject.toml packages
uv run basedpyright
uv run python .github/scripts/verifytypes.py
uv run lint-imports --no-cache
uv run pytest
```

`verifytypes.py` scores how fully typed each package's public API is and fails
under the floors in `.github/verifytypes-floors.json` (`just types-public`).
`lint-imports` checks the import contracts in `pyproject.toml` (`just layers`): the proxy
and voice never import each other, kit imports neither, and voice modules import only
their own layer and the layers below it. Kit modules do the same under `kit-layers`. A new
module goes in the lowest layer it fits.
`pytest` also runs the `>>>` examples in kit and voice docstrings as doctests. `just check` runs
the tests through `just cov`, which adds branch coverage and the CI floors and spreads the
tests over every CPU (`-n auto`, pytest-xdist), as CI does.

`just fmt` (or `uv run ruff format packages .github/scripts scripts examples tests`) rewrites the formatting. `just hooks`
installs the git hooks in `lefthook.yml`: ruff on the staged files at each commit, the
commit message check as you write it, and `just check` before each push.

CI also checks that the wheels build, `nix flake check`, the Docker image (built with a
layer cache and scanned with Trivy), the lowest declared dependency versions, the tests on
macOS and Windows, the commit messages, and the GitHub workflows with zizmor and actionlint. A draft pull request runs no CI
until it is marked ready. On a ready pull request, the gates and the workflow lint always
run, and the slower jobs run only when it touches what they test. A push to `main` runs
everything. Branch protection needs one check, `CI ok`, which
passes when every job passed or was skipped. Run
`just workflows` and `just build` if you touch those, and `nix flake check` (or
`nix flake show` to list the outputs) if you touch `flake.nix` or `nix/`. Keep the
coverage floors in the `justfile` and `.github/actions/gates/action.yml` equal; a
test fails when they differ.

## Tests

Tests live in `packages/<member>/tests/`. The root `tests/` holds the repo-wide checks
(the settings tables, the repo rules) and the tests for `scripts/` and `examples/`. They run in random order with every
warning turned into an error and with internet sockets disabled (Unix sockets still work, for a local test server), so a test must
not depend on another test or on the real Fish API. Add a test with every
behavior change, and put a regression test beside every bug fix. Do not call the
live Fish API from a test.

## Environment variable names

A new setting takes its prefix from what it controls:

| Prefix | Means | Examples |
| --- | --- | --- |
| `FISH_*` | A Fish request default: `FISH_` plus the uppercased Fish wire field | `FISH_LATENCY`, `FISH_CHUNK_LENGTH`, `FISH_SPEED` (`prosody.speed`) |
| `FISH_TTS_*`, `FISH_ASR_*` | An endpoint default where the bare wire name (`model`, `format`) would be ambiguous, and text shaping before TTS | `FISH_TTS_MODEL`, `FISH_ASR_MODEL`, `FISH_TTS_MOOD_LEAD` |
| `FISH_PROXY_*` | Proxy server behavior | `FISH_PROXY_PORT`, `FISH_PROXY_TTS_ALIASES` |
| `FISH_VOICE_*` | Voice app behavior | `FISH_VOICE_PLAYBACK`, `FISH_VOICE_BARGE_FRAMES` |
| `FISH_LLM_*` | The voice app's chat model | `FISH_LLM_API_KEY`, `FISH_LLM_MODEL` |

`FISH_VOICE_ID` is the one exception: it is the Fish voice and maps to the wire field
`reference_id`. Seconds are implied in env names (`FISH_VOICE_COOLDOWN`,
`FISH_PROXY_READ_TIMEOUT`); other units are suffixed (`_FRAMES`, `_BYTES`, `_CHARS`).
Python fields always carry the unit (`cooldown_s`). `FISH_SPEED` is the default speed,
and the proxy multiplies a client-sent `speed` by it.

### Adding a voice setting

A voice setting belongs to the frozen `*Tune` dataclass of the library class that uses it
(`ListenTune`, `BargeTune`, `TtsTune`, `LlmTune` and so on), or to `VoiceCliConfig` in
`config/settings.py` when only the CLI uses it. It is read once, through `config.env`, which warns
about a bad value and uses the default. Three places change:

1. **The tune's module.** Add a `DEFAULT_*` constant, the field with its docstring entry, and
   the read in `from_env()`. A setting with a range or a list of words is declared once, as
   `_X = IntSetting("FISH_VOICE_X", DEFAULT_X, lo=..., hi=...)` (or `FloatSetting`, or
   `ChoiceSetting` with a tuple of the words and a `Literal` for the field): `from_env()` reads
   it with `_X.read()` and `__post_init__` holds a tune built in code to the same bounds with
   `_X.check("Tune.x", self.x)`. A setting with no bound is read with `read_flag`, `read_word`
   or `read_text`.
2. **The package README's settings table.** One row: the default, backticked (or `on` /
   `off`), and a two-sided range as `lo to hi`.
3. **`.env.example`.** One commented line with the default, and the range in the comment
   if you give one.

`tests/test_docs_env.py` needs no change. It loads every setting while it records each
reader call, and fails, naming the variable, the file and both values, when:

- a variable the code reads is missing from its package README or `.env.example`, or a
  documented variable is read by nothing;
- something reads `os.environ` without a reader, so its default is not declared;
- the README row or `.env.example` does not show the default the reader call declares;
- a range the README or `.env.example` states (`lo to hi`, `0-3`, `at least`, `above`)
  is not the one the reader call declares, or the README leaves out a two-sided range.

A setting read only when another one is set needs that environment added to
`ENVIRONMENTS` in the test; a default or range the docs can only put in words goes in
`DEFAULT_IN_WORDS` or `RANGE_IN_WORDS` there, with the reason. A rename changes the code,
`.env.example` and the README together, and the test fails until all three agree.

## Adding an LLM provider

Providers live in one table, `LLM_PROVIDERS` in `packages/voice/src/fish_audio_suite_voice/llm/tune.py`:
a name, a default base, a host, a key variable and a model variable. To add one:

1. Add a row to the table.
2. Add a test in `packages/voice/tests/test_llm_providers.py`.
3. Add its row to the provider table in the voice README.

A provider that speaks the OpenAI chat-completions API needs no new backend. The
provider is always read from the host of the final base URL, never from
`FISH_LLM_PROVIDER` alone, and each provider reads only its own key variable, so a
key cannot go to another host.

## Docstrings

Public modules, classes and functions get NumPy-style docstrings, written in the
same change as the signature. The first line is imperative. `Parameters`,
`Returns`, `Yields` and `Raises` must match the signature, and pydoclint fails
the build when they do not. Tests do not need docstrings.

Kit and voice docstrings may carry an `Examples` section. It runs as a doctest on every
`pytest` run, so a stale example fails the build. Keep the output exact. Proxy
docstrings are not collected as doctests, so an example there would not run.

## The public API

The public API of a package is the set of names in its root `__all__`
(`fish_audio_suite_kit`, `fish_audio_suite_proxy`, `fish_audio_suite_voice`) and
the behavior their docstrings state. The proxy's surface is also its HTTP API and
its documented `FISH_*` settings. Everything else is internal and can change in
any release: modules and names that start with an underscore, and anything not
exported from the package root. Proxy and voice import kit only through its root.

Changing a public name, signature, return type or documented behavior is an API
change. Kit has a contract test that records its root exports and the signatures
proxy and voice call. When it fails and the change is intended, regenerate and review the file:

```sh
UPDATE_GOLDEN=1 uv run pytest packages/kit/tests/test_api_contract.py
git diff packages/kit/tests/golden/kit_api.json
```

### Naming

- Prefer the industry term: `asr`, `tts`, `vad`, `aec`, `barge_in`, `transcript`, `session`.
- Prefer American spelling or the acronym. Do not use `recognise*` in a new module name.
- Name a module for the component it holds, as a noun (`scoring`, `played_text`), not a
  narrative verb (`hearing`, `heard`). A standard verb such as `transcribe` is fine.
- If a name needs the architecture doc to decode, rename it.
- A new voice module goes in the subpackage for its domain (`tts`, `asr`, `capture`,
  `session`, `llm`, `config`, `logutil`, `cli`), and in the lowest row of the
  `voice-direction` contract in `pyproject.toml` that it fits.
- A new kit module goes in the subpackage for its domain (`tts`, `asr`, `types`, `http`,
  `config`, `text`), and in the lowest row of `kit-layers` that it fits. Kit keeps its
  module names when they move: group, do not rename.
- Public names are only those in the package root's `__all__`. A new module is internal
  unless its names are exported from the root.

## Versioning and deprecation

Releases before 1.0.0 (0.x) are pre-releases, much like release candidates: each is
tagged and gets a GitHub release marked pre-release, and any 0.x release may break the
one before it. The first stable release is 1.0.0. Until then, rename and remove public
names freely.
Do NOT add deprecation shims, aliases, `DeprecationWarning`s, or renamed
environment-variable fallbacks. A rename changes the code, `.env.example`, the
READMEs and the docs-env test together, and keeps no old name.

From 1.0.0 the versions follow SemVer. A patch release never breaks the public
API, a minor release adds to it, and a breaking change needs a major release.
Remove a public name only after it has been deprecated for at least one minor
release. A deprecated name keeps working and emits `DeprecationWarning`, with
`stacklevel=2` so the warning points at the caller, and the message names the
replacement and the version that deprecated it. A renamed environment variable
keeps its old name the same way and logs a warning that names the new one.
Proxy and voice pin the kit releases that cannot break them: one minor before 1.0.0
(`>=0.1,<0.2` for 0.1.x), and one major from 1.0.0 (`>=1.2,<2` for 1.2.x).
`just release-prep` moves the range with the version. When
a kit change breaks proxy or voice, bump that range in the same change, and release
the three packages together.

## Releases and release notes

These steps apply to every release, 0.x pre-releases included. `CHANGELOG.md` says what
changed for users, and the `.deb` installer ships a copy. The GitHub release opens with
the version's changelog section, then lists the merged pull requests. Every commit follows
Conventional Commits, which CI checks on each pull request (`scripts/check_commits.py`),
so mark a breaking change with `!` (`feat(kit)!: ...`): `just release-prep` lists it
under Breaking changes.

1. Run `just release-prep 0.2.0`, with the new version. It sets the version in the three
   packages and the installer, moves the kit range, relocks, and drafts the
   `CHANGELOG.md` section from the commits since the last tag. Edit the section, commit
   it on a branch and merge it through a pull request.
2. Tag the merge commit and push the tag: `git tag v0.2.0 && git push origin v0.2.0`.
   Both release workflows check the tag against every version and the changelog, and
   stop if they differ, and the release waits for `CI ok` to pass on the tagged commit.
   Tags matching `v*` cannot be moved or deleted afterwards.
   - `release.yml` tests, builds and publishes the wheels to PyPI when the repo variable
     `PYPI_PUBLISH` is `true`. It never holds a token that can write to the repository.
   - `package.yml` builds, tests and attests the binaries and installers, then publishes
     the GitHub release with them and `SHA256SUMS`, marked pre-release for a 0.x tag. A
     published release is immutable, so a mistake ships as a new version. Its last job
     alone can write to the repository, and only on a tag.

## Commits and pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): subject`. The type is one of `feat`, `fix`, `perf`, `docs`, `refactor`,
`test`, `style`, `build`, `ci`, `chore` or `revert`. The scope names the part of the
repository the commit changes, and the changelog prints it before the subject:

| Scope | Covers |
|---|---|
| `kit` | `packages/kit` |
| `proxy` | `packages/proxy` |
| `voice` | `packages/voice`; add a sub-scope when it helps, such as `voice/tts` |
| `examples` | `examples/` |
| `scripts` | `scripts/` and the `justfile` recipes that run them |
| `packaging` | Binaries, installers and license notices under `packaging/` |
| `release` | The release workflow and `just release-prep` |
| `docker` | The `Dockerfile` and the image |
| `nix` | `flake.nix` and `nix/` |
| `deps` | Dependency updates, as Dependabot titles them |

Leave the scope off for work across several of these. CI rejects any other scope, so a
typo never reaches the release notes. CI checks the pull request title the same way,
since the release notes list it; after renaming one, push to check it again. Keep the subject imperative and
under about 72 characters, and explain why in the body, not which files changed.
Title the pull request the same way. One reviewable concern per commit.

Keep a pull request to one purpose. Do not mix a refactor with a behavior change.
Never commit a key, a voice id or an `.env` file.

## Security

Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).
