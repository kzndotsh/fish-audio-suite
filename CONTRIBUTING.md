# Contributing

Thanks for helping. This is a uv workspace of four packages under `packages/`:
`kit` (shared text and error code), `proxy` (the OpenAI-compatible server),
`voice` (the live voice client) and `daemon` (the per-user voice daemon). Read the [invariants in ARCHITECTURE.md](docs/ARCHITECTURE.md#9-invariants)
first: the rules most easily broken, each with its reason.

## Set up

```sh
uv sync --all-packages --extra cli --extra mcp --group dev --group test
```

Use uv for everything. With Nix, `nix develop` gives a shell with the toolchain and
installs the git hooks (`just hooks` does it without Nix).

## Run the checks

`just check` runs every Python gate CI runs; `just --list` shows the rest. The `justfile`
is the list of commands. CI also builds the wheels, the Docker image and the Nix flake,
and runs the tests on macOS and Windows, so run `just workflows` and `just build` if you
touch those. Branch protection needs one check, `CI ok`. A draft pull request runs no CI
until it is marked ready.

## Tests

Tests live in `packages/<member>/tests/`. The root `tests/` holds the repo-wide checks
(the settings tables, the repo rules) and the tests for `scripts/` and `examples/`. They
run in random order with the network blocked, so a test must not depend on another test
or on the real Fish API. Add a test with every behavior change, and put a regression
test beside every bug fix.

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
`reference_id`. Seconds are implied in env names (`FISH_VOICE_COOLDOWN`); other units
are suffixed (`_FRAMES`, `_BYTES`, `_CHARS`). Python fields always carry the unit
(`cooldown_s`).

### Adding a voice setting

A voice setting belongs to the frozen `*Tune` dataclass of the library class that uses it,
or to `VoiceCliConfig` in `config/settings.py` when only the CLI uses it. Copy an existing
`_X = IntSetting(...)` (or `FloatSetting`, `ChoiceSetting`) in the tune's module, then
change three places together: the tune's module (the `DEFAULT_*` constant, the field, its
`from_env()` read), the package README's settings table (the default, backticked, and a
two-sided range as `lo to hi`), and `.env.example`. `tests/test_docs_env.py` fails,
naming the variable, until all three agree; its docstrings say how to declare an
environment it cannot see (`ENVIRONMENTS`, `DEFAULT_IN_WORDS`, `RANGE_IN_WORDS`).

## Adding an LLM provider

Providers live in one table, `LLM_PROVIDERS` in `packages/voice/src/fish_audio_suite_voice/llm/tune.py`.
Add a row, a test in `packages/voice/tests/test_llm_providers.py`, and its row in the
provider table in the voice README. A provider that speaks the OpenAI chat-completions
API needs no new backend.

## Docstrings

Public modules, classes and functions get NumPy-style docstrings with an imperative first
line; ruff and pydoclint enforce the form. Kit and voice `Examples` sections run as
doctests, so keep the output exact. Proxy docstrings are not collected, so an example
there would not run.

## The public API

The public API of a package is the set of names in its root `__all__` and the behavior
their docstrings state. The proxy's surface is also its HTTP API and its documented
`FISH_*` settings. Everything else is internal and can change in any release.

Changing a public name, signature, return type or documented behavior is an API
change. When kit's contract test fails and the change is intended, regenerate and
review the file:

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
- A new module goes in the subpackage for its domain and in the lowest row of the
  `voice-direction` (voice) or `kit-layers` (kit) contract in `pyproject.toml` that it
  fits. Kit keeps its module names when they move: group, do not rename.

## Versioning and deprecation

Releases before 1.0.0 (0.x) are pre-releases, and any 0.x release may break the one
before it. The first stable release is 1.0.0. Until then, rename and remove public
names freely. Do NOT add deprecation shims, aliases, `DeprecationWarning`s, or renamed
environment-variable fallbacks. A rename changes the code, `.env.example`, the
READMEs and the docs-env test together, and keeps no old name.

From 1.0.0 the versions follow SemVer. A patch release never breaks the public
API, a minor release adds to it, and a breaking change needs a major release.
Remove a public name only after it has been deprecated for at least one minor
release. A deprecated name keeps working and emits `DeprecationWarning`, with
`stacklevel=2` so the warning points at the caller, and the message names the
replacement and the version that deprecated it. A renamed environment variable
keeps its old name the same way and logs a warning that names the new one.
Proxy, voice and the daemon pin the kit releases that cannot break them, and the daemon pins
the voice release the same way: one minor before 1.0.0 and one major from 1.0.0. When a kit
change breaks proxy, voice or the daemon, or a voice change breaks the daemon, bump that range
in the same change, and release the four packages together.

## Releases and release notes

`CHANGELOG.md` says what changed for users. Mark a breaking commit with `!`
(`feat(kit)!: ...`): `just release-prep` lists it under Breaking changes.

1. Run `just release-prep 0.2.0`, with the new version. It sets the versions, moves the
   kit range, relocks, and drafts the `CHANGELOG.md` section. Edit the section, commit
   it on a branch and merge it through a pull request.
2. Tag the merge commit and push the tag: `git tag v0.2.0 && git push origin v0.2.0`.
   `release.yml` and `package.yml` do the rest, and a published release is immutable, so
   a mistake ships as a new version.

## Commits and pull requests

Use [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): subject`.
`scripts/check_commits.py` is the list of types and scopes; CI runs it on every commit and
on the pull request title. It also refuses a subject over 100 characters, one ending in a
period, and one opening with a capitalised word (an acronym such as `README` is fine). The scope names the part of the repository the commit changes,
and the changelog prints it before the subject:

| Scope | Covers |
|---|---|
| `kit` | `packages/kit` |
| `proxy` | `packages/proxy` |
| `voice` | `packages/voice`; add a sub-scope when it helps, such as `voice/tts` |
| `daemon` | `packages/daemon` |
| `plugin` | `plugins/` and `.claude-plugin/marketplace.json` |
| `examples` | `examples/` |
| `scripts` | `scripts/` and the `justfile` recipes that run them |
| `packaging` | Binaries, installers and license notices under `packaging/` |
| `release` | The release workflow and `just release-prep` |
| `docker` | The `Dockerfile` and the image |
| `nix` | `flake.nix` and `nix/` |
| `deps` | Dependency updates, as Dependabot titles them |

Leave the scope off for work across several of these. Keep the subject imperative, and
explain why in the body, not which files changed. One reviewable concern per commit, and
one purpose per pull request: do not mix a refactor with a behavior change. Never commit
a key, a voice id or an `.env` file.

Do not merge `main` into a pull request branch, or rebase it, just to bring it up to date.
The `main` ruleset requires only `CI ok`, not an up-to-date branch, and each catch-up push
runs all of CI again. Update the branch only when GitHub reports a conflict. A push to
`main` runs every job after each merge, so a clash between two pull requests still shows
up there.

## Security

Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).
