# Documentation index

Every doc in this repository, what is in it, and who it is for. Start with the row that matches what you are trying to do.

## I want to...

| Goal | Go to |
| --- | --- |
| Install it, or run the proxy as a service | [INSTALL.md](INSTALL.md) |
| Connect it to Open WebUI, SillyTavern, RisuAI, AIRI, an OpenAI SDK, or my own Python code | [INTEGRATIONS.md](INTEGRATIONS.md) |
| Make replies come sooner, or pick a faster model | [PERFORMANCE.md](PERFORMANCE.md) |
| Fix something that is not working | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| Understand how the packages fit together, or change the code | [ARCHITECTURE.md](ARCHITECTURE.md), then [CONTRIBUTING.md](../CONTRIBUTING.md) |
| Look up a term such as barge-in, cue or flush | [GLOSSARY.md](GLOSSARY.md) |

## The docs

| Doc | Audience | What it covers |
| --- | --- | --- |
| [INSTALL.md](INSTALL.md) | Users and operators | What you need, then installing `fish-voice`, the proxy and the libraries from a clone, with `uv tool`, Docker, Compose or NixOS. Reverse proxies, self-hosted Fish, updating and uninstalling |
| [INTEGRATIONS.md](INTEGRATIONS.md) | Users and developers | Per-app setup for Open WebUI, SillyTavern, RisuAI and AIRI, with a table of which need CORS headers. The OpenAI SDKs and curl. The `FishSpeaker` library and the kit text helpers. Running `fish-voice` with any LLM. A CORS helper for browser apps |
| [PERFORMANCE.md](PERFORMANCE.md) | Users and developers | Where a turn's time goes, the recommended low-latency settings and what each one trades away, what the code already does, how to choose an LLM, running Ollama, how to read the debug log, and the known limits |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Users | Symptoms grouped by area (audio, Fish, listening, barge-in, playback, the LLM, the proxy), each with the log line to look for and the fix |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Developers and agents | The project layout, system and per-turn diagrams, each package's components, data stores, deployment, security, testing, and the **invariants**: the rules most easily broken, each with its reason |
| [GLOSSARY.md](GLOSSARY.md) | Everyone | Definitions of the project's terms, in one alphabetical table |

## Elsewhere in the repository

| File | What it covers |
| --- | --- |
| [README.md](../README.md) | What the project is, the four packages, and a quick start |
| [packages/kit/README.md](../packages/kit/README.md) | The text helpers: every function group and its settings |
| [packages/proxy/README.md](../packages/proxy/README.md) | The OpenAI-compatible server: the request field map, text options, retries and every setting |
| [plugins/fish-voice/README.md](../plugins/fish-voice/README.md) | The Claude Code plugin: install, settings, the hooks, the pinned release and developing it |
| [packages/daemon/README.md](../packages/daemon/README.md) | The voice daemon: the state file and auth, every route and event, the listen modes, the config and the `fish-voice-daemon` command |
| [packages/voice/README.md](../packages/voice/README.md) | The library and `fish-voice`: LLM providers, characters, streaming, echo and barge-in, the full-screen app, Fish realtime, the extras, the voice detectors, and every setting |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Setup, the checks, env-var names, the public API, versioning, releases and commits |
| [SECURITY.md](../SECURITY.md) | Supported versions and how to report a vulnerability privately |
| [AGENTS.md](../AGENTS.md) | The short list of rules for coding agents, mostly ones no check enforces |
| [examples/README.md](../examples/README.md) | Short runnable scripts: cleaning LLM text, captions, Fish errors, speaking to a file or a custom sink, streaming a reply, and the OpenAI SDK against the proxy |
| [scripts/README.md](../scripts/README.md) | The developer tools in `scripts/`: comparing chat models and Fish voices, measuring a mic, and comparing voice detectors on a recording |
| [.env.example](../.env.example) | Every setting, with its default |

## Keeping the docs true

The settings tables and their quoted defaults, the repo rules and the import boundaries are checked by `tests/test_docs_env.py`, `tests/test_repo_rules.py` and `just layers`; links, repo paths and module names by `tests/test_doc_links.py`; quoted log lines by `tests/test_doc_quotes.py`. The rest is reviewed by hand: when a module moves or an invariant changes, update [ARCHITECTURE.md](ARCHITECTURE.md); when a log line's wording or an error message changes, update the doc that quotes it.
