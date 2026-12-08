# AGENTS.md — fish-audio-suite

Unofficial Fish Audio toolkit, not affiliated with Fish Audio. uv workspace: `packages/kit`
(shared text, cue, error and caption logic, no dependencies), `proxy` (OpenAI-compatible
server), `voice` (live voice library and `fish-voice`).

- Setup `just sync`. `just check` runs every gate CI runs; one package: `uv run pytest packages/<name>`.
  Most repo rules are tests whose failure message names the rule and the file to fix.
- Do not call the live Fish or LLM APIs, or run `fish-voice --smoke`, unless the user asks.
- Logic both apps need is written once, in kit, and exported from its root.
- Before 1.0.0, rename or remove outright: no shims, aliases or old env-var fallbacks.
- When a user-visible behavior, default or log line changes, update the README or doc that states it.
- Before changing how voice listens, speaks, cancels or draws, read
  [ARCHITECTURE §9](docs/ARCHITECTURE.md#9-invariants): many of those rules have no test.
  Workflow and release rules: [CONTRIBUTING.md](CONTRIBUTING.md).
- When a chunk of work is done, load the finalize skill by name (`/finalize`).
