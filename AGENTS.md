# AGENTS.md — fish-audio-suite

Unofficial Fish Audio toolkit, not affiliated with Fish Audio. uv workspace: `packages/kit`
(shared text, cue, error and caption logic, no dependencies), `proxy` (OpenAI-compatible
server), `voice` (live voice library and `fish-voice`), `daemon` (per-user voice daemon and
`fish-voice-daemon`, on voice).

- Setup `just sync`. `just check` runs CI's Python gates (`just workflows` and `just build` cover
  workflows and wheels); one package: `uv run pytest packages/<name>`.
  Most repo rules are tests whose failure message names the rule and the file to fix.
- Do not call the live Fish or LLM APIs, or run `fish-voice --smoke`, unless the user asks.
- Logic both apps need is written once, in kit, and exported from its root.
- Before 1.0.0, rename or remove outright: no shims, aliases or old env-var fallbacks.
- Do not merge `main` into a pull request branch or rebase it just to catch up: only `CI ok`
  is required, not an up-to-date branch. Update it only on a conflict (CONTRIBUTING.md).
- When a user-visible behavior, default or log line changes, update the README or doc that states it.
- When a chunk of work is done, load the finalize skill by name (`/finalize`).
