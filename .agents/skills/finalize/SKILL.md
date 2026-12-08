---
name: finalize
description: >-
  Use when finishing a chunk of work, before considering a task done, or
  when the user types /finalize, "wrap this up", "close the loop", or
  "run the post-change checks". Gates, test gaps, stale docs, then a
  conventional commit plan for approval. Do NOT trigger mid-implementation
  or when the user names one specific command (e.g. "run pytest").
---

# Finalize

Closes a work chunk so CI will not surprise, then drafts grouped commits and **stops for approval**.
Everything a check can catch is in `just check`; this skill is the part no check catches.

1. List the dirty paths (`git status --porcelain`, untracked included). Stay on that set.
2. Run `just check`. Also `just workflows`, `just build`, `nix flake check` or `docker build .`
   when `.github/`, packaging, `flake.nix`/`nix/` or the `Dockerfile` changed. On a failure, read
   it, fix, rerun that gate; still failing after one fix → stop and report it verbatim.
3. Test gaps: a behavior change with no test gets one (a bug fix gets a regression test), one
   behavior per test, asserting the contract rather than call order. If you cannot, stop and say so.
4. Docs: if a user-visible claim, command or log line changed, update the README or doc that
   states it (`docs/TROUBLESHOOTING.md` quotes log lines). Settings and links are checked by tests.
   No new doc files unless asked.
5. Hygiene the linters miss: no drive-by refactors, no new `cast` or ignore you could avoid.
6. Commit plan: read all uncommitted work and `git log -15 --format=%s`. One reviewable concern
   per commit, whole files only; a behavior travels with its tests and the docs it changed; split
   kit from its proxy/voice consumer, `fix` from `feat`, docs-only from product. Order kit →
   proxy/voice → docs. Messages: `type(scope): subject` (types and scopes are enforced by
   `scripts/check_commits.py`); the body says why. Never include `.env*` or keys.
7. Post the plan as a numbered list and **stop**. Commit only on an explicit yes in a later turn,
   re-reading `git status` first. Never `--no-verify`, never push.

Do not run `fish-voice --smoke` or call live Fish or LLM APIs unless the user asked.
