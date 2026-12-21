# Project Agent Instructions (AGENTS.md)

Place this file at the root of your project. The harness loads it into the system prompt automatically (also falls back to `CLAUDE.md` if `AGENTS.md` is absent).

- Build / test commands: `pytest -q` (replace with your project's actual commands)
- Code style: keep edits minimal and match existing conventions.
- Safety: never commit directly to `main` or `develop`, never force-push, never print secrets/tokens/API keys.
- Verification: cite exact `path:line` or command output before claiming a task is done. Clearly label anything unverified.
