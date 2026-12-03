# Agent Entrypoint — SWE 417 Project-9 (Traffic Anomaly Detection)

Every AI agent assisting any developer in this repository MUST load context from **`docs/agent/00_START_HERE.md`** before making changes.

## Boot Read Order
1. `.agent-me` *(local gitignored file)* — Identify the active developer `<handle>` (`mur`, `cey`, `sud`; if missing, **ask before editing**)
2. `docs/agent/00_START_HERE.md` — Project router, developer roster, and team coordination protocol
3. `docs/agent/handoffs/HANDOFF_<handle>.md` — Active developer's latest session state and next step
4. `docs/agent/04_TASK_BOARD.md` — Shared roadmap, active tasks, `Owner` / `Branch` / `Scope` locks, and gates
5. `docs/agent/02_STANDARDS_AND_INVARIANTS.md` — Shared standards, **Red Lines** (incl. Data Leakage), Git rules, and DoD

## Working Rules
- **Respect locks & warn on shared files:** Never edit files locked in another developer's `Scope` silently. For shared files (`src/`, `configs/`, `docs/`), **warn the user on overlap** and use a feature branch (`feat/<handle>/<slug>`).
- **Zero-conflict handoffs:** Write session handoffs ONLY to `docs/agent/handoffs/HANDOFF_<handle>.md`. Never edit another developer's handoff file.
- **Conflict safety:** NEVER auto-resolve a Git merge conflict without first summarizing both sides and getting explicit user approval.
- **Portable paths & rigor:** Never hardcode machine-specific absolute paths (`C:\Users\...`); never state unverified guesses as confirmed facts.
- **Manual docs commands only:** NEVER run `!teamdocs-help`, `!teamdocs-init`, `!teamdocs-sync`, `!teamdocs-handoff`, `!teamdocs-dispatch`, or `!teamdocs-audit` automatically.
- **Human docs boundary:** Do NOT auto-read `docs/human/` at session start; update only when wrapping up, logging a major decision, or explicitly asked.
- **Verification:** Never mark a task `DONE` without running the DoD check in `02_STANDARDS_AND_INVARIANTS.md`.
