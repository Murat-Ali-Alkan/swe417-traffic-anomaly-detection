# Developer Handoff — `@sud`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@sud` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@sud`
- **Date:** 2026-12-03
- **Active Branch:** `main` *(create `feat/sud/<slug>` before starting a task)*
- **Active Milestone:** Phase 2B–2C (Tracker Benchmark & `src/detect_track.py`)
- **Last Completed:**
  - Handoff slot initialized during team docs setup.
- **Last Verification (DoD):** Not run yet on this machine — run `python smoke_test.py` after environment setup.

## Open Blockers / Coordination Needed
- One-time local setup: create a 1-line gitignored `.agent-me` file in `Proje/Codes/` containing `sud`, run `python smoke_test.py`, and run `python download_dev_videos.py`.
- Check `docs/agent/04_TASK_BOARD.md` with `@mur` and `@cey` before claiming a task to avoid overlapping `Scope` locks.

## Immediate Next Step
- **Task ID:** `TBD` — Claim an unassigned task from `docs/agent/04_TASK_BOARD.md` (e.g., `2B.1`, `3.1`, or `4.1` after team sync).
- **Target Scope:** `TBD`
- **DoD:** `python smoke_test.py` passes + target task DoD passes on `data/dev/` with 0 leakage into `data/test_25/`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_sud.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@sud`. Summarize available tasks and active team Scope locks, then help me claim and execute my next task strictly within its Scope and Red Lines."*
