# Developer Handoff — `@mur`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@mur` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@mur`
- **Date:** 2026-12-03
- **Active Branch:** `chore/teamdocs-setup`
- **Active Milestone:** Team Docs Setup → Phase 2B–2C (Tracker Benchmark & `src/detect_track.py`)
- **Last Completed:**
  - Completed Phases 0, 1, and 2A (`src/preprocess.py`, `data/dev/` + sealed `data/test_25/`, Phase 2A detector benchmark selecting `yolo26m.pt @ imgsz=960`, midterm docs & demo notebooks).
  - Initialized multi-developer docs architecture (`AGENTS.md`, `docs/agent/`, `docs/human/`, `.agent-me`) on `chore/teamdocs-setup`.
- **Last Verification (DoD):** All line caps passed (`AGENTS.md` 19/30, `00_START_HERE.md` 44/85, `HANDOFF_*.md` 24–25/50, `00_NEREDE_KALDIK.md` 26/70), `.agent-me` gitignored, `0` hardcoded paths, `0` broken links across 28 active markdown files.

## Open Blockers / Coordination Needed
- Commit & merge `chore/teamdocs-setup` to `main`, then sync with `@cey` and `@sud` so everyone creates local `.agent-me` (`cey` / `sud`) and claims Phase 2B–3 tasks in `docs/agent/04_TASK_BOARD.md`.

## Immediate Next Step
- **Task ID:** `2B.1` — Benchmark `ByteTrack` vs `TrackTrack` vs `BoT-SORT` (+ `agnostic_nms=True` check) with `yolo26m.pt @ imgsz=960` on `data/dev/`.
- **Target Scope:** `experiments/phase2b_tracker_benchmark.py`, `docs/phases/phase2-detect-track/`
- **DoD:** Measure ID switches, overlap ID retention, fragmentation, and FPS on `data/dev/`; document winner for team approval before Task `2C.1`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_mur.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@mur`. Continue Task `2B.1` strictly within its Scope and Red Lines (data/dev/ only, device=auto), run the DoD check, and stop on any shared-file conflict or approval gate."*
