# Developer Handoff — `@mur`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@mur` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@mur`
- **Date:** 2026-12-03
- **Active Branch:** `feat/mur/phase2b-tracker-benchmark` *(branched from `main` `fed3eab`)*
- **Active Milestone:** Phase 3 — Trajectory Smoothing & Scale-Normalized Kinematics (`src/kinematics.py`)
- **Last Completed:**
  - Completed Phase 2B (`experiments/phase2b_tracker_benchmark.py`, 6 Ultralytics trackers + `agnostic_nms` / `gmc=none` / `--fair-finalists`, reported in `docs/phases/phase2-detect-track/benchmark-report.md` Sections 5–8, interactive `colab-notebooks/03_phase2b_tracker_finalists_demo.ipynb`).
  - Completed Phase 2C: locked `configs/default.yaml` (`yolo26m.pt @ 960`, `agnostic_nms: true`, `bytetrack.yaml`) and implemented lean `src/detect_track.py` (12-col Layer 1–2 stream).
- **Last Verification (DoD):** `python -m src.detect_track --video data/dev/dev_04_wrongway.mp4` (`16,731` rows, `95` IDs, bit-for-bit match with 2B), `python smoke_test.py` (`FAZ 0 SMOKE TEST BASARILI`), `0` notebook outputs, `0` hardcoded paths, `0` `test_25` access.

## Open Blockers / Coordination Needed
- Commit & PR `feat/mur/phase2b-tracker-benchmark` into `main` so `@cey` and `@sud` get locked `configs/default.yaml` and `src/detect_track.py`.

## Immediate Next Step
- **Task ID:** `3.1` — Implement Layer 3 (`src/kinematics.py`): ground-contact proxy `(x_c, y_bottom - 0.1*h)`, `<= 8`-frame gap interpolation, 5-frame median + Savitzky-Golay (`deriv=0/1/2`), and `sqrt(w*h)` scale normalization.
- **Target Scope:** `src/kinematics.py`, `docs/phases/phase3-kinematics/`
- **DoD:** Verified noise-free velocity & longitudinal acceleration plots on `data/dev/` + `python smoke_test.py`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_mur.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@mur`. Start Task `3.1` (`src/kinematics.py`) strictly within its Scope and Red Lines (data/dev/ only, device=auto, lean readable code), and let me run verification commands manually."*
