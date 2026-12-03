# Developer Handoff — `@cey`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@cey` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@cey`
- **Date:** 2026-12-03
- **Active Branch:** `feat/cey/from-2c-on`
- **Active Milestone:** Phase 3 Completed → Ready for Phase 4 (`src/roi.py`)
- **Last Completed:**
  - `2B.1` skipped per team decision (default `bytetrack.yaml`); `2C.1` completed (`configs/default.yaml` locked + `src/detect_track.py`).
  - `3.1`: Added `kinematics:` block to `configs/default.yaml` (neutral `1.0` `class_scale_factors`) and implemented production `src/kinematics.py` (ground-contact proxy, `<=6` clean-frame gap interpolation, 5-frame median + Savitzky-Golay smoothing, real-`timestamp_sec` velocity/heading/longitudinal accel, `sqrt(w*h)` scale normalization, 31-column CSV + CLI).
  - Updated `docs/agent/04_TASK_BOARD.md` and `docs/agent/01_ARCHITECTURE.md`.
- **Last Verification (DoD):**
  - `python smoke_test.py --device cpu` → `FAZ 0 SMOKE TEST BASARILI`.
  - `src/detect_track.py` verified on `data/dev/dev_02_collision.mp4` (`yolo26s@640` 30f & `yolo26m@960` 15f) and full `data/dev/dev_05_decel.mp4` (`yolo26s@640`).
  - `src/kinematics.py` verified on `outputs/dev02_yolo26m_tracks.csv` and full `outputs/dev05_decel_tracks.csv` → 3,694 rows, 23 tracks, 32 interpolated frames, 31 columns, `max_speed_norm=5.27 bl/s`, `min_accel_long_norm=-31.354 bl/s^2`, 0 `inf`; 0 leakage into `data/test_25/`.

## Open Blockers / Coordination Needed
- None. Changes are currently local on `feat/cey/from-2c-on` (PR to `main` deferred by `@cey` until further phases are ready).

## Immediate Next Step
- **Task ID:** `4.1` — Phase 4 hybrid JSON polygon ROI & `G x G` spatial flow direction grid + parked-vehicle filter (`src/roi.py`).
- **Target Scope:** `src/roi.py`, `configs/roi/`, `configs/default.yaml`
- **DoD:** ROI membership, parked-vehicle flag, and expected flow angle diff verified on `data/dev/` with 0 leakage into `data/test_25/`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_cey.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@cey`. Phase 2C (`src/detect_track.py`) and Phase 3 (`src/kinematics.py`) are done on `feat/cey/from-2c-on`; guide me step-by-step through Phase 4 (`4.1` — `src/roi.py`) while keeping me in control of each step."*
