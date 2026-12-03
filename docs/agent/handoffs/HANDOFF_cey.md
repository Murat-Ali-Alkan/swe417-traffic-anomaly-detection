# Developer Handoff — `@cey`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@cey` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@cey`
- **Date:** 2026-12-03
- **Active Branch:** `feat/cey/from-2c-on`
- **Active Milestone:** Phase 2C Completed → Ready for Phase 3 (`src/kinematics.py`)
- **Last Completed:**
  - Local `.agent-me` (`cey`) configured; `2B.1` skipped per team decision (default `bytetrack.yaml` selected).
  - `2C.1`: Locked `configs/default.yaml` (`yolo26m.pt`, `imgsz: 960`, `iou: 0.70`, `agnostic_nms: true`, `bytetrack.yaml`) and implemented production `src/detect_track.py` (Layer 0 integration, video-level tracker reset, two-tier `entity_group="vehicle"` + majority-voted `dominant_class`, 12-column DataFrame/CSV output + CLI).
  - Updated `docs/agent/04_TASK_BOARD.md` and `docs/agent/01_ARCHITECTURE.md`.
- **Last Verification (DoD):**
  - `python smoke_test.py --device cpu` → `FAZ 0 SMOKE TEST BASARILI`.
  - `python -m src.detect_track --video data/dev/dev_02_collision.mp4 --model yolo26s.pt --imgsz 640 --device cpu --max-frames 30 --output outputs/dev02_smoke_tracks.csv` → 210 rows, 30 frames, 9 tracks, 5.11s.
  - `python -m src.detect_track --video data/dev/dev_02_collision.mp4 --device cpu --max-frames 15 --output outputs/dev02_yolo26m_tracks.csv` (`yolo26m.pt @ 960`) → 111 rows, 15 frames, 8 tracks, 20.15s; 12-column CSV verified; 0 leakage into `data/test_25/`.

## Open Blockers / Coordination Needed
- None. CPU-only local machine (`torch 2.15.0+cpu`); use `--max-frames` or `--model yolo26s.pt` for quick local dev checks and keep `configs/default.yaml` locked to `yolo26m.pt @ 960`.
- Commit & push `feat/cey/from-2c-on` (or open PR for Phase 2C) before/while coordinating Phase 3 (`3.1`) with `@mur` and `@sud`.

## Immediate Next Step
- **Task ID:** `3.1` — Phase 3 trajectory smoothing & scale-normalized kinematics (`src/kinematics.py`).
- **Target Scope:** `src/kinematics.py`, `docs/phases/phase3-kinematics/`
- **DoD:** Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, short gap interp (`<=5–8` frames), 5-frame median + Savitzky-Golay (`deriv=0/1/2`), `sqrt(w*h)` normalization verified on `data/dev/` with 0 leakage into `data/test_25/`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_cey.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@cey`. Phase 2C (`src/detect_track.py`) is done on `feat/cey/from-2c-on`; guide me step-by-step through Phase 3 (`3.1` — `src/kinematics.py`) while keeping me in control of each step."*
