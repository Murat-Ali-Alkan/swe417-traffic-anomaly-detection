# Developer Handoff — `@mur`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@mur` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@mur`
- **Date:** 2026-12-03
- **Active Branch:** `feat/mur/phase2b-tracker-benchmark` *(Phase 2B–2C + Phase 3 pushed to `origin`)*
- **Active Milestone:** Phase 3 (`REVIEW`) → Phase 4 (`src/roi.py`)
- **Last Completed:**
  - Completed Phase 2B–2C (`experiments/phase2b_tracker_benchmark.py`, `benchmark-report.md` Sec 5–8, `src/detect_track.py` with `quantize` FP16 fix, locked `configs/default.yaml`); archived to `docs/agent/archive/faz2bc_summary.md`.
  - Implemented & tuned Phase 3 `src/kinematics.py` + `configs/default.yaml` (`savgol=0.60s`, `scale=1.00s`, `speed_drop=0.60s`, `border_margin_px=12`), diagnostic script `experiments/phase3_kinematics_diagnostics.py`, and `colab-notebooks/04_phase3_kinematics_demo.ipynb` (incl. Adım 6 live speed/accel/trajectory MP4).
- **Last Verification (DoD):** `src.kinematics` on `data/dev/`: `dev_01_normal` = `0` composite false braking (`1,174 -> 55` raw `a<=-1.5`, `0` composite); `dev_05_decel` = `14` frames on `#77` only (`-3.21 bl/s²`); `dev_04_wrongway` = `1,029 -> 94` raw / `19` composite. Audit passed (`0` broken links, `0` hardcoded paths, `0` notebook outputs). Pending: `python smoke_test.py` after Phase 3 to flip `3.1` -> `DONE`.

## Open Blockers / Coordination Needed
- Run `python smoke_test.py` to close `3.1` (`REVIEW` -> `DONE`), and merge `feat/mur/phase2b-tracker-benchmark` to `main` when ready so `@cey` & `@sud` receive Layers 1–3.

## Immediate Next Step
- **Task ID:** `4.1` (after 1-command `smoke_test.py` closure of `3.1`) — Design & implement Layer 4 (`src/roi.py`, `configs/roi/`): lightweight JSON polygon ROI + automatic `G x G` spatial flow direction grid + parked-vehicle filter.
- **Target Scope:** `src/roi.py`, `configs/roi/`
- **DoD:** ROI membership & expected flow angle difference verified on `data/dev/` + `python smoke_test.py`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_mur.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@mur`. Close `3.1` after I run `smoke_test.py`, then let's discuss and design Task `4.1` (`src/roi.py` — short and readable code, manual command execution)."*
