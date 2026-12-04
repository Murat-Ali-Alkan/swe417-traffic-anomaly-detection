# Developer Handoff — `@mur`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@mur` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@mur`
- **Date:** 2026-12-04
- **Active Branch:** `feat/mur/phase2b-tracker-benchmark` *(Phases 4–5A local changes ready for DoD close & commit; untracked `bulgular.md`)*
- **Active Milestone:** Phase 5A (`src/anomalies.py` `REVIEW`) → Phase 6 (`near_miss` & `collision` + localized Farnebäck Optical Flow & OSD)
- **Last Completed:**
  - Implemented & visually verified Phase 4 (`src/roi.py`, `configs/default.yaml` `roi:`, `configs/roi/.gitkeep`, `experiments/phase4_roi_prototype.py`, `colab-notebooks/05_phase4_roi_demo.ipynb`).
  - Implemented & visually verified Phase 5A (`src/anomalies.py`, `configs/default.yaml` `anomalies:`, `colab-notebooks/06_phase5_anomalies_demo.ipynb`, **Karar 010**):
    - `wrong_way`: persistence (`>= 0.70s`, gap `<= 0.35s`), majority vote (`>= 55%` & `med_cos <= -0.50`), min displacement (`>= 1.0` scale), and nearby split-ID merging (`<= 1.50s`, `<= 3.5` scale).
    - `sudden_decel`: composite braking (`accel <= -1.50`, `rel_speed_drop >= 0.35`, `speed_prev >= 0.80`, `>= 0.25s`, `<= 1.0s` cooldown) in unified event schema.
- **Last Verification (DoD):** Visually verified via `06_phase5_anomalies_demo.ipynb` MP4 + CLI on `data/dev/`: `dev_01_normal` = `0` events; `dev_04_wrongway` = `2` `wrong_way` (`#2` `9.94–13.85s` `0.983`, `#570` `21.99–25.76s` `0.988`); `dev_05_decel` = `1` `sudden_decel` (`#77` `8.03–8.47s` `0.661`). Pending: `python smoke_test.py` + Clear All Outputs on `05` & `06` notebooks to flip `3.1`–`5.1` -> `DONE`.

## Open Blockers / Coordination Needed
- Run `python smoke_test.py`, Clear All Outputs on `05_phase4_roi_demo.ipynb` & `06_phase5_anomalies_demo.ipynb`, decide on local `bulgular.md`, and merge `feat/mur/phase2b-tracker-benchmark` to `main` when ready.

## Immediate Next Step
- **Task ID:** `6.1` — Design & implement Phase 6 pairwise anomalies (`near_miss` & `collision`) inside `src/anomalies.py` + `configs/default.yaml`: TTC/CPA convergence, post-conflict tracking, localized `cv2.calcOpticalFlowFarneback` (union bbox + 20% margin), and local OSD (area/aspect distortion) verified on `dev_02_collision.mp4`, `dev_03_nearmiss.mp4`, and `dev_01_normal.mp4`.
- **Target Scope:** `src/anomalies.py`, `configs/default.yaml`
- **DoD:** All 4 anomaly classes emitted in unified JSON/CSV schema on `data/dev/` + `python smoke_test.py`.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_mur.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@mur`. Let's design Task `6.1` (Phase 6: `near_miss` & `collision` with TTC/CPA, post-conflict tracking, and localized Farnebäck Optical Flow + local OSD in `src/anomalies.py`; short readable code, manual command execution)."*
