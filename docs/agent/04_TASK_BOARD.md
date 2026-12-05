# Shared Active Task Board — Phase 3 to Phase 7

> **SSOT Rule:** Contains **ACTIVE & UPCOMING tasks only** across `@mur`, `@cey`, and `@sud`. Completed history lives in `docs/agent/archive/faz0-2a_summary.md`, `docs/agent/archive/faz2bc_summary.md`, and `docs/agent/archive/legacy/roadmap.md`.
> **Statuses:** `TODO` | `IN_PROGRESS` | `REVIEW` | `BLOCKED` | `DONE`
> **Edit Rule:** Pull latest `main` before editing; update only your own rows unless coordinating a shared milestone.

## Active Coordination Table

| ID | Task | Owner (`@dev`) | Branch | Scope (Locked Paths) | Status | DoD / Gate |
|---|---|---|---|---|---|---|
| **3.1** | Phase 3 trajectory smoothing & scale-normalized kinematics (`ground-contact proxy`, `<= 0.35s` interp, `median_filter` + `savgol_filter`, `d(v_norm)/dt`, `rel_speed_drop`, border mask) | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/kinematics.py`, `configs/default.yaml`, `colab-notebooks/04_phase3_kinematics_demo.ipynb` | `REVIEW` | Dev verified (`dev_01_normal`: `0` composite FP; `dev_05_decel`: `14` frames `#77`); run `smoke_test.py` to close `DONE` |
| **4.1** | Phase 4 zero-config trajectory + DIP morphology active road mask, parked/short-track/border filters, Leave-One-Track-Out spatial flow field & optional JSON polygon ROI | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/roi.py`, `configs/roi/`, `configs/default.yaml`, `colab-notebooks/05_phase4_roi_demo.ipynb` | `REVIEW` | Dev verified (`dev_01`: `0` candidates, `dev_04`: `#2/#521/#570` `-0.99/-1.00`, `dev_05`: `0`); run `smoke_test.py` + Clear Outputs to close `DONE` |
| **5.1** | Phase 5 single-vehicle anomalies: `wrong_way` (persistence + majority vote + min disp + split-ID merge) & `sudden_decel` in unified event schema | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/anomalies.py`, `configs/default.yaml`, `colab-notebooks/06_phase5_anomalies_demo.ipynb` | `REVIEW` | Dev & video verified (`dev_01`: `0`, `dev_04`: `2` `wrong_way` `#2`/`#570`, `dev_05`: `1` `sudden_decel` `#77`); run `smoke_test.py` + Clear Outputs to close `DONE` |
| **6.1** | Phase 6 pairwise anomalies (`near_miss`, `collision`) + local `Farnebäck Optical Flow` & local OSD + unified event schema & presentation demo | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/anomalies.py`, `configs/default.yaml`, `colab-notebooks/07_phase6_all_anomalies_demo.ipynb` | `REVIEW` | All 6 `data/dev/` clips verified (`dev_01`: 0, `dev_02`: 1 `collision`, `dev_03`: 1 `near_miss`, `dev_04`: 2 `wrong_way`, `dev_05`: `near_miss`+`sudden_decel`, `dev_06`: `near_miss`+`sudden_decel`); run `smoke_test.py` to close `DONE` |
| **7.1** | Phase 7 one-shot evaluation on sealed `data/test_25/` (`ground_truth.csv`), PR-AUC/F1/FAR/Gaussian `T`/`S`/FPS & annotated demo videos | `unassigned` | `—` | `src/eval.py`, `docs/phases/phase7-eval/` | `TODO` | `⛔ User Approval before touching data/test_25/`; full metrics + error analysis |

## Active Phase Checklist — Phases 3–6 (Layers 3–5B: Kinematics, ROI & 4-Class Anomaly Engine)
- [x] **3.1 Code, Config & Demo (`@mur`):** `src/kinematics.py`, `configs/default.yaml` (`kinematics:`), `04_phase3_kinematics_demo.ipynb` verified on `data/dev/` (`dev_01_normal`: `0` composite FP; `dev_05_decel`: `14` frames on `#77`).
- [x] **4.1 Prototype, Code, Config & Demo (`@mur`):** Verified Karar 009 via `experiments/phase4_roi_prototype.py`, implemented `src/roi.py` + `configs/default.yaml` (`roi:`) + `configs/roi/.gitkeep` + `colab-notebooks/05_phase4_roi_demo.ipynb`.
- [x] **5.1 Code, Config & Video Demo (`@mur`):** Implemented `src/anomalies.py` (Layer 5A) + `configs/default.yaml` (`anomalies:`) + `colab-notebooks/06_phase5_anomalies_demo.ipynb` (`dev_01`: `0`; `dev_04`: `2` `wrong_way`; `dev_05`: `1` `sudden_decel` `#77` — visually verified on MP4).
- [x] **6.1 Diagnostics, Layer 5B & Presentation Demo (`@mur`):** Calibrated via `experiments/phase6_pairwise_diagnostics.py`, implemented Layer 5B (`near_miss`, `collision`, `blind_dip`, local Farnebäck/Sobel & trend-residual OSD) in `src/anomalies.py` + `configs/default.yaml` + `colab-notebooks/07_phase6_all_anomalies_demo.ipynb` (Karar 011).
- [ ] **3.1–6.1 Final DoD Close (`@mur`):** Run `python smoke_test.py` (+ confirm Clear All Outputs on edited notebooks) to flip `3.1`–`6.1` -> `DONE`, then start `7.1` (Phase 7 eval).

## Upcoming Phases Summary (Phases 3–7 — Detailed Criteria)
- [ ] **3.1 (Layer 3 — Kinematics):** Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, short occlusion gap interpolation, Savitzky-Golay `deriv=0/1/2`, `body-lengths/s` & `body-lengths/s^2`; review class scale factor (`motorcycle` vs `bus/truck`).
- [ ] **4.1 (Layer 4 — ROI & Flow):** Lightweight OpenCV JSON polygons + automatic `G x G` spatial flow histogram; confirm hybrid vs auto balance across multi-camera clips.
- [ ] **5.1 (Layer 5A — Single Anomalies):** `wrong_way` & `sudden_decel` thresholds tuned on `data/dev/` to separate normal red-light braking queues from sudden hard braking.
- [ ] **6.1 (Layer 5B — Pairwise + Local DIP):** TTC/CPA + post-conflict tracking + union-bbox (`+20%` margin) `Farnebäck Optical Flow` + local OSD + gradient/edge energy; unified temporal-NMS event engine.
- [ ] **7.1 (Layer 6 — Sealed Final Eval):** Single run on `data/test_25/` (25 videos, 32 GT rows); consult `docs/accident-metric-design-notes.md` before finalizing Gaussian `T`/`S` protocol.
