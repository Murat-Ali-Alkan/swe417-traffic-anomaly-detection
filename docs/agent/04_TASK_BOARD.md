# Shared Active Task Board — Phase 3 to Phase 7

> **SSOT Rule:** Contains **ACTIVE & UPCOMING tasks only** across `@mur`, `@cey`, and `@sud`. Completed history lives in `docs/agent/archive/faz0-2a_summary.md`, `docs/agent/archive/faz2bc_summary.md`, and `docs/agent/archive/legacy/roadmap.md`.
> **Statuses:** `TODO` | `IN_PROGRESS` | `REVIEW` | `BLOCKED` | `DONE`
> **Edit Rule:** Pull latest `main` before editing; update only your own rows unless coordinating a shared milestone.

## Active Coordination Table

| ID | Task | Owner (`@dev`) | Branch | Scope (Locked Paths) | Status | DoD / Gate |
|---|---|---|---|---|---|---|
| **3.1** | Phase 3 trajectory smoothing & scale-normalized kinematics (`ground-contact proxy`, `<= 0.35s` interp, `median_filter` + `savgol_filter`, `d(v_norm)/dt`, `rel_speed_drop`, border mask) | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/kinematics.py`, `configs/default.yaml`, `colab-notebooks/04_phase3_kinematics_demo.ipynb` | `REVIEW` | Dev verified (`dev_01_normal`: `0` composite FP; `dev_05_decel`: `14` frames `#77`); run `smoke_test.py` to close `DONE` |
| **4.1** | Phase 4 hybrid JSON polygon ROI & `G x G` spatial flow direction grid + parked-vehicle filter | `unassigned` | `—` | `src/roi.py`, `configs/roi/` | `TODO` | ROI membership & expected flow angle diff verified on `data/dev/` |
| **5.1** | Phase 5 single-vehicle anomalies: `wrong_way` (cosine `< -0.5` + persistence + majority vote) & `sudden_decel` | `unassigned` | `—` | `src/anomalies.py` | `TODO` | Minimal FP on `dev_01_normal`; accurate timestamps on `dev_04_wrongway` & `dev_05_decel` |
| **6.1** | Phase 6 pairwise anomalies (`near_miss`, `collision`) + local `Farnebäck Optical Flow` & local OSD + unified event schema | `unassigned` | `—` | `src/anomalies.py`, `configs/default.yaml` | `TODO` | All 4 anomaly classes emitted in unified JSON/CSV schema on `data/dev/` |
| **7.1** | Phase 7 one-shot evaluation on sealed `data/test_25/` (`ground_truth.csv`), PR-AUC/F1/FAR/Gaussian `T`/`S`/FPS & annotated demo videos | `unassigned` | `—` | `src/eval.py`, `docs/phases/phase7-eval/` | `TODO` | `⛔ User Approval before touching data/test_25/`; full metrics + error analysis |

## Active Phase Checklist — Phase 3 (Layer 3: Kinematics)
- [x] **3.1 Code & Config (`@mur`):** Added `kinematics:` block (`savgol=0.60s`, `scale=1.00s`, `speed_drop=0.60s`, `border_margin_px=12`) to `configs/default.yaml` and implemented `src/kinematics.py` with perspective-free `d(speed_norm)/dt`, `rel_speed_drop`, and `accel_valid` mask.
- [x] **3.1 Visual Demo & Dev Check (`@mur`):** Verified on `data/dev/` (`dev_01_normal`: `0` composite false braking; `dev_05_decel`: `14` frames on `#77` only; `dev_04_wrongway`: `1,029 -> 94` raw / `19` composite) + visual MP4 review via `04_phase3_kinematics_demo.ipynb` (Clear All Outputs done).
- [ ] **3.1 Final DoD Close (`@mur`):** Run `python smoke_test.py` to flip `3.1` from `REVIEW` to `DONE`, then start `4.1` (`src/roi.py`).

## Upcoming Phases Summary (Phases 3–7 — Detailed Criteria)
- [ ] **3.1 (Layer 3 — Kinematics):** Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, short occlusion gap interpolation, Savitzky-Golay `deriv=0/1/2`, `body-lengths/s` & `body-lengths/s^2`; review class scale factor (`motorcycle` vs `bus/truck`).
- [ ] **4.1 (Layer 4 — ROI & Flow):** Lightweight OpenCV JSON polygons + automatic `G x G` spatial flow histogram; confirm hybrid vs auto balance across multi-camera clips.
- [ ] **5.1 (Layer 5A — Single Anomalies):** `wrong_way` & `sudden_decel` thresholds tuned on `data/dev/` to separate normal red-light braking queues from sudden hard braking.
- [ ] **6.1 (Layer 5B — Pairwise + Local DIP):** TTC/CPA + post-conflict tracking + union-bbox (`+20%` margin) `Farnebäck Optical Flow` + local OSD + gradient/edge energy; unified temporal-NMS event engine.
- [ ] **7.1 (Layer 6 — Sealed Final Eval):** Single run on `data/test_25/` (25 videos, 32 GT rows); consult `docs/accident-metric-design-notes.md` before finalizing Gaussian `T`/`S` protocol.
