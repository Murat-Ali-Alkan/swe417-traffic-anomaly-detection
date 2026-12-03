# Shared Active Task Board — Phase 2B–2C to Phase 7

> **SSOT Rule:** Contains **ACTIVE & UPCOMING tasks only** across `@mur`, `@cey`, and `@sud`. Completed Phase 0–2A history lives in `docs/agent/archive/faz0-2a_summary.md` and `docs/agent/archive/legacy/roadmap.md`.
> **Statuses:** `TODO` | `IN_PROGRESS` | `REVIEW` | `BLOCKED` | `DONE`
> **Edit Rule:** Pull latest `main` before editing; update only your own rows unless coordinating a shared milestone.

## Active Coordination Table

| ID | Task | Owner (`@dev`) | Branch | Scope (Locked Paths) | Status | DoD / Gate |
|---|---|---|---|---|---|---|
| **0.D** | Initialize team docs architecture (`!teamdocs-init`) & merge to `main` | `@mur` | `main` *(PR #1 merged)* | `—` *(unlocked)* | `DONE` | Merged to `main` (`fed3eab`); all line caps met, 0 broken links, 0 hardcoded paths |
| **2B.1** | Phase 2B tracker benchmark (`ByteTrack` vs `TrackTrack` vs `BoT-SORT` + `OC-SORT`/`DeepOCSORT`/`FastTrack` & `agnostic_nms=True`) with `yolo26m @ 960` on `data/dev/` | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `experiments/phase2b_tracker_benchmark.py`, `docs/phases/phase2-detect-track/benchmark-report.md` | `DONE` | Winner approved: `bytetrack.yaml` + `agnostic_nms=True` (`35.50 E2E FPS`, `14/14` near-miss, `0` twin boxes) |
| **2C.1** | Phase 2C production `src/detect_track.py` (two-tier `entity_group` + `dominant_class`) & lock `configs/default.yaml` (`imgsz: 960`, `agnostic_nms: true`, `bytetrack.yaml`) | `@mur` | `feat/mur/phase2b-tracker-benchmark` | `src/detect_track.py`, `configs/default.yaml` | `DONE` | Verified `dev_04_wrongway.mp4` (`16,731` rows, `95` IDs, 12-col CSV) + `smoke_test.py` passed |
| **3.1** | Phase 3 trajectory smoothing & scale-normalized kinematics (`ground-contact proxy`, `<=5–8` frame interp, 5-frame median + Savitzky-Golay, `sqrt(w*h)`) | `unassigned` | `—` | `src/kinematics.py`, `docs/phases/phase3-kinematics/` | `TODO` | Noise-free velocity & longitudinal accel plots on `data/dev/` |
| **4.1** | Phase 4 hybrid JSON polygon ROI & `G x G` spatial flow direction grid + parked-vehicle filter | `unassigned` | `—` | `src/roi.py`, `configs/roi/` | `TODO` | ROI membership & expected flow angle diff verified on `data/dev/` |
| **5.1** | Phase 5 single-vehicle anomalies: `wrong_way` (cosine `< -0.5` + persistence + majority vote) & `sudden_decel` | `unassigned` | `—` | `src/anomalies.py` | `TODO` | Minimal FP on `dev_01_normal`; accurate timestamps on `dev_04_wrongway` & `dev_05_decel` |
| **6.1** | Phase 6 pairwise anomalies (`near_miss`, `collision`) + local `Farnebäck Optical Flow` & local OSD + unified event schema | `unassigned` | `—` | `src/anomalies.py`, `configs/default.yaml` | `TODO` | All 4 anomaly classes emitted in unified JSON/CSV schema on `data/dev/` |
| **7.1** | Phase 7 one-shot evaluation on sealed `data/test_25/` (`ground_truth.csv`), PR-AUC/F1/FAR/Gaussian `T`/`S`/FPS & annotated demo videos | `unassigned` | `—` | `src/eval.py`, `docs/phases/phase7-eval/` | `TODO` | `⛔ User Approval before touching data/test_25/`; full metrics + error analysis |

## Active Phase Checklist — Phase 2B & 2C (Detect + Track Lock)
- [x] **2B.1 (`@mur`):** Benchmarked all 6 built-in Ultralytics trackers (`tracktrack`, `bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`) + `agnostic_nms=True`, `gmc_method=none`, and Fair Finalist Round (`bytetrack` vs `ocsort_byte` vs `tracktrack_fair`) on `data/dev/` with `yolo26m.pt @ 960`.
- [x] **2B.1 Report:** Documented full comparison tables, ablations, and recommendation in `docs/phases/phase2-detect-track/benchmark-report.md` (Sections 5–8) + `colab-notebooks/03_phase2b_tracker_finalists_demo.ipynb`.
- [x] **2C.1 (`@mur`):** Locked `imgsz: 960`, `agnostic_nms: true`, `bytetrack.yaml` in `configs/default.yaml`, implemented lean `src/detect_track.py`, and passed DoD checks (`dev_04_wrongway.mp4` + `smoke_test.py`).

## Upcoming Phases Summary (Phases 3–7 — Detailed Criteria)
- [ ] **3.1 (Layer 3 — Kinematics):** Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, short occlusion gap interpolation, Savitzky-Golay `deriv=0/1/2`, `body-lengths/s` & `body-lengths/s^2`; review class scale factor (`motorcycle` vs `bus/truck`).
- [ ] **4.1 (Layer 4 — ROI & Flow):** Lightweight OpenCV JSON polygons + automatic `G x G` spatial flow histogram; confirm hybrid vs auto balance across multi-camera clips.
- [ ] **5.1 (Layer 5A — Single Anomalies):** `wrong_way` & `sudden_decel` thresholds tuned on `data/dev/` to separate normal red-light braking queues from sudden hard braking.
- [ ] **6.1 (Layer 5B — Pairwise + Local DIP):** TTC/CPA + post-conflict tracking + union-bbox (`+20%` margin) `Farnebäck Optical Flow` + local OSD + gradient/edge energy; unified temporal-NMS event engine.
- [ ] **7.1 (Layer 6 — Sealed Final Eval):** Single run on `data/test_25/` (25 videos, 32 GT rows); consult `docs/accident-metric-design-notes.md` before finalizing Gaussian `T`/`S` protocol.
