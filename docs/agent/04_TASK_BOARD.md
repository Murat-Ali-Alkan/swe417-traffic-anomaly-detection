# Shared Active Task Board — Phase 2B–2C to Phase 7

> **SSOT Rule:** Contains **ACTIVE & UPCOMING tasks only** across `@mur`, `@cey`, and `@sud`. Completed Phase 0–2A history lives in `docs/agent/archive/faz0-2a_summary.md` and `docs/agent/archive/legacy/roadmap.md`.
> **Statuses:** `TODO` | `IN_PROGRESS` | `REVIEW` | `BLOCKED` | `DONE`
> **Edit Rule:** Pull latest `main` before editing; update only your own rows unless coordinating a shared milestone.

## Active Coordination Table

| ID | Task | Owner (`@dev`) | Branch | Scope (Locked Paths) | Status | DoD / Gate |
|---|---|---|---|---|---|---|
| **0.D** | Initialize team docs architecture (`!teamdocs-init`) & merge to `main` | `@mur` | `chore/teamdocs-setup` | `AGENTS.md`, `.gitignore`, `docs/agent/`, `docs/human/`, `README.md` | `REVIEW` | All line caps met, 0 broken links, 0 hardcoded paths |
| **2B.1** | Phase 2B tracker benchmark (`ByteTrack` vs `TrackTrack` vs `BoT-SORT` + `agnostic_nms=True`) with `yolo26m @ 960` on `data/dev/` | `unassigned` | `—` | `experiments/phase2b_tracker_benchmark*.py`, `docs/phases/phase2-detect-track/` | `TODO` | ID-switch, overlap ID retention, fragmentation measured on `data/dev/` |
| **2C.1** | Phase 2C production `src/detect_track.py` (two-tier `entity_group` + `dominant_class`) & lock `configs/default.yaml` (`imgsz: 960` + winning tracker) | `unassigned` | `—` | `src/detect_track.py`, `configs/default.yaml` | `TODO` | `⛔ Approval on 2B winner`; clean `(frame_idx, t, track_id, bbox, conf, entity_group, dominant_class)` stream on `data/dev/` |
| **3.1** | Phase 3 trajectory smoothing & scale-normalized kinematics (`ground-contact proxy`, `<=5–8` frame interp, 5-frame median + Savitzky-Golay, `sqrt(w*h)`) | `unassigned` | `—` | `src/kinematics.py`, `docs/phases/phase3-kinematics/` | `TODO` | Noise-free velocity & longitudinal accel plots on `data/dev/` |
| **4.1** | Phase 4 hybrid JSON polygon ROI & `G x G` spatial flow direction grid + parked-vehicle filter | `unassigned` | `—` | `src/roi.py`, `configs/roi/` | `TODO` | ROI membership & expected flow angle diff verified on `data/dev/` |
| **5.1** | Phase 5 single-vehicle anomalies: `wrong_way` (cosine `< -0.5` + persistence + majority vote) & `sudden_decel` | `unassigned` | `—` | `src/anomalies.py` | `TODO` | Minimal FP on `dev_01_normal`; accurate timestamps on `dev_04_wrongway` & `dev_05_decel` |
| **6.1** | Phase 6 pairwise anomalies (`near_miss`, `collision`) + local `Farnebäck Optical Flow` & local OSD + unified event schema | `unassigned` | `—` | `src/anomalies.py`, `configs/default.yaml` | `TODO` | All 4 anomaly classes emitted in unified JSON/CSV schema on `data/dev/` |
| **7.1** | Phase 7 one-shot evaluation on sealed `data/test_25/` (`ground_truth.csv`), PR-AUC/F1/FAR/Gaussian `T`/`S`/FPS & annotated demo videos | `unassigned` | `—` | `src/eval.py`, `docs/phases/phase7-eval/` | `TODO` | `⛔ User Approval before touching data/test_25/`; full metrics + error analysis |

## Active Phase Checklist — Phase 2B & 2C (Detect + Track Lock)
- [ ] **2B.1 (`unassigned`):** Run `ByteTrack` (`bytetrack.yaml`), `TrackTrack` (`tracktrack.yaml`), and `BoT-SORT` (`botsort.yaml`) side-by-side on `data/dev/` using `yolo26m.pt @ imgsz=960, iou=0.70, nms=None`; also verify `agnostic_nms=True` (zeroes `car+truck` twin boxes) does not hurt close-vehicle collision recall.
- [ ] **2B.1 Report:** Document comparison metrics (ID switches, simultaneous ID retention during collision/near-miss overlap, track fragmentation, FPS) under `docs/phases/phase2-detect-track/`.
- [ ] **2C.1 (`unassigned`):** After team approval of winning tracker, lock `detector.imgsz: 960` and `tracker.candidate` in `configs/default.yaml`, implement `src/detect_track.py` with `entity_group="vehicle"` + majority-voted `dominant_class`, and pass DoD checks.

## Upcoming Phases Summary (Phases 3–7 — Detailed Criteria)
- [ ] **3.1 (Layer 3 — Kinematics):** Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, short occlusion gap interpolation, Savitzky-Golay `deriv=0/1/2`, `body-lengths/s` & `body-lengths/s^2`; review class scale factor (`motorcycle` vs `bus/truck`).
- [ ] **4.1 (Layer 4 — ROI & Flow):** Lightweight OpenCV JSON polygons + automatic `G x G` spatial flow histogram; confirm hybrid vs auto balance across multi-camera clips.
- [ ] **5.1 (Layer 5A — Single Anomalies):** `wrong_way` & `sudden_decel` thresholds tuned on `data/dev/` to separate normal red-light braking queues from sudden hard braking.
- [ ] **6.1 (Layer 5B — Pairwise + Local DIP):** TTC/CPA + post-conflict tracking + union-bbox (`+20%` margin) `Farnebäck Optical Flow` + local OSD + gradient/edge energy; unified temporal-NMS event engine.
- [ ] **7.1 (Layer 6 — Sealed Final Eval):** Single run on `data/test_25/` (25 videos, 32 GT rows); consult `docs/accident-metric-design-notes.md` before finalizing Gaussian `T`/`S` protocol.
