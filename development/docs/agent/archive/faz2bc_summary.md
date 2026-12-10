# Completed Phases Archive — Task 0.D & Phases 2B–2C

> **Archive Notice:** Completed milestone summary moved out of `docs/agent/04_TASK_BOARD.md`. Never auto-read; consult only when historical context is required.

## Task 0.D — Multi-Developer Docs Architecture (`DONE`)
- Initialized `AGENTS.md`, `docs/agent/`, `docs/human/`, and `.agent-me` convention on `chore/teamdocs-setup` and merged into `main` via PR #1 (`fed3eab`).

## Phase 2B — Ultralytics 6-Tracker Benchmark & Ablations (`DONE`)
- Built `experiments/phase2b_tracker_benchmark.py` reading all YOLO (`yolo26m.pt @ imgsz=960, conf=0.20, iou=0.70, nms=None`) and Layer 0 settings from `configs/default.yaml`; tested exclusively on `data/dev/` (`4,271` clean frames, RTX 3050 Ti FP16).
- **Part A (6 Built-in Trackers):** Benchmarked `tracktrack`, `bytetrack`, `botsort`, `ocsort`, `deepocsort`, and `fasttrack`. Uncovered that default `tracktrack.yaml` (`new_track_thresh=0.70, high=0.60, low=0.25`) drops `30.5%` of real detections (`54,458 -> 37,859`) and misses all `14` near-miss overlap frames in `dev_03_nearmiss`.
- **Part B1 (`agnostic_nms=True`):** Eliminated all `347` cross-class (`car+truck`) twin-box artifacts on `dev_02+dev_03` (`347 -> 0`) while retaining `14/14` real near-miss overlaps; cut `ByteTrack` short tracks `40.0% -> 22.3%`, quadrupled median track length `21.0 -> 90.0` frames, and halved class flicker `1.16% -> 0.63%`.
- **Part B2 (Fixed-CCTV `gmc_method: none`):** Disabling `sparseOptFlow` GMC boosted `TrackTrack` `+36.1%` (`21.11 -> 28.74 E2E FPS`) and `BoT-SORT` `+38.2%` (`25.21 -> 34.85 E2E FPS`) with zero quality loss.
- **Fair Finalist Round (`--fair-finalists`, matched `0.25/0.10`, `gmc=none`, `agnostic_nms=True`):**
  - **Winner:** **`bytetrack.yaml` + `agnostic_nms=True`** (`35.50 E2E FPS`, `178 MB` VRAM, `241` total gaps, `33.3%` post-overlap survival, `14/14` near-miss, zero custom YAML maintenance).
  - Runner-up: `ocsort_byte` (`use_byte=True`, `33.29 E2E FPS`, `243` gaps, `112f` median). Third: `tracktrack_fair` (`411` gaps, still `0/14` on `dev_03_nearmiss`).
- Documented in `docs/phases/phase2-detect-track/benchmark-report.md` (Sections 5–8) + interactive `colab-notebooks/03_phase2b_tracker_finalists_demo.ipynb`.

## Phase 2C — Production `src/detect_track.py` & Config Lock (`DONE`)
- Locked `configs/default.yaml` (`yolo26m.pt`, `imgsz: 960`, `conf: 0.20`, `iou: 0.70`, `agnostic_nms: true`, `bytetrack.yaml`).
- Implemented lean `src/detect_track.py` (`load_detect_track_config`, `resolve_device`, `assign_dominant_classes`, `detect_and_track_video`, CLI) producing the 12-column Layer 1–2 stream with per-video state/ID reset and `quantize` FP16 support.
- **DoD Verified:** `python -m src.detect_track --video data/dev/dev_04_wrongway.mp4` matched Phase 2B bit-for-bit (`16,731` rows, `95` IDs, `{'car': 70, 'truck': 24, 'motorcycle': 1}`) and `python smoke_test.py` printed `FAZ 0 SMOKE TEST BASARILI`.
