# Completed Phases Archive — Phases 0, 1, and 2A

> **Archive Notice:** Historical summary of completed milestones moved out of active task boards. Never auto-read; consult only when historical context is required. Full original roadmap backup: `docs/agent/archive/legacy/roadmap.md`.

## Phase 0 — `dip-project` Environment & Repository Skeleton (`DONE`)
- Created isolated Conda environment `dip-project` (`Python 3.12`, `PYTHONNOUSERSITE=1`) with hardware-agnostic `device: "auto"` (`cuda` FP16 → `mps` → `cpu` FP32).
- Verified `smoke_test.py` across packages (`torch`, `ultralytics`, `opencv-python`, `scipy`, `supervision`, `lap`, `pyyaml`, `yt-dlp`), `yolo26s.pt` (71.32 MB FP16 peak VRAM on RTX 3050 Ti), and 3 tracker configs (`bytetrack.yaml`, `tracktrack.yaml`, `botsort.yaml`).
- Established repo skeleton (`src/`, `configs/default.yaml`, `experiments/`, `colab-notebooks/`, `data/dev/`, `data/test_25/`, `outputs/`, `docs/`).

## Phase 1 — Dataset Collection (`6 dev` + Sealed `25 test_25`) & Layer 0 (`DONE`)
- Built reproducible downloaders `download_dev_videos.py` (6 fixed-CCTV dev clips) and `download_test25_videos.py` (25 unique test clips, 0 overlap with `dev`, 6 auto-trimmed start segments, 3 Lanczos `576p` upscales to meet `>= 512x512`).
- Created manual 6-column `data/test_25/ground_truth.csv` (32 event rows across 25 clips: 14 collision, 5 sudden_decel, 4 near_miss, 4 wrong_way, 4 normal) and sealed `data/test_25/` until Phase 7.
- Implemented `src/preprocess.py` (`inspect_video`, `iter_clean_frames` runtime `cv2.absdiff` deduplication + real `dt`, CLI audit).
- Calibrated `duplicate_diff_thresh` from `0.50` down to **`0.02`** on `data/dev/` (`docs/phases/phase1-preprocess/report.md`): removed all 58 frozen frames (`12.06%`) in `dev_05_decel` while keeping `98.54%+` frames in night/normal clips; reduced raw speed jitter `86.5 -> 55.8 px/s` (`-35.5%`).

## Phase 2A — Detector & NMS/End-to-End Benchmark (`DONE`)
- Benchmarked `yolo26s`/`m` x `640`/`960` and 7 NMS/end2end modes on `data/dev/` (`4,271` clean frames, RTX 3050 Ti FP16) via `experiments/phase2a_detector_benchmark.py` (`docs/phases/phase2-detect-track/benchmark-report.md`).
- **Winner:** **`yolo26m.pt @ imgsz=960, iou=0.70, nms=None`** (`34.3 FPS`, `166 MB` peak VRAM, `+43.2%` night detections vs `yolo26s@640`, `2.77x` motorcycle recall, lowest class flicker `28.9%`).
- Rejected `nms=False` (`end2end=True`) due to severe duplicate-box explosion on overlaps (`14 -> 912` in `dev_03_nearmiss`). Flagged `agnostic_nms=True` (`202 -> 0` cross-class twin boxes) for Phase 2B validation with trackers.
- Confirmed two-tier class necessity (`entity_group="vehicle"` + `dominant_class`) because `43.8%` of tracks in dense `dev_04_wrongway` still flicker `car <-> truck`.
- Produced visual demos (`01_preprocess_demo.ipynb`, `02_phase2_detector_demo.ipynb`) and 7 midterm presentation figures (`docs/midterm-presentation-summary.md`).
