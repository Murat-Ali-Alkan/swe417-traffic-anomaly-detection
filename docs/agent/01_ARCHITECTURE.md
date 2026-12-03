# Technical Architecture — SWE 417 Project-9 (Traffic Anomaly Detection)

> Living map of the codebase shared by `@mur`, `@cey`, and `@sud`. Update with minimal diffs whenever modules, directories, configs, or interfaces change.
> Deep 4-paper literature rationale is preserved in `docs/tools-and-reasons.md`.

## 1. Directory Structure
```text
.                                       # Repo root (Proje/Codes/)
├── AGENTS.md                           # Agent entrypoint & boot read order
├── README.md                           # Human project overview & quick setup
├── configs/
│   └── default.yaml                    # Central config (detector, classes, tracker, preprocess)
├── src/                                # Production-only verified pipeline modules
│   ├── __init__.py
│   ├── preprocess.py                   # Layer 0: video hygiene & runtime frozen-frame filter
│   ├── detect_track.py                 # Layer 1-2: YOLO26m + ByteTrack & two-tier class contract
│   └── kinematics.py                   # Layer 3: ground-contact smoothing & scale-normalized kinematics
├── experiments/                        # Local .py benchmarks & ablation scripts (non-prod)
│   └── phase2a_detector_benchmark.py   # Phase 2A YOLO26s/m x 640/960 & NMS benchmark
├── colab-notebooks/                    # Visual demos & Colab notebooks (Clear All Outputs!)
├── data/
│   ├── dev/                            # 6 fixed-CCTV dev clips (ALL tuning/benchmarks here)
│   └── test_25/                        # SEALED 25 test clips + ground_truth.csv (Phase 7 ONLY)
├── outputs/                            # Gitignored generated videos, logs, charts
├── docs/
│   ├── agent/                          # English SSOT for AI agents + per-dev handoffs + archive
│   ├── human/                          # Turkish team dashboard, vision, decisions, setup
│   ├── dataset/                        # Sealed test_25 GT reference table
│   ├── notebooks/                      # Visual guides for .ipynb demo notebooks
│   ├── phases/                         # Phase design specs, walkthroughs, reports & PNG assets
│   └── *.md                            # Preserved academic/onboarding/presentation references
├── presentation-materials/             # Slides notes, cheatsheets, paper figures
├── requirements.txt                    # Python package manifest (install PyTorch first)
├── smoke_test.py                       # Hardware-agnostic (cuda/mps/cpu) environment check
├── download_dev_videos.py              # Reproducible downloader for data/dev/ (6 clips)
└── download_test25_videos.py           # Reproducible downloader for data/test_25/ (25 clips)
```

## 2. Core Modules & Boundaries

### Implemented
- **`src/preprocess.py` (Layer 0 — Verified):**
  - `load_preprocess_config(config_path="configs/default.yaml") -> dict[str, Any]`
  - `inspect_video(...)`: validates course floor (`>= 512x512`, `>= 15.0s`, valid FPS) and measures frozen-frame ratio.
  - `iter_clean_frames(...)`: memory-friendly generator skipping frozen CCTV frames via `cv2.absdiff < 0.02` (calibrated on `data/dev/`) without modifying `.mp4` files; yields `(frame_idx, timestamp_sec, dt, frame)` with real `dt`.
  - CLI entrypoint (`python -m src.preprocess --dir data/dev --check-duplicates`).
- **`src/detect_track.py` (Layer 1–2 — Verified, Phase 2C):**
  - `load_detect_track_config(config_path="configs/default.yaml") -> dict[str, Any]`
  - `resolve_device(...)` (`cuda` FP16 → `mps` FP32 → `cpu` FP32) & `reset_tracker_state(model)` (video-level tracker/ID reset).
  - `compute_dominant_classes(df)`: assigns majority-voted `dominant_class` per `track_id` (tie-break by highest `sum(conf)`).
  - `detect_and_track_video(...) -> pd.DataFrame`: consumes Layer 0 `iter_clean_frames`, runs `YOLO26m @ 960` + `ByteTrack` (`iou=0.70`, `agnostic_nms=True`, `classes=[2, 3, 5, 7]`), and returns the 12-column schema `(frame_idx, timestamp_sec, dt, track_id, x1, y1, x2, y2, conf, raw_class, entity_group, dominant_class)`.
  - CLI entrypoint (`python -m src.detect_track --video data/dev/<clip>.mp4 --output outputs/tracks.csv`).
- **`src/kinematics.py` (Layer 3 — Verified, Phase 3):**
  - `load_kinematics_config(config_path="configs/default.yaml") -> dict[str, Any]`
  - `interpolate_short_gaps(track_df, timeline, max_gap_frames=6)`: linearly patches `<= 6` clean-frame occlusion gaps without dropping stopped accident tracks.
  - `compute_kinematics(tracks_df, config_path) -> pd.DataFrame`: computes ground-contact proxy `(x_c, y_bottom - 0.10*h)`, 5-frame median + Savitzky-Golay smoothing, real-`timestamp_sec` velocity/heading/longitudinal acceleration, and `sqrt(w*h)` scale normalization (`speed_norm`, `accel_long_norm`) into 31-column `KINEMATICS_COLUMNS`.
  - CLI entrypoint (`python -m src.kinematics --input outputs/tracks.csv --output outputs/kinematics.csv`).
- **`configs/default.yaml` (Central Config — Phase 3 Updated):**
  - Holds `detector` (`yolo26m.pt`, `imgsz: 960`, `conf: 0.20`, `iou: 0.70`, `agnostic_nms: true`, `half: true`, `device: "auto"`), `classes`, `tracker` (`bytetrack.yaml`), `preprocess` (`duplicate_diff_thresh: 0.02`), and `kinematics` (`max_gap_frames: 6`, `median_window: 5`, `savgol_window: 9`, neutral `1.0` `class_scale_factors`).
- **`experiments/phase2a_detector_benchmark.py` (Non-Prod Benchmark):**
  - Evaluates `yolo26s`/`m` x `640`/`960` and 7 NMS/end2end modes on `data/dev/`.

### Planned (`src/`)
- **`src/roi.py` (Layer 4, Phase 4):** Hybrid JSON polygon ROI (OpenCV) + automatic `G x G` spatial flow direction grid + parked-vehicle filter.
- **`src/anomalies.py` (Layer 5, Phases 5–6):**
  - Single-vehicle (`5A`): `wrong_way` (cosine angle `< -0.5` + persistence + majority vote) and `sudden_decel` (moving precondition + scale-normalized negative longitudinal acceleration + relative speed drop).
  - Pairwise + local DIP (`5B`): `near_miss` and `collision` using TTC/CPA + post-conflict tracking + localized `cv2.calcOpticalFlowFarneback` (union bbox + 20% margin) + local OSD (bbox area/aspect distortion) + local gradient/edge energy change.
- **`src/eval.py` (Layer 6, Phase 7):** One-shot evaluation on sealed `data/test_25/` against `data/test_25/ground_truth.csv` (Precision, Recall, F1, PR-AUC, FAR, Gaussian `T`/`S`, FPS) + annotated demo video export (`supervision` + OpenCV).

## 3. Data Contracts & Key Flows
```text
Raw CCTV .mp4
  -> Layer 0 (src/preprocess.py): (frame_idx, timestamp_sec, dt, frame)
  -> Layer 1-2 (src/detect_track.py): (frame_idx, t, track_id, bbox, conf, entity_group, dominant_class)
  -> Layer 3 (src/kinematics.py): smoothed ground point, velocity vector, heading, longitudinal accel (scale-normalized)
  -> Layer 4 (src/roi.py): ROI membership & expected lane/grid flow vector
  -> Layer 5 (src/anomalies.py): unified events -> (video_id, event_type, start_sec, peak_sec, end_sec, track_ids, dominant_classes, bbox, score)
  -> Layer 6 (src/eval.py): metrics & annotated video output
```
- **Vehicle Class Scope:** Motorized vehicles only — MS COCO IDs `[2, 3, 5, 7]` (`car`, `motorcycle`, `bus`, `truck`).
- **Sealed Ground Truth (`data/test_25/ground_truth.csv`):** 6 columns (`video_name, video_labels, event_type, start_sec, end_sec, notes`), 32 event rows across 25 original CCTV clips (0 overlap with `data/dev/`).
