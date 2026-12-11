# Technical Architecture — SWE 417 Project-9 (Traffic Anomaly Detection)

> Living map of the codebase shared by `@mur`, `@cey`, and `@sud`. Update with minimal diffs whenever modules, directories, configs, or interfaces change.
> Deep 4-paper literature rationale is preserved in `docs/tools-and-reasons.md`.

## 1. Directory Structure
```text
.                                       # Repo root (Proje/Codes/)
├── AGENTS.md                           # Agent entrypoint & boot read order
├── README.md                           # Human project overview & quick setup
├── configs/
│   ├── default.yaml                    # Central config (detector, classes, tracker, preprocess, kinematics, roi, anomalies)
│   └── roi/                            # Optional per-camera manual polygon ROI JSON overrides
├── src/                                # Production-only verified pipeline modules
│   ├── __init__.py
│   ├── preprocess.py                   # Layer 0: video hygiene & runtime frozen-frame filter
│   ├── detect_track.py                 # Layer 1-2: YOLO26m@960 + ByteTrack + two-tier classes
│   ├── kinematics.py                   # Layer 3: ground proxy, interp, median + Savitzky-Golay
│   ├── roi.py                          # Layer 4: DIP morphology road mask, parked/short filter & LOTO flow
│   └── anomalies.py                    # Layer 5A + 5B (done/REVIEW): unified 4-class anomaly engine + local DIP
├── experiments/                        # Local .py benchmarks & ablation scripts (non-prod)
│   ├── phase2a_detector_benchmark.py   # Phase 2A YOLO26s/m x 640/960 & NMS benchmark
│   ├── phase2b_tracker_benchmark.py    # Phase 2B 6-tracker sweep, ablations & fair finalists
│   ├── phase3_kinematics_diagnostics.py # Phase 3 A/B/C false-braking x-ray diagnostics
│   ├── phase4_roi_prototype.py         # Phase 4 active road mask & LOTO flow prototype/visuals
│   └── phase6_pairwise_diagnostics.py  # Phase 6 TTC/CPA, post-conflict, OSD & local Farnebäck/Sobel diagnostics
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
- **`src/detect_track.py` (Layer 1–2 — Verified):**
  - `load_detect_track_config(...)`, `resolve_device(...)`, `assign_dominant_classes(...)`, `detect_and_track_video(...) -> pd.DataFrame`.
  - Streams `iter_clean_frames` through locked `yolo26m.pt @ imgsz=960, conf=0.20, iou=0.70, agnostic_nms=True` + `bytetrack.yaml` with per-video state/ID reset and two-tier vehicle classes (`entity_group="vehicle"` + majority-voted `dominant_class`).
  - CLI entrypoint (`python -m src.detect_track --video data/dev/<clip>.mp4 [--save-csv ...]`).
- **`src/kinematics.py` (Layer 3 — Phase 3, `REVIEW`):**
  - `load_kinematics_config(...)`, `estimate_fps(...)`, `compute_kinematics(tracks_df, ..., frame_size=None) -> pd.DataFrame`.
  - Ground-contact proxy `(x_c, y_bottom - 0.1*h)`, uniform-grid short-gap interpolation (`<= 0.35s`) with long-gap segment splitting, edge-preserving `median_filter` + `savgol_filter` (`0.60s` motion, `1.00s` scale), perspective-free longitudinal acceleration `d(speed_norm)/dt`, dimensionless `rel_speed_drop`, and border/warmup mask (`is_border_clipped`, `accel_valid`).
  - CLI entrypoint (`python -m src.kinematics --tracks-csv outputs/<clip>_tracks.csv --video data/dev/<clip>.mp4 [--save-csv ...]`).
- **`src/roi.py` (Layer 4 — Phase 4, `REVIEW`):**
  - `load_roi_config(...)`, `load_roi_json(...)`, `detect_parked_tracks(...)`, `detect_short_tracks(...)`, `build_active_road_mask(...)`, `compute_loto_flow(...)`, `compute_roi_and_flow(...) -> tuple[pd.DataFrame, np.ndarray | None]`.
  - Zero-config trajectory + DIP morphology (`MORPH_CLOSE` + `dilate`) active road mask, parked/short-track/border filters, perspective-aware Leave-One-Track-Out spatial flow field (`expected_heading_rad`, `flow_confidence`, `flow_cos_sim`), plus optional `configs/roi/*.json` polygon override (`cv2.pointPolygonTest`).
  - CLI entrypoint (`python -m src.roi --kinematics-csv outputs/<clip>_kinematics.csv --video data/dev/<clip>.mp4 [--roi-json ...] [--save-csv ...]`).
- **`src/anomalies.py` (Layer 5A + 5B — Phases 5–6, `REVIEW`):**
  - `load_anomalies_config(...)`, `detect_wrong_way_events(...)`, `detect_sudden_decel_events(...)`, `detect_single_vehicle_anomalies(...)`, `detect_pairwise_anomalies(...)`, `detect_all_anomalies(...)`, `events_to_dataframe(...)`.
  - Emits all 4 anomaly classes (`wrong_way`, `sudden_decel`, `near_miss`, `collision`) in unified 10-field event schema (`video_id, event_type, start_sec, peak_sec, end_sec, track_ids, dominant_classes, bbox, score, details`) using TTC/CPA, fast-vehicle momentum collapse, trend-residual local OSD, localized union-bbox (`+20%` margin) `cv2.calcOpticalFlowFarneback` + `Sobel` gradient energy, detector-blind mid-road crash rescue (`blind_dip`), and spatial-temporal NMS.
  - CLI entrypoint (`python -m src.anomalies --tracks-csv outputs/<clip>_tracks.csv --video data/dev/<clip>.mp4 [--mode all|single|pairwise --save-json ... --save-csv ...]`).
- **`configs/default.yaml` (Central Config — Locked through Phase 6):**
  - Holds `detector` (`yolo26m.pt`, `imgsz: 960`, `conf: 0.20`, `iou: 0.70`, `agnostic_nms: true`, `device: "auto"`), `classes`, `tracker` (`bytetrack.yaml`), `preprocess`, `kinematics`, `roi`, and `anomalies` (`wrong_way`, `sudden_decel`, `near_miss`, `collision`, `blind_collision`, `local_dip`) blocks.
- **`experiments/phase2a_detector_benchmark.py` & `experiments/phase2b_tracker_benchmark.py` (Non-Prod Benchmarks):**
  - Phase 2A detector/NMS sweep and Phase 2B 6-tracker sweep + `agnostic_nms` / `gmc=none` / `--fair-finalists` ablations on `data/dev/`.

### Planned (`src/`)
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
