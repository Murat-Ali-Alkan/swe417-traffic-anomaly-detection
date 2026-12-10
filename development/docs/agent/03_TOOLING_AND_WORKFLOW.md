# Tooling, Environment & Team Workflows

> Contradiction-free reference for Python environment setup, cross-platform commands, dataset scripts, and Git collaboration across `@mur`, `@cey`, and `@sud`.

## 1. Environment & Hardware Support
- **Python Runtime:** Isolated Conda environment `dip-project` (`Python 3.12`, `PYTHONNOUSERSITE=1` on Windows to block global site-packages leakage).
- **Compute Policy (`device: "auto"`):**
  - NVIDIA GPU (e.g., RTX 3050 Ti 4 GB VRAM) → `cuda` + FP16 (`half=True`).
  - Apple Silicon → `mps` + FP32 (`half=False`).
  - CPU-only machine → `cpu` + FP32 (`half=False`); optionally switch `configs/default.yaml` temporarily to `yolo26n.pt` for quick CPU prototyping (never commit temporary CPU-only downgrades).
- **Cloud Backup (Optional):** Google Colab T4/A100 for heavy batch inference in Phase 7 or Plan B fine-tuning on *external* datasets only (never train on `data/test_25/`).
- **External MCP Servers:** None required for core repository workflows.

## 2. Standard Cross-Platform Commands
Run all commands from repo root (`Proje/Codes/`) with `dip-project` activated:

- **Create Isolated Env (One-Time):**
  ```bash
  conda create -n dip-project python=3.12 -y
  conda activate dip-project
  conda env config vars set PYTHONNOUSERSITE=1
  ```
- **Install PyTorch + FFmpeg + Dependencies:**
  - NVIDIA CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
  - CPU / macOS: `pip install torch torchvision`
  - Common: `conda install -c conda-forge ffmpeg -y && pip install -r requirements.txt`
- **Verify Environment (DoD Smoke Test):**
  - Auto device: `python smoke_test.py`
  - Force CPU check: `python smoke_test.py --device cpu`
- **Download Datasets (Videos are Gitignored):**
  - Dev set (6 clips → `data/dev/`): `python download_dev_videos.py`
  - Sealed test set (25 clips → `data/test_25/`, Phase 7 only): `python download_test25_videos.py`
- **Layer 0 Preprocess Audit (`data/dev/`):**
  - `python -m src.preprocess --dir data/dev --check-duplicates`
- **Phase 2A & 2B Benchmarks (`data/dev/`):**
  - `python experiments/phase2a_detector_benchmark.py`
  - `python experiments/phase2b_tracker_benchmark.py` *(or `--fair-finalists`)*
- **Layer 1–2 Detect & Track (`data/dev/`):**
  - `python -m src.detect_track --video data/dev/dev_04_wrongway.mp4 --save-csv outputs/dev_04_tracks.csv`
- **Layer 3 Kinematics (`data/dev/`):**
  - `python -m src.kinematics --tracks-csv outputs/dev_04_tracks.csv --save-csv outputs/dev_04_kinematics.csv`

## 3. Multi-Developer Git & Docs Workflow
1. **First-time local setup:** Create a 1-line gitignored `.agent-me` file in repo root containing your handle (`mur`, `cey`, or `sud`). Put personal scratch notes in gitignored `local-notes/`.
2. **Start of session:** `git pull origin main` → run `!teamdocs-sync` to review teammates' recent commits, active `Scope` locks, and new decisions.
3. **Feature work:** Create `feat/<handle>/<slug>` (or `fix/<handle>/<slug>`), claim your row in `docs/agent/04_TASK_BOARD.md`, and keep experimental `.ipynb`/`.py` drafts isolated with `_<handle>` or `_<handle>/` when helpful.
4. **Before commit/PR:** Run DoD verification, run **Clear All Outputs** on modified `.ipynb` files, run `!teamdocs-handoff` to update ONLY `docs/agent/handoffs/HANDOFF_<handle>.md` and your own task rows, then open a PR to `main`.
