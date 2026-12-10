# AGENTS.md — SWE 417 Project-9 (Traffic Anomaly Detection)

Final pipeline & presentation repository for fixed-CCTV intersection anomaly detection (`collision`, `near_miss`, `sudden_decel`, `wrong_way`).

## Active Layout
- `src/` — Final concise pipeline + single config `src/default.yaml` (`preprocess`, `detect_track`, `kinematics`, `roi`, `local_dip`, `anomalies`, `visualizer`, `eval`)
- `data/` — Raw datasets (`dev/` for calibration, `test_25/` + `ground_truth.csv` for evaluation only)
- `outputs/` — Fully gitignored runtime outputs (`videos/`, `evaluation/`)
- `sunum_rehberi/` — Whole-team presentation guides (`00_hap_bilgiler.md`, `01_kod_haritasi.md`, `02_algoritma_anlatimi.md`, `03_hoca_soru_cevap.md`)
- `demo_dev.ipynb` & `demo_test25.ipynb` — Root interactive presentation & evaluation notebooks
- `development/` — **LEGACY ARCHIVE (DO NOT TOUCH):** Do not read, modify, or rely on anything inside `development/` unless the user explicitly asks about historical benchmarks or old scripts.

## Guardrails
- **Keep `src/` Simple & Student-Readable:** This is an introductory DIP/CV course project. Never add CLI `argparse` boilerplate, intermediate CSV/track caches, or duplicated config dicts; read all parameters from `src/default.yaml` via `load_config()`.
- **Sync Presentation Line Links:** Whenever edits shift line numbers in `src/*.py`, verify and update the `#Lxx` links in `sunum_rehberi/01_kod_haritasi.md`, `02_algoritma_anlatimi.md`, and `03_hoca_soru_cevap.md`.
- **No Data Leakage:** Never tune thresholds or logic on `data/test_25/`; `test_25` is strictly evaluation-only (`system_truth.csv` must match the exact 6-column `ground_truth.csv` schema).
- **Clean Git:** Never commit `outputs/`, `*.mp4`, or `*.pt`; always clear cell outputs before committing `.ipynb` files.
- **Portable & Verified:** Never hardcode machine-specific paths (`C:\Users\...`), never claim checks passed without running them, and never force-push or auto-resolve merge conflicts without explicit user approval.
