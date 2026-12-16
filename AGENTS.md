# AGENTS.md — SWE 417 Project-9 (Traffic Anomaly Detection)

Final pipeline & presentation repository for fixed-CCTV intersection anomaly detection (`collision`, `near_miss`, `sudden_decel`, `wrong_way`).

## Active Team Sprint — 3 Parallel Tasks (Read First!)
When a teammate starts a session, **every teammate starts with Task 1 (Learning Coach) first** so they genuinely understand `src/` before writing new code. Identify which task they are working on, **read that task's file immediately**, and stay **strictly inside its Allowed Scope** so parallel branches have zero conflicts:

1. **Task 1 — Prerequisite / Whole Team (Learn Codebase & Defense Prep):** Follow `sunum_rehberi/04_ogrenme_kocu_agent.md` *(3-mode interactive coach; all hands-on practice goes ONLY in gitignored `local-deneme/` using `data/dev/`; never edit `src/` — complete Mod 1 or Mod 2 before jumping to Task 2/3)*.
2. **Task 2 — Teammate A (`v2` Improvement & Expanded `data/dev/`):** Follow `V2_IMPROVEMENT_TASK.md` *(Allowed: `src/anomalies.py`, `src/local_dip.py`, `src/default.yaml`, `demo_dev.ipynb`, `data/dev/ground_truth.csv`, `data/dev/sources.csv`, `sunum_rehberi/05_v2_iyilestirmeler_ve_kurallar.md` — NEVER touch Task 3 files or `data/test_25/`)*.
3. **Task 3 — Teammate B (3 Literature Baselines Comparison):** Follow `BASELINE_TASK.md` *(Allowed: `src/baselines.py`, `src/eval.py`, `demo_test25.ipynb` — NEVER touch Task 2 core anomaly files; runs 3 baselines independently until final post-merge `v2 + baselines` evaluation)*.

## Active Layout
- `src/` — Final concise pipeline + YAML config profiles `src/default.yaml` (v2.1 default) and `src/v1.yaml` (exact v1.0 profile) (`preprocess`, `detect_track`, `kinematics`, `roi`, `local_dip`, `anomalies`, `visualizer`, `baselines`, `baseline_viz`, `eval`)
- `data/` — Raw datasets (`dev/` for calibration, `test_25/` + `ground_truth.csv` for evaluation only)
- `outputs/` — Fully gitignored runtime outputs (`videos/`, `evaluation/`)
- `sunum_rehberi/` — Whole-team presentation guides (`00_hap_bilgiler.md` .. `04_ogrenme_kocu_agent.md`, plus `05_v2_iyilestirmeler_ve_kurallar.md` delivered by Task 2)
- `V2_IMPROVEMENT_TASK.md` & `BASELINE_TASK.md` — Active parallel teammate Work Orders (delete once merged to `main`)
- `demo_dev.ipynb`, `demo_baselines.ipynb` & `demo_test25.ipynb` — Root interactive presentation & evaluation notebooks (support `PROFIL = "v2" | "v1"` without overwriting outputs)
- `development/` — **LEGACY ARCHIVE (DO NOT TOUCH):** Do not read, modify, or rely on anything inside `development/` unless the user explicitly asks about historical benchmarks or old scripts *(exception: URL-ID dedup check for Task 2)*.

## Guardrails
- **Keep `src/` Simple & Student-Readable:** This is an introductory DIP/CV course project. Never add CLI `argparse` boilerplate, intermediate CSV/track caches, or duplicated config dicts; read all parameters from YAML (`src/default.yaml` or `src/v1.yaml`) via `load_config()`.
- **Sync Presentation Line Links:** Whenever edits shift line numbers in `src/*.py`, verify and update the `#Lxx` links in `sunum_rehberi/*.md`.
- **No Data Leakage:** Never open, inspect, or tune thresholds/logic on `data/test_25/`; `test_25` is strictly evaluation-only (`system_truth.csv` must match the exact 6-column `ground_truth.csv` schema).
- **Clean Git:** Never commit `outputs/`, `local-deneme/`, `*.mp4`, or `*.pt`; always clear cell outputs before committing `.ipynb` files.
- **Portable & Verified:** Never hardcode machine-specific paths (`C:\Users\...`), never claim checks passed without running them, and never force-push or auto-resolve merge conflicts without explicit user approval.
