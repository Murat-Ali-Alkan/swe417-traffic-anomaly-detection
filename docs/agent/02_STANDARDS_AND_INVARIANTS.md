# Coding Standards, Team Rules & Project Invariants (Red Lines)

> Single source of truth for non-negotiable system constraints, multi-developer Git hygiene, coding standards, and Definition of Done (DoD).

## 1. Project Invariants (NEVER BREAK)
1. **Zero Data Leakage (`data/test_25/` is SEALED):** NEVER use `data/test_25/` for threshold calibration, model/tracker selection, debugging, or demos. All experiments and tuning MUST run strictly on `data/dev/` (6 clips, 0 overlap with `test_25`). `data/test_25/` is evaluated once in Phase 7 after explicit user approval.
2. **Hardware-Agnostic Execution (`device: "auto"`):** Every module and script MUST run without requiring an NVIDIA GPU (`cuda` FP16 → `mps` FP32 → `cpu` FP32). Never hardcode `cuda` or leave `half=True` enabled on CPU/MPS.
3. **Strict Folder Hygiene:**
   - `src/` — Verified, final production pipeline modules ONLY.
   - `experiments/` — Local `.py` benchmarks, comparisons, and parameter sweeps.
   - `colab-notebooks/` — Interactive visual demo / Colab `.ipynb` notebooks only.
4. **Notebook Output Hygiene (`Clear All Outputs`):** ALWAYS run **Clear All Outputs** on every modified `.ipynb` notebook before committing or pushing so embedded plots/frames never bloat Git history.
5. **Runtime Deduplication Without Video Destruction:** Never rewrite or shorten original `.mp4` files to remove frozen frames. Always read videos through `src/preprocess.py` (`iter_clean_frames`, `duplicate_diff_thresh: 0.02`) and propagate real `dt`.
6. **Two-Tier Vehicle Class Contract & Standard NMS:** Keep motorized vehicle scope `[2, 3, 5, 7]` (`car, motorcycle, bus, truck`), grouped under `entity_group = "vehicle"` with majority-voted `dominant_class`. Do NOT enable `nms=False` (`end2end=True`) on YOLO26 (causes duplicate box explosion on overlaps); use `nms=None, iou=0.70` (plus `agnostic_nms=True` under Phase 2B validation).
7. **Preserve Stopped Accident Tracks:** Never apply full entry-to-exit ROI trajectory cropping that deletes tracks stopping inside the intersection (crashed vehicles stop mid-intersection).
8. **Video Selection Floor (if adding/replacing clips):** Fixed CCTV camera only (no dashcam/handheld), continuous single angle (no montages/slow-mo replays), `>= 512x512` resolution, `>= 15.0s` duration, and `0` overlap between `data/dev/` and `data/test_25/`.

## 2. Multi-Developer & Git Safety Rules
- **Portable paths only:** Never hardcode machine-specific absolute paths (`C:\Users\...`, `/Users/...`) in code, configs, notebooks, or docs. Always resolve paths relative to repo root (`Proje/Codes/`).
- **Feature branches for shared files:** For edits touching shared production/config/docs files (`src/`, `configs/`, `docs/`), create short-lived branches (`feat/<handle>/<slug>` or `fix/<handle>/<slug>`) and merge via PR/review. Warn the user before touching any file listed in another developer's `IN_PROGRESS` `Scope`. Never duplicate shared `src/` modules with developer suffixes.
- **Conflict-prone non-production sandboxes:** Under `colab-notebooks/` and `experiments/`, developers may use optional `_<handle>` suffixes (e.g., `phase2b_tracker_mur.py`) or `_<handle>/` + `_shared/` subfolders to avoid JSON/script merge conflicts.
- **Zero-conflict handoffs:** Write session handoffs ONLY to `docs/agent/handoffs/HANDOFF_<handle>.md`. Never edit another teammate's handoff file.
- **Conflict safety:** NEVER silently auto-resolve a Git merge conflict. Summarize both sides clearly and edit only after explicit user approval.
- **Dependency & artifact hygiene:** Keep `requirements.txt` synced when adding packages; keep `.agent-me`, `local-notes/`, `*.mp4`, `*.pt`, and `outputs/*` gitignored.
- **Epistemic rigor:** Distinguish measured `data/dev/` results from untested hypotheses or planned work; never claim unverified test results.

## 3. Coding Standards
- **Python 3.12 Style:** Use `from __future__ import annotations`, explicit type annotations, `pathlib.Path`, and clean UTF-8 I/O.
- **Centralized Parameters:** Store tunable thresholds and model/tracker settings in `configs/default.yaml` (with safe fallback defaults in loaders) rather than hardcoding magic numbers across scripts.
- **Naming:** `snake_case` for modules, functions, variables; `UPPER_SNAKE_CASE` for module constants; descriptive CLI flags via `argparse`.

## 4. Definition of Done (DoD)
Before marking any task `DONE` in `docs/agent/04_TASK_BOARD.md`:
1. Run `python smoke_test.py` *(or `python smoke_test.py --device cpu` on CPU-only machines)* and confirm `FAZ 0 SMOKE TEST BASARILI`.
2. Run the phase-appropriate check on `data/dev/` (e.g., `python -m src.preprocess --dir data/dev --check-duplicates` for Layer 0, or the target benchmark/module script) with **0 errors**.
3. Confirm **0 leakage** into `data/test_25/`, **Clear All Outputs** on any edited `.ipynb`, **0 hardcoded absolute paths**, and no unintended edits to teammate-locked files.
