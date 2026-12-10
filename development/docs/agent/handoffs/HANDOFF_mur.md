# Developer Handoff — `@mur`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@mur` — other developers/agents MUST NOT edit this file.

## Current State
- **Developer:** `@mur`
- **Date:** 2026-12-05
- **Active Branch:** `feat/mur/phase2b-tracker-benchmark` *(Phases 3–6 work ready to commit & push to `origin/feat/mur/phase2b-tracker-benchmark`)*
- **Active Milestone:** Phase 6 (`6.1` `REVIEW` — unified 4-class `src/anomalies.py` + local DIP & presentation demo) → Next: DoD close (`3.1`–`6.1`) & Phase 7 (`src/eval.py`)
- **Last Completed:**
  - Calibrated & implemented Phase 6 Layer 5B (`src/anomalies.py`, `configs/default.yaml` `near_miss/collision/blind_collision/local_dip`, `experiments/phase6_pairwise_diagnostics.py`, **Karar 011**):
    - `near_miss`: perspective/border-safe TTC/CPA (`ttc <= 1.50s`, `cpa <= 0.35 bl`, `min_d <= 2.0 bl`, `v_close >= 1.0 bl/s`, `min_pre >= 0.45`) + composite evasive braking/swerve + spatial-temporal NMS (`sudden_decel` kept independent).
    - `collision`: (A) tracked pairwise contact + fast-vehicle momentum collapse + trend-residual local OSD / localized `Farnebäck Optical Flow` + `Sobel` energy; (B) `blind_dip` rescue for night/glare/low-FPS detector-blind crashes (mid-road persistent wreckage + local Farnebäck/Sobel burst + 92nd-percentile hotspot bbox).
  - Built presentation-grade 3-cell visual demo notebook (`colab-notebooks/07_phase6_all_anomalies_demo.ipynb`) with corner-bracket boxes, class/ID, live `v`/`a` telemetry, 0.45s velocity arrows, stacked badges, HUD timeline, legend, and live Farnebäck PiP.
- **Last Verification (DoD):** Visually & JSON-verified on all 6 `data/dev/` clips (`outputs/phase6_demo/dev_all_events.json`): `dev_01_normal` = `0`; `dev_02_collision` = `1` `collision` (`blind_dip` `18.97–24.27s`, `s=0.949`, `bbox=[969,138,1054,189]`) + deferred `2` `wrong_way` FP (`#28/#44`); `dev_03_nearmiss` = `1` `near_miss` (`[30,31]` `11.03–11.57s`, `s=0.611`); `dev_04_wrongway` = `2` `wrong_way` (`#2/#570`, `0` false `near_miss`); `dev_05_decel` = `1` `near_miss` (`[25,77]`) + `1` `sudden_decel` (`#77`); `dev_06_dark` = `1` `near_miss` (`[4,70]` `9.85–11.05s`, `s=0.845`) + `2` `sudden_decel` (`#70/#4`). Pending: `python smoke_test.py` to flip `3.1`–`6.1` -> `DONE`.

## Open Blockers / Coordination Needed
- Run `python smoke_test.py` (manual) to close `3.1`–`6.1` -> `DONE`; optionally revisit sparse-road `wrong_way` edge case on `dev_02_collision` (`#28/#44`) before Phase 7; require `⛔ User Approval` before touching sealed `data/test_25/`.

## Immediate Next Step
- **Task ID:** `7.1` (after closing `3.1`–`6.1` DoD & optional `dev_02` `wrong_way` check) — Design `src/eval.py` (PR-AUC, Precision/Recall/F1, FAR, Gaussian `T`/`S`, FPS + presentation video export) and await `⛔ User Approval` before single-shot run on sealed `data/test_25/`.
- **Target Scope:** `src/eval.py`, `docs/phases/phase7-eval/`
- **DoD:** `python smoke_test.py` + single-shot `data/test_25/` evaluation & error analysis report.

## Ready-to-Paste Next Session Prompt
> *"Read `AGENTS.md`, `docs/agent/00_START_HERE.md`, `docs/agent/handoffs/HANDOFF_mur.md`, and `docs/agent/04_TASK_BOARD.md`. I am `@mur`. Let's close `3.1`–`6.1` DoD (plus quick check on `dev_02` `wrong_way` `#28/#44` if needed) and design Task `7.1` (`src/eval.py` for Phase 7 sealed evaluation; short readable code, manual command execution)."*
