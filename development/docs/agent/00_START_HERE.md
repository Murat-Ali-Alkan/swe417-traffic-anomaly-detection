# Agent Router — SWE 417 Project-9 (Traffic Anomaly Detection)

> **Rule:** Keep **≤ 85 lines**. Router and team roster only — NEVER store completed phase history here (`docs/agent/archive/` holds history).

## 1. Project Snapshot
- **Project:** Fixed-CCTV intersection traffic anomaly detection (`collision`, `near_miss`, `wrong_way`, `sudden_decel`) — SWE 417 Digital Image Processing, Project-9.
- **Stack:** Python 3.12 (`dip-project` Conda), PyTorch (`device: "auto"`), Ultralytics YOLO26 + ByteTrack/TrackTrack/BoT-SORT, OpenCV, NumPy, SciPy, scikit-learn, supervision.
- **Repo Root:** `.` *(always resolve paths relative to repo root; never hardcode machine paths)*
- **Current Milestone:** Phase 6 — Unified 4-Class Anomaly Engine & Local DIP (`src/anomalies.py` `REVIEW`) *(Next: DoD close & Phase 7 Sealed Eval)*
- **Primary Verification (DoD):** `python smoke_test.py` and `python -m src.preprocess --dir data/dev --check-duplicates`
- **Multi-Agent Dispatch (`work_orders/`):** `DISABLED`
- **Non-Production Sandbox Convention:** Optional `_<handle>` suffix or `_<handle>/` + `_shared/` under `colab-notebooks/` and `experiments/` only.

## 2. Registered Developer Roster
| Handle | Role / Focus | Personal Handoff File |
|---|---|---|
| `@mur` | Team member (Murat Ali) | `docs/agent/handoffs/HANDOFF_mur.md` |
| `@cey` | Team member | `docs/agent/handoffs/HANDOFF_cey.md` |
| `@sud` | Team member | `docs/agent/handoffs/HANDOFF_sud.md` |

## 3. On-Demand Read Map
| Order | File | When to Read |
|---:|---|---|
| 1 | `docs/agent/handoffs/HANDOFF_<handle>.md` | **Every session** — active developer's state & next step |
| 2 | `docs/agent/04_TASK_BOARD.md` | **Every session** — shared roadmap, active `Owner`/`Branch`/`Scope` locks |
| 3 | `docs/agent/02_STANDARDS_AND_INVARIANTS.md` | **Every code session** — standards, Red Lines (Data Leakage!), Git rules, DoD |
| 4 | `docs/agent/01_ARCHITECTURE.md` | **Structural/module changes** — directory map, layer interfaces, schemas |
| 5 | `docs/agent/03_TOOLING_AND_WORKFLOW.md` | **Env/CLI/Git tasks** — Conda, GPU/CPU commands, data scripts, workflow |
| — | `docs/tools-and-reasons.md` | **Research/report rationale** — 4-paper comparative literature analysis |
| — | `docs/phases/phase1-preprocess/` | **Layer 0 work** — `design.md`, `code-walkthrough.md`, `report.md` |
| — | `docs/phases/phase2-detect-track/` | **Phase 2 work** — `design.md`, `benchmark-report.md` |
| — | `docs/dataset/test_25_ground_truth.md` | **Phase 7 ONLY** — sealed 25 test videos GT table (DO NOT use for tuning) |
| — | `docs/accident-metric-design-notes.md` | **Phase 7 metric design** — Gaussian temporal/spatial metric notes |
| — | `docs/notebooks/` | **Demo notebook work** — visual guides for the demo `.ipynb` notebooks |
| — | `docs/midterm-presentation-summary.md`, `docs/team-onboarding.md`, `docs/paper-reading-guide.md` | **Presentation/onboarding only** — human-facing references |
| — | `docs/agent/plans/*.md` | **Only when executing that specific plan** |
| — | `docs/agent/archive/*.md` | **Never auto-read** — search (`grep`) only when history is needed |

## 4. Multi-Developer Coordination Protocol
1. **Identify active developer first:** Read local `.agent-me` (`mur`, `cey`, or `sud`) or ask before writing.
2. **Claim before editing:** Set `Owner: @<handle>`, `Branch`, `Scope`, and `Status: IN_PROGRESS` in `04_TASK_BOARD.md`.
3. **Different files vs. same file:** Respect active `Scope` locks. On shared files (`src/`, `configs/`, `docs/`), use a feature branch (`feat/<handle>/<slug>`) + PR and warn the user if another developer holds an active lock on it.
4. **Minimal edits on shared SSOT:** Pull latest `main` before editing shared docs; patch minimally instead of rewriting whole files.
5. **Hard stops & conflicts:** Respect `⛔ User Approval` gates and NEVER auto-resolve Git merge conflicts without explicit user approval.
