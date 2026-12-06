# Developer Handoff — `@sud`

> **Rule:** Keep **≤ 50 lines**. Owned exclusively by `@sud` — other developers/agents MUST NOT edit this file.

## Current State

- **Date:** 2026-12-06
- **Active branch:** `feat/sud/phase4-roi`
- **Phase 4:** `src/roi.py`, `configs/roi/`, and `colab-notebooks/phase4_roi_sud.ipynb` cover manual and automatic ROI, causal track-weighted direction references, and motion states. Road polygons and conflict polygons have separate membership semantics.
- **Phase 5:** `src/anomalies_sud.py` is an independent alternative implementation of Wrong-Way Driving and Sudden Deceleration. The 10-section `colab-notebooks/phase5_anomalies_sud.ipynb` imports the same rules used by the module.
- **Push preparation:** Code and Markdown were preserved when clearing both notebooks' outputs and execution counts. Package the two modules, two notebooks, two ROI JSON files, three test files, and this handoff. Leave the existing local task-board edits out of this commit.

## Verification

- `dip-project`: 8 Phase 4 and 8 Phase 5 unit and regression tests passed.
- Phase 5 notebook: all 10 sections executed during the previous verification. All 9 figures rendered and both integrated decision histories matched direct module calls on the same synthetic inputs.
- `python smoke_test.py --device cpu`: `FAZ 0 SMOKE TEST BASARILI` with synthetic YOLO26s CPU/FP32 inference.

## Pending Work and Limitations

- Phase 3 integration is pending. Phase 5 uses the temporary `TrackObservation` and `RoiResult` contracts. Callers supply source frame indices, box dimensions, and time-aligned normalized longitudinal acceleration where required.
- End-to-end real-video validation for this branch is pending. Phase 4 tests cover ROI geometry and synthetic flow/motion behavior. Phase 5 thresholds, false alarms, and detection timing have not been validated on real clips.
- Wrong-way frame thresholds depend on FPS. Sudden Deceleration uses elapsed timestamps and experimental gap/baseline tolerances.
