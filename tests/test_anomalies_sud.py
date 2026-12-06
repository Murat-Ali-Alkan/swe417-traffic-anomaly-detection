"""Production-rule tests and regression against the Phase 5 notebook scenarios."""

from __future__ import annotations

import ast
import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

from src import anomalies_sud as anomalies
from src.roi import TrackObservation, run_hybrid_roi_flow


def observation(timestamp: float, *, track: int = 1, speed: float | None = 1.0) -> TrackObservation:
    return TrackObservation(
        camera_id="camera", video_id="clip", timestamp=timestamp, track_id=track,
        ground_point_px=(250.0, 250.0), velocity_px_s=(1.0, 0.0), normalized_speed=speed,
    )


def reversed_track():
    history = [observation(0.0, track=track) for track in (2, 3, 4)]
    probes = [
        replace(observation(frame / 30), ground_point_px=(250.0 - 3 * frame, 250.0),
                velocity_px_s=(-1.0, 0.0))
        for frame in range(1, 11)
    ]
    results = run_hybrid_roi_flow(history + probes, {("camera", "clip"): (600, 600)})
    return list(enumerate(results[len(history):], start=1))


class WrongWayTests(unittest.TestCase):
    def test_integrated_rule_uses_roi_match_and_frame_indices(self) -> None:
        frames = reversed_track()
        key = anomalies.observation_key(frames[0][1].observation)
        sizes = {(key, frame): (40.0, 40.0) for frame, _ in frames}
        decisions = anomalies.evaluate_wrong_way(frames, sizes)[key]
        self.assertEqual(decisions[-1].conditions, (True, True, True, True))
        self.assertEqual(decisions[-1].event_type, "wrong_way")
        self.assertAlmostEqual(decisions[-1].timestamp, 10 / 30)
        self.assertTrue(all(row.event_type is None for row in decisions[:-1]))
        self.assertIsNone(anomalies.evaluate_wrong_way(frames, {})[key][-1].anomaly)
        self.assertIsNone(anomalies.evaluate_wrong_way(frames[:4] + frames[5:], sizes)[key][-1].anomaly)

    def test_wrong_way_repeats_and_conflicts(self) -> None:
        frames = reversed_track()
        key = anomalies.observation_key(frames[0][1].observation)
        sizes = {(key, frame): (40.0, 40.0) for frame, _ in frames}
        frame, result = frames[-1]
        original = anomalies.evaluate_wrong_way(frames, sizes)
        self.assertEqual(anomalies.evaluate_wrong_way(frames + [frames[-1]], sizes), original)
        conflict = replace(result, observation=replace(result.observation, timestamp=0.5))
        for batch in (frames + [(frame, conflict)], [(frame, conflict)] + frames):
            row = anomalies.evaluate_wrong_way(batch, sizes)[key][-1]
            self.assertEqual(row.conditions, (None, None, True, None))
            self.assertIsNone(row.anomaly)

    def test_invalid_timestamp_cannot_advance_an_existing_track(self) -> None:
        frames = reversed_track()
        frame, last = frames[-1]
        repeated_time = replace(last, observation=replace(last.observation, timestamp=9 / 30))
        decisions = anomalies.evaluate_persistence(frames[:-1] + [(frame, repeated_time)], k=5)
        self.assertEqual(decisions[-1][2:], (None, 0, False))

    def test_phase4_gap_resets_wrong_way_windows(self) -> None:
        frames = reversed_track()
        frame, last = frames[-1]
        gap = replace(last, comparison_status="observation_gap", match=None)
        key = anomalies.observation_key(last.observation)
        sizes = {(key, frame): (40.0, 40.0) for frame, _ in frames}
        row = anomalies.evaluate_wrong_way(frames[:-1] + [(frame, gap)], sizes)[key][-1]
        self.assertEqual(row.conditions, (None, None, None, None))


class DecelerationTests(unittest.TestCase):
    def test_strict_boundaries(self) -> None:
        self.assertIs(anomalies.evaluate_initial_motion(0.5), False)
        self.assertIs(anomalies.evaluate_longitudinal_acceleration(-2.0), False)
        baseline, terminal = observation(0.0, speed=1.25), observation(0.5, speed=0.75)
        row = anomalies.evaluate_relative_speed_drop([baseline, terminal])[anomalies.observation_key(baseline)][-1]
        self.assertEqual(row.ratio, 0.40)
        self.assertIs(row.passed, False)

    def test_same_baseline_at_multiple_sampling_rates(self) -> None:
        for fps in (10, 20, 60):
            with self.subTest(fps=fps):
                times = [index / fps for index in range(fps // 2 + 1)]
                # Samples later than the window start are below the initial-motion threshold.
                samples = [anomalies.DecelerationSample(
                    observation(time, speed=1.25 if index == 0 else 0.25),
                    -3.0 if index == len(times) - 1 else 0.0,
                ) for index, time in enumerate(times)]
                key = anomalies.observation_key(samples[0].observation)
                rows = anomalies.evaluate_sudden_deceleration(samples)[key]
                self.assertTrue(all(row.anomaly is None for row in rows[:-1]))
                self.assertEqual(rows[-1].event_type, "sudden_decel")
                self.assertEqual(rows[-1].timestamp, 0.5)

    def test_conflicting_and_invalid_speed_samples_remain_unknown(self) -> None:
        start, end = observation(0.0), observation(0.5, speed=0.3)
        key = anomalies.observation_key(start)
        drop = anomalies.evaluate_relative_speed_drop([start, end, replace(end, normalized_speed=0.9)])[key]
        self.assertEqual(len(drop), 2)
        self.assertIsNone(drop[-1].passed)
        invalid = anomalies.DecelerationSample(replace(end, timestamp=math.nan), -3.0)
        row = anomalies.evaluate_sudden_deceleration([invalid])[key][0]
        self.assertIsNone(row.anomaly)
        self.assertEqual(row.conditions, (None, None, None))


class NotebookRegressionTests(unittest.TestCase):
    def test_notebook_runs_existing_assertions_with_production_rules(self) -> None:
        path = Path(__file__).resolve().parents[1] / "colab-notebooks" / "phase5_anomalies_sud.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        scope = {"__name__": "__main__"}
        algorithms = (
            "wrong_way_candidate", "evaluate_persistence", "evaluate_majority", "evaluate_displacement",
            "evaluate_wrong_way", "evaluate_initial_motion", "evaluate_longitudinal_acceleration",
            "evaluate_relative_speed_drop", "evaluate_sudden_deceleration",
        )
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code" or cell["id"].startswith("plot-"):
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name in algorithms
                                 for node in ast.walk(tree)))
            exec(compile(tree, cell["id"], "exec"), scope)
        for name in algorithms:
            self.assertIs(scope[name], getattr(anomalies, name))
        self.assertEqual(len(scope["expected_counts"]), 7)
        self.assertEqual(len(scope["expected_conditions"]), 15)
        self.assertEqual(len(scope["deceleration_examples"]), 12)


if __name__ == "__main__":
    unittest.main()
