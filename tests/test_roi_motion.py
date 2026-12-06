"""Regression coverage for Phase 4 motion evidence and duplicate records."""

from dataclasses import replace
import unittest

from src.roi import RoiSettings, TrackObservation, run_hybrid_roi_flow


SCOPE = ("camera", "clip")
FRAME_SIZES = {SCOPE: (600, 600)}
SETTINGS = RoiSettings(min_tracks=1, min_direction_tracks=1)


def observation(
    timestamp: float,
    *,
    track_id: str = "vehicle",
    velocity: tuple[float, float] = (0.0, 0.0),
    speed: float | None = 0.0,
) -> TrackObservation:
    return TrackObservation(
        camera_id=SCOPE[0],
        video_id=SCOPE[1],
        timestamp=timestamp,
        track_id=track_id,
        ground_point_px=(250.0, 250.0),
        velocity_px_s=velocity,
        normalized_speed=speed,
    )


class RoiMotionTests(unittest.TestCase):
    def test_long_gap_breaks_inactivity_without_erasing_prior_motion(self) -> None:
        rows = [
            observation(0, velocity=(20.0, 0.0), speed=0.2),
            *(observation(time) for time in (1, 10, 11, 12, 13, 14)),
        ]
        result = run_hybrid_roi_flow(rows, FRAME_SIZES, settings=SETTINGS)
        self.assertEqual([row.inactive_seconds for row in result], [0, 1, 0, 0, 1, 2, 3])
        self.assertEqual(result[2].motion_state, "observation_gap")
        self.assertEqual(result[2].comparison_status, "observation_gap")
        self.assertIsNone(result[2].match)
        self.assertEqual(result[-1].motion_state, "stopped_after_motion")
        shorter = replace(SETTINGS, max_observation_gap_seconds=0.5)
        self.assertEqual(
            run_hybrid_roi_flow(rows[:2], FRAME_SIZES, settings=shorter)[-1].motion_state,
            "observation_gap",
        )

    def test_missing_speed_is_unavailable_and_breaks_inactivity(self) -> None:
        rows = [observation(0), observation(1), observation(2, speed=None), observation(3)]
        result = run_hybrid_roi_flow(rows, FRAME_SIZES, settings=SETTINGS)
        self.assertEqual([row.inactive_seconds for row in result], [0, 1, 0, 0])
        self.assertEqual(result[2].motion_state, "unavailable")
        self.assertEqual(result[2].comparison_status, "unavailable")
        self.assertFalse(result[2].casts_direction_vote)
        self.assertIsNone(result[2].match)
        self.assertEqual(result[3].comparison_status, "low_motion")

    def test_conflicts_are_retained_without_match_or_vote(self) -> None:
        seed = observation(0, track_id="reference", velocity=(20.0, 0.0), speed=0.2)
        moving = observation(1, velocity=(20.0, 0.0), speed=0.2)
        conflict = replace(moving, velocity_px_s=(0.0, -20.0))
        query = observation(2, track_id="query", velocity=(20.0, 0.0), speed=0.2)
        for pair in ((moving, conflict), (conflict, moving)):
            rows = [seed, *pair, query]
            result = run_hybrid_roi_flow(rows, FRAME_SIZES, settings=SETTINGS)
            self.assertEqual([row.observation for row in result], rows)
            for record in result[1:3]:
                self.assertEqual(record.reference.status, "supported")
                self.assertEqual(record.motion_state, "conflicting_observation")
                self.assertEqual(record.comparison_status, "conflicting_observation")
                self.assertIsNone(record.match)
                self.assertFalse(record.casts_direction_vote)
            self.assertEqual(result[-1].reference.track_count, 1)

    def test_identical_duplicates_mark_only_the_actual_histogram_vote(self) -> None:
        first = observation(0, velocity=(20.0, 0.0), speed=0.2)
        duplicate = replace(first)
        later = observation(1, velocity=(0.0, -20.0), speed=0.2)
        query = observation(2, track_id="query", velocity=(20.0, 0.0), speed=0.2)
        result = run_hybrid_roi_flow([first, duplicate, later, query], FRAME_SIZES, settings=SETTINGS)
        self.assertIs(result[0].observation, first)
        self.assertIs(result[1].observation, duplicate)
        self.assertEqual([row.casts_direction_vote for row in result[:2]], [True, False])
        self.assertEqual(result[-1].reference.track_count, 1)
        self.assertEqual(result[-1].reference.bin_ratios[0], 0.5)
        self.assertEqual(result[-1].reference.bin_ratios[6], 0.5)
