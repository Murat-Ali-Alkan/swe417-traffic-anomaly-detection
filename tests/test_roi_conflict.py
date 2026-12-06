"""Tests for independent road and intersection conflict membership."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.roi import TrackObservation, load_manual_roi, run_hybrid_roi_flow


ROI_DIR = Path(__file__).resolve().parents[1] / "configs" / "roi"


def observation(video, track_id, point, timestamp=0.0):
    return TrackObservation(
        camera_id="camera", video_id=video, timestamp=timestamp, track_id=track_id,
        ground_point_px=point, velocity_px_s=(20.0, 0.0), normalized_speed=0.2,
    )


class ConflictZoneTests(unittest.TestCase):
    def test_dev_intersection_membership_and_boundary(self):
        video = "dev_03_nearmiss"
        scope = ("camera", video)
        size = (1920, 1080)
        manual = load_manual_roi(ROI_DIR / f"{video}.json", size)
        self.assertEqual([(r.name, r.region_type) for r in manual.regions],
                         [("visible_road", "road"), ("junction_overlap", "conflict")])
        points = [(970, 510), (1190, 390), (400, 765), (300, 520), None, (1920, 500)]
        rows = [observation(video, index, point) for index, point in enumerate(points)]
        results = run_hybrid_roi_flow(rows, {scope: size}, manual_rois={scope: manual})
        self.assertEqual([r.conflict_membership for r in results], [True, True, False, False, None, None])
        self.assertEqual([r.roi_state for r in results],
                         ["inside", "inside", "inside", "outside", "invalid_point", "out_of_frame"])
        self.assertEqual([r.observation for r in results], rows)

    def test_conflict_polygon_does_not_expand_the_road_or_cast_road_votes(self):
        size = (101, 101)
        scope = ("camera", "sample")
        data = {
            "video_id": "sample",
            "coordinate_system": "normalized_pixel_centers",
            "reference_width": 101,
            "reference_height": 101,
            "polygons": {
                "road": [[0, 0], [.4, 0], [.4, .4], [0, .4]],
                "zone": [[.6, .6], [1, .6], [1, 1], [.6, 1]],
            },
            "region_types": {"road": "road", "zone": "conflict"},
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            manual = load_manual_roi(path, size)
        rows = [observation("sample", "a", (75, 75)), observation("sample", "b", (75, 75), 1)]
        results = run_hybrid_roi_flow(rows, {scope: size}, manual_rois={scope: manual})
        for result in results:
            self.assertEqual(result.roi_state, "outside")
            self.assertIs(result.conflict_membership, True)
            self.assertFalse(result.casts_direction_vote)
            self.assertEqual(result.reference.track_count, 0)

    def test_legacy_json_keeps_named_road_contours(self):
        video = "dev_01_normal"
        scope = ("camera", video)
        size = (1920, 1080)
        manual = load_manual_roi(ROI_DIR / f"{video}.json", size)
        self.assertEqual([(r.name, r.region_type) for r in manual.regions],
                         [("left", "road"), ("right", "road")])
        rows = [observation(video, "road", (565, 285)), observation(video, "median", (577, 285))]
        results = run_hybrid_roi_flow(rows, {scope: size}, manual_rois={scope: manual})
        self.assertEqual([r.roi_state for r in results], ["inside", "outside"])
        self.assertEqual([r.conflict_membership for r in results], [None, None])

    def test_missing_manual_json_preserves_automatic_roi_and_fallback(self):
        video = "unconfigured"
        scope = ("camera", video)
        rows = [observation(video, str(track), (75, 75)) for track in range(3)]
        rows.append(observation(video, "query", (75, 75), 1))
        results = run_hybrid_roi_flow(rows, {scope: (101, 101)})
        self.assertEqual([r.roi_source for r in results], ["full_frame"] * 3 + ["automatic"])
        self.assertEqual(results[-1].reference.directions_deg, (0.0,))
        self.assertEqual([r.conflict_membership for r in results], [None] * len(rows))
