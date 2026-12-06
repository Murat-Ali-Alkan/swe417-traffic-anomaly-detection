"""Phase 4 hybrid ROI and causal, track-weighted direction references.

`TrackObservation` is a temporary Phase 3 adapter contract. Supply positions
and velocities in the same image axes and a bbox-scale-normalized speed.
The caller must ensure each value was available at its stated timestamp.
Centered smoothing or interpolation using a later frame violates this
condition unless the caller accounts for its availability delay. Phase 4
orders observations by timestamp and cannot detect upstream lookahead.

Experimental thresholds and timestamp batching mirror the notebook.
Direction comparison is an input to Phase 5, which owns event decisions.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

type Point = tuple[float, float]
type Cell = tuple[int, int]
type FrameSize = tuple[int, int]
type TrackId = int | str
type Scope = tuple[str, str]
type RegionType = Literal["road", "conflict"]
type RoiState = Literal["inside", "outside", "active", "unknown", "out_of_frame", "invalid_point"]
type RoiSource = Literal["manual", "automatic", "full_frame", "none"]
type MotionState = Literal[
    "unavailable", "observation_gap", "conflicting_observation",
    "moving", "brief_low_motion", "parked_candidate", "stopped_after_motion",
]
type ComparisonStatus = Literal[
    "ok", "unknown_reference", "low_motion", "unavailable",
    "observation_gap", "conflicting_observation", "outside_roi", "invalid_input",
]


@dataclass(frozen=True, slots=True)
class RoiSettings:
    """Experimental Phase 4 thresholds, overridable per run."""

    grid_size: int = 6
    bin_count: int = 8
    min_active_tracks: int = 2
    min_tracks: int = 3
    min_direction_tracks: int = 2
    min_direction_ratio: float = 0.30
    min_normalized_speed: float = 0.10
    min_inactive_seconds: float = 3.0
    max_observation_gap_seconds: float = 2.0

    def __post_init__(self) -> None:
        """Validate thresholds before any observation is processed."""
        for name in ("grid_size", "bin_count", "min_active_tracks", "min_tracks", "min_direction_tracks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < self.min_direction_ratio <= 1:
            raise ValueError("min_direction_ratio must be in (0, 1]")
        for name in ("min_normalized_speed", "min_inactive_seconds", "max_observation_gap_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackObservation:
    """Temporary Phase 3 input, with explicit camera/video scope.

    Coordinates and velocity use image axes (X right, Y down). Velocity is
    in pixels/s and normalized_speed is in bbox scales/s. None means the
    measurement is unavailable. Track IDs are local to a camera/video pair.
    """

    camera_id: str
    video_id: str
    timestamp: float
    track_id: TrackId
    ground_point_px: Point | None
    velocity_px_s: Point | None
    normalized_speed: float | None


@dataclass(frozen=True, slots=True)
class RoiPolygon:
    """Named, typed polygon projected onto the target frame size."""

    name: str
    region_type: RegionType
    contour: NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class ManualRoi:
    """Manual regions. The legacy contours field contains only road contours."""

    video_id: str
    frame_size: FrameSize
    contours: tuple[NDArray[np.int32], ...]
    regions: tuple[RoiPolygon, ...] = ()


@dataclass(frozen=True, slots=True)
class DirectionReference:
    """Cell direction histogram after excluding the queried track."""

    track_count: int
    bin_support: tuple[int, ...]
    bin_ratios: tuple[float, ...]
    directions_deg: tuple[float, ...]

    @property
    def status(self) -> Literal["supported", "unknown"]:
        """Report whether at least one direction passed all thresholds."""
        return "supported" if self.directions_deg else "unknown"


@dataclass(frozen=True, slots=True)
class DirectionMatch:
    """Closest supported direction and its comparison metrics."""

    direction_deg: float
    cosine_similarity: float
    angular_difference_deg: float


@dataclass(frozen=True, slots=True)
class RoiResult:
    """Phase 5 inputs, with the original observation preserved."""

    observation: TrackObservation
    grid_cell: Cell | None
    roi_state: RoiState
    roi_source: RoiSource
    roi_track_count: int
    motion_state: MotionState
    inactive_seconds: float
    casts_direction_vote: bool
    reference: DirectionReference
    comparison_status: ComparisonStatus
    match: DirectionMatch | None
    conflict_membership: bool | None = None


def _scalar(value: object) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _point(value: Point | None) -> Point | None:
    if isinstance(value, np.ndarray) and value.shape != (2,):
        return None
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2:
        return None
    x, y = map(_scalar, value)
    return (x, y) if x is not None and y is not None else None


def _validate_frame_size(frame_size: FrameSize) -> None:
    if len(frame_size) != 2 or any(type(size) is not int or not 2 <= size <= 2**31 for size in frame_size):
        raise ValueError("frame_size must contain width and height in the range [2, 2**31]")


def load_manual_roi(path: str | Path, frame_size: FrameSize) -> ManualRoi:
    """Read a normalized JSON ROI for a caller-confirmed camera and crop.

    Resolution can change with the same crop. Camera or crop changes require
    a different configuration. Missing or malformed explicit files raise an
    error. Omit a scope's manual ROI to enable fallback.
    """
    _validate_frame_size(frame_size)
    path = Path(path)
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict) or data.get("coordinate_system") != "normalized_pixel_centers":
        raise ValueError(f"{path}: expected normalized_pixel_centers JSON")
    video_id = data.get("video_id")
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError(f"{path}: video_id is required")
    _validate_frame_size((data.get("reference_width"), data.get("reference_height")))
    polygons = data.get("polygons")
    if not isinstance(polygons, dict) or not polygons:
        raise ValueError(f"{path}: at least one named polygon is required")
    region_types = data.get("region_types", dict.fromkeys(polygons, "road"))
    if not isinstance(region_types, dict) or region_types.keys() != polygons.keys() or any(
        kind not in ("road", "conflict") for kind in region_types.values()
    ):
        raise ValueError(f"{path}: each polygon must have a matching road or conflict type")

    width, height = frame_size
    regions = []
    for name, vertices in polygons.items():
        if not isinstance(vertices, list) or len(vertices) < 3:
            raise ValueError(f"{path}: polygon {name!r} requires at least three vertices")
        points = [_point(vertex) for vertex in vertices]
        if any(point is None or any(not 0 <= axis <= 1 for axis in point) for point in points):
            raise ValueError(f"{path}: polygon {name!r} coordinates must be in [0, 1]")
        contour = np.rint(np.asarray(points) * [width - 1, height - 1]).astype(np.int32)
        if len(np.unique(contour, axis=0)) < 3 or cv2.contourArea(contour) == 0:
            raise ValueError(f"{path}: polygon {name!r} is degenerate at {frame_size}")
        contour.setflags(write=False)
        regions.append(RoiPolygon(name, region_types[name], contour))
    road_contours = tuple(region.contour for region in regions if region.region_type == "road")
    return ManualRoi(video_id, frame_size, road_contours, tuple(regions))


def locate_grid_cell(point: Point | None, frame_size: FrameSize, grid_size: int) -> Cell | None:
    """Map a point to a zero-based (row, column), or None outside the frame."""
    _validate_frame_size(frame_size)
    if type(grid_size) is not int or grid_size < 1:
        raise ValueError("grid_size must be a positive integer")
    point = _point(point)
    if point is None:
        return None
    x, y = point
    width, height = frame_size
    if not (0 <= x < width and 0 <= y < height):
        return None
    row = min(grid_size - 1, int(y * grid_size / height))
    column = min(grid_size - 1, int(x * grid_size / width))
    return row, column


def polygon_position(point: Point | None, contour: NDArray[np.int32]) -> int | None:
    """Return +1 inside, 0 on the boundary, -1 outside, or None for an invalid point."""
    point = _point(point)
    return None if point is None else int(cv2.pointPolygonTest(contour, point, False))


def _inside_any(point: Point | None, contours: Iterable[NDArray[np.int32]]) -> bool | None:
    positions = [polygon_position(point, contour) for contour in contours]
    return any(position is not None and position >= 0 for position in positions) if positions else None


def resolve_conflict_membership(point: Point | None, manual_roi: ManualRoi | None) -> bool | None:
    """Query conflict polygons independently of road membership, including their boundaries."""
    if manual_roi is None or locate_grid_cell(point, manual_roi.frame_size, 1) is None:
        return None
    return _inside_any(point, (region.contour for region in manual_roi.regions if region.region_type == "conflict"))


def resolve_region(
    point: Point | None,
    cell: Cell | None,
    active_track_count: int,
    settings: RoiSettings,
    manual_roi: ManualRoi | None = None,
) -> tuple[RoiState, RoiSource]:
    """Resolve manual membership first, then supported automatic placement."""
    point = _point(point)
    if point is None:
        return "invalid_point", "none"
    if cell is None:
        return "out_of_frame", "none"
    if manual_roi is not None and manual_roi.contours:
        inside = _inside_any(point, manual_roi.contours)
        return ("inside" if inside else "outside"), "manual"
    if active_track_count >= settings.min_active_tracks:
        return "active", "automatic"
    return "unknown", "full_frame"


def assess_direction_support(
    track_bins: Mapping[TrackId, Counter[int]],
    settings: RoiSettings,
    *,
    excluded_track_id: TrackId | None = None,
) -> DirectionReference:
    """Normalize each eligible track to one vote, then test each circular bin.

    The mapping holds nonempty bin counters for a single cell. The caller can
    exclude a track before computing both independent support and vote share.
    """
    histograms = []
    for track_id, counts in track_bins.items():
        total = counts.total()
        if track_id != excluded_track_id and total > 0:
            histograms.append((counts, total))
    track_count = len(histograms)
    bins = range(settings.bin_count)
    support = tuple(sum(counts[index] > 0 for counts, _ in histograms) for index in bins)
    ratios = tuple(
        math.fsum(counts[index] / total for counts, total in histograms) / track_count
        if track_count else 0.0
        for index in bins
    )
    directions = tuple(
        index * (360.0 / settings.bin_count)
        for index in bins
        if track_count >= settings.min_tracks
        and support[index] >= settings.min_direction_tracks
        and ratios[index] >= settings.min_direction_ratio
    )
    return DirectionReference(track_count, support, ratios, directions)


def _unit_vector(vector: Point | None) -> Point | None:
    vector = _point(vector)
    if vector is None:
        return None
    scale = max(abs(vector[0]), abs(vector[1]))
    if scale == 0:
        return None
    x, y = vector[0] / scale, vector[1] / scale
    norm = math.hypot(x, y)
    return x / norm, y / norm


def compare_vector_directions(
    motion_vector: Point | None, reference_vector: Point | None,
) -> tuple[float, float] | None:
    """Return cosine similarity and angle in degrees, or None for invalid vectors."""
    motion, reference = _unit_vector(motion_vector), _unit_vector(reference_vector)
    if motion is None or reference is None:
        return None
    dot = math.fsum((motion[0] * reference[0], motion[1] * reference[1]))
    cosine = max(-1.0, min(1.0, dot))
    return cosine, math.degrees(math.acos(cosine))


def closest_reference_direction(
    motion_vector: Point | None, reference: DirectionReference,
) -> DirectionMatch | None:
    """Return the supported direction with the largest cosine, if available."""
    best = None
    for direction in reference.directions_deg:
        radians = math.radians(direction)
        comparison = compare_vector_directions(motion_vector, (math.cos(radians), math.sin(radians)))
        if comparison is not None and (best is None or comparison[0] > best.cosine_similarity):
            best = DirectionMatch(direction, *comparison)
    return best


def _direction_bin(velocity: Point, bin_count: int) -> int:
    width = 360.0 / bin_count
    angle = math.degrees(math.atan2(velocity[1], velocity[0])) % 360
    return min(bin_count - 1, int(((angle + width / 2) % 360) / width))


@dataclass(frozen=True, slots=True)
class _MotionHistory:
    timestamp: float
    has_moved: bool
    inactive_seconds: float
    measurement_available: bool


def _motion_state(
    timestamp: float,
    speed: float | None,
    previous: _MotionHistory | None,
    settings: RoiSettings,
) -> tuple[_MotionHistory, MotionState]:
    has_moved = previous is not None and previous.has_moved
    elapsed = timestamp - previous.timestamp if previous is not None else 0.0
    if elapsed > settings.max_observation_gap_seconds:
        return _MotionHistory(timestamp, has_moved, 0.0, False), "observation_gap"
    if speed is None:
        return _MotionHistory(timestamp, has_moved, 0.0, False), "unavailable"
    if speed >= settings.min_normalized_speed:
        return _MotionHistory(timestamp, True, 0.0, True), "moving"

    inactive_seconds = 0.0
    if previous is not None and previous.measurement_available:
        inactive_seconds = previous.inactive_seconds + elapsed
    state: MotionState = "brief_low_motion"
    if inactive_seconds >= settings.min_inactive_seconds:
        state = "stopped_after_motion" if has_moved else "parked_candidate"
    return _MotionHistory(timestamp, has_moved, inactive_seconds, True), state


def _comparison(
    roi_state: RoiState, state: MotionState, velocity: Point | None, reference: DirectionReference,
) -> tuple[ComparisonStatus, DirectionMatch | None]:
    if state == "conflicting_observation":
        return "conflicting_observation", None
    if roi_state == "invalid_point":
        return "invalid_input", None
    if roi_state in ("outside", "out_of_frame"):
        return "outside_roi", None
    if state == "observation_gap":
        return "observation_gap", None
    if state == "unavailable":
        return "unavailable", None
    if state != "moving":
        return "low_motion", None
    match = closest_reference_direction(velocity, reference)
    return ("ok", match) if match is not None else ("unknown_reference", None)


def _invalid_result(observation: TrackObservation, settings: RoiSettings) -> RoiResult:
    return RoiResult(
        observation, None, "unknown", "none", 0, "unavailable", 0.0, False,
        assess_direction_support({}, settings), "invalid_input", None,
    )


def _run_scope(
    entries: list[tuple[int, TrackObservation]],
    frame_size: FrameSize,
    settings: RoiSettings,
    manual_roi: ManualRoi | None,
    results: dict[int, RoiResult],
) -> None:
    cell_history: dict[Cell, dict[TrackId, Counter[int]]] = {}
    motion_history: dict[TrackId, _MotionHistory] = {}
    by_time = []
    for index, observation in entries:
        timestamp = _scalar(observation.timestamp)
        if timestamp is None or timestamp < 0:
            results[index] = _invalid_result(observation, settings)
        else:
            by_time.append((timestamp, index, observation))
    by_time.sort(key=lambda entry: entry[0])

    for timestamp, group in groupby(by_time, key=lambda entry: entry[0]):
        by_track: dict[TrackId, list[tuple[int, TrackObservation]]] = {}
        for _, index, observation in group:
            by_track.setdefault(observation.track_id, []).append((index, observation))
        pending_votes: list[tuple[Cell, TrackId, int]] = []
        for track_id, batch in by_track.items():
            samples = [
                (_point(item.ground_point_px), _point(item.velocity_px_s), _scalar(item.normalized_speed))
                for _, item in batch
            ]
            agrees = all(sample == samples[0] for sample in samples)
            previous = motion_history.get(track_id)
            for sample_index, ((index, observation), (point, velocity, speed)) in enumerate(zip(batch, samples)):
                cell = locate_grid_cell(point, frame_size, settings.grid_size)
                history = {} if cell is None else cell_history.get(cell, {})
                reference = assess_direction_support(history, settings, excluded_track_id=track_id)
                roi_state, roi_source = resolve_region(point, cell, reference.track_count, settings, manual_roi)
                if cell is None or speed is None or speed < 0 or velocity is None:
                    speed = None
                elif velocity == (0.0, 0.0):
                    speed = 0.0
                if agrees:
                    current, state = _motion_state(timestamp, speed, previous, settings)
                else:
                    has_moved = previous is not None and previous.has_moved
                    current = _MotionHistory(timestamp, has_moved, 0.0, False)
                    state = "conflicting_observation"
                casts_vote = sample_index == 0 and state == "moving" and roi_state != "outside"
                status, match = _comparison(roi_state, state, velocity, reference)
                results[index] = RoiResult(
                    observation, cell, roi_state, roi_source, reference.track_count, state,
                    current.inactive_seconds, casts_vote, reference, status, match,
                    conflict_membership=resolve_conflict_membership(point, manual_roi) if agrees else None,
                )
                if sample_index == 0:
                    motion_history[track_id] = current
                if casts_vote and cell is not None and velocity is not None:
                    pending_votes.append((cell, track_id, _direction_bin(velocity, settings.bin_count)))
        for cell, track_id, direction_bin in pending_votes:
            track_bins = cell_history.setdefault(cell, {})
            track_bins.setdefault(track_id, Counter())[direction_bin] += 1


def run_hybrid_roi_flow(
    observations: Iterable[TrackObservation],
    frame_sizes: Mapping[Scope, FrameSize],
    *,
    manual_rois: Mapping[Scope, ManualRoi] | None = None,
    settings: RoiSettings = RoiSettings(),
) -> list[RoiResult]:
    """Evaluate each observation against strictly earlier, same-scope history.

    A scope is a (camera_id, video_id) pair. Supply the frame size for each
    scope. A manual ROI is selected explicitly by scope. All history is local
    to this call. Results retain the input order and cardinality. Identical
    same-track observations within a timestamp contribute one history sample,
    marked on the first input occurrence only. Conflicting observations are
    retained without a comparison or vote. Missing measurements, conflicts,
    and gaps above max_observation_gap_seconds break inactivity accumulation.
    Missing or malformed identifiers and timestamps are retained as
    invalid_input. Missing frame sizes and mismatched manual ROIs are run
    configuration errors.
    """
    scopes: dict[Scope, list[tuple[int, TrackObservation]]] = {}
    results: dict[int, RoiResult] = {}
    for index, observation in enumerate(observations):
        scope = (observation.camera_id, observation.video_id)
        track_id = observation.track_id
        valid_track = (
            isinstance(track_id, str) and bool(track_id.strip())
        ) or (isinstance(track_id, Integral) and not isinstance(track_id, bool))
        if not valid_track or not all(isinstance(value, str) and value.strip() for value in scope):
            results[index] = _invalid_result(observation, settings)
            continue
        scopes.setdefault(scope, []).append((index, observation))

    for scope, entries in scopes.items():
        if scope not in frame_sizes:
            raise ValueError(f"missing frame size for {scope!r}")
        frame_size = frame_sizes[scope]
        _validate_frame_size(frame_size)
        manual_roi = None if manual_rois is None else manual_rois.get(scope)
        if manual_roi is not None and (manual_roi.video_id != scope[1] or manual_roi.frame_size != frame_size):
            raise ValueError(f"manual ROI does not match video and frame size for {scope!r}")
        _run_scope(entries, frame_size, settings, manual_roi, results)
    return [results[index] for index in range(len(results))]
