"""Independent Phase 5 single-vehicle rules and per-observation decisions.

Wrong-way consumes Phase 4 RoiResult values, preserving its causal reference
selection and comparison status. Supply original source frame indices alongside
the results and box (width_px, height_px) keyed by ((camera, video, track), frame).
Missing box sizes are unavailable. Frame thresholds count contiguous source
frames, so their duration depends on the video's FPS.

Deceleration consumes DecelerationSample pairs: the temporary Phase 4
TrackObservation carries the Phase 3 normalized speed (box scales/s) and a
separate same-time longitudinal acceleration uses box scales/s². Timestamps are
seconds. The caller supplies actual kinematics and accounts for upstream
availability delays. None denotes missing measurements. No values are inferred
from video or fabricated when these fields are unavailable.

Both entry points return per-track histories keyed by (camera, video, track).
A decision exposes each condition, a reason, and an event_type only when all
conditions pass. The anomaly flag is None for an unevaluable observation.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import groupby
from numbers import Integral, Real
from statistics import median

from .roi import RoiResult, TrackObservation

type TrackKey = tuple[str, str, int | str]
type BoxSize = tuple[float, float]
type FrameResult = tuple[int, RoiResult]
type CandidateRow = tuple[int, RoiResult, TrackKey, int | None, bool | None]

COSINE_THRESHOLD = -0.5


def _finite(value: object) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def _finite_pair(value: object) -> tuple[float, float] | None:
    try:
        x, y = value
    except (TypeError, ValueError):
        return None
    return (float(x), float(y)) if _finite(x) and _finite(y) else None


def _valid_speed(value: object) -> bool:
    return _finite(value) and value >= 0


def wrong_way_candidate(
    result: RoiResult, *, cosine_threshold: float = COSINE_THRESHOLD,
) -> bool | None:
    if not _finite(cosine_threshold) or not -1 <= cosine_threshold <= 1:
        raise ValueError("Kosinüs eşiği −1 ile 1 arasında olmalıdır.")
    if result.comparison_status != "ok" or result.match is None:
        return None
    cosine = result.match.cosine_similarity
    return bool(cosine < cosine_threshold) if _finite(cosine) and -1 <= cosine <= 1 else None

PERSISTENCE_K = 5


def observation_key(obs: TrackObservation) -> TrackKey:
    return obs.camera_id, obs.video_id, obs.track_id


def _roi_measurements(result: RoiResult) -> tuple[object, ...]:
    obs = result.observation
    return (
        obs.timestamp if _finite(obs.timestamp) else None,
        _finite_pair(obs.ground_point_px), _finite_pair(obs.velocity_px_s),
        obs.normalized_speed if _valid_speed(obs.normalized_speed) else None,
        result.comparison_status, result.match,
    )


def iter_unique_candidates(
    frame_results: list[FrameResult], *, cosine_threshold: float = COSINE_THRESHOLD,
) -> Iterator[CandidateRow]:
    """Collapse repeat frames and invalidate conflicting or out-of-order samples."""
    if any(not isinstance(frame, Integral) or isinstance(frame, bool) or frame < 0
           for frame, _ in frame_results):
        raise ValueError("Kare numaraları negatif olmayan tam sayılar olmalıdır.")

    last_valid_time: dict[TrackKey, float] = {}
    last_frame: dict[TrackKey, int] = {}
    sorted_rows = sorted(frame_results, key=lambda entry: entry[0])
    for frame, frame_group in groupby(sorted_rows, key=lambda entry: entry[0]):
        by_track = defaultdict(list)
        for _, result in frame_group:
            by_track[observation_key(result.observation)].append(result)
        for key, (result, *duplicates) in by_track.items():
            obs = result.observation
            previous_frame = last_frame.get(key)
            previous_time = last_valid_time.get(key)
            conflict = result.comparison_status == "conflicting_observation" or any(
                _roi_measurements(item) != _roi_measurements(result) for item in duplicates
            )
            timestamp = obs.timestamp
            if conflict:
                valid_times = [
                    item.observation.timestamp for item in (result, *duplicates)
                    if _finite(item.observation.timestamp) and item.observation.timestamp >= 0
                ]
                timestamp = min(valid_times, default=timestamp)
            timestamp_ok = _finite(timestamp) and timestamp >= 0 and (
                previous_time is None or timestamp > previous_time
            )
            if conflict or not timestamp_ok:
                result = replace(
                    result, observation=replace(obs, timestamp=timestamp, ground_point_px=None),
                    comparison_status="conflicting_observation" if conflict else "invalid_input",
                    match=None,
                )
            if not timestamp_ok or result.comparison_status == "observation_gap":
                previous_frame = None
            if timestamp_ok and not conflict:
                last_valid_time[key] = timestamp
            last_frame[key] = frame
            candidate = wrong_way_candidate(result, cosine_threshold=cosine_threshold)
            yield frame, result, key, previous_frame, candidate


def evaluate_persistence(
    frame_results: list[tuple[int, RoiResult]], *, k: int, cosine_threshold: float = COSINE_THRESHOLD
) -> list[tuple[int, RoiResult, bool | None, int, bool]]:
    if type(k) is not int or k < 1:
        raise ValueError("K pozitif bir tam sayı olmalıdır.")

    counts = {}
    rows = []
    for frame, result, key, previous_frame, candidate in iter_unique_candidates(
        frame_results, cosine_threshold=cosine_threshold
    ):
        previous_count = counts.get(key, 0)
        count = 0
        if candidate is True:
            consecutive = previous_frame is not None and frame == previous_frame + 1
            count = previous_count + 1 if consecutive else 1

        counts[key] = count
        rows.append((frame, result, candidate, count, count >= k))
    return rows

VOTE_WINDOW_SIZE = 10
MIN_REVERSE_RATIO = 0.70
MIN_VALID_VOTES = 8


@dataclass(frozen=True)
class WindowVote:
    frame: int
    window: tuple[bool | None, ...]
    valid_count: int
    reverse_ratio: float | None
    passed: bool | None


def evaluate_majority(
    frame_results: list[tuple[int, RoiResult]],
    *,
    window_size: int,
    min_reverse_ratio: float,
    min_valid_votes: int,
    cosine_threshold: float = COSINE_THRESHOLD,
) -> dict[tuple[str, str, int | str], list[WindowVote]]:
    if type(window_size) is not int or window_size < 1:
        raise ValueError("Pencere uzunluğu pozitif bir tam sayı olmalıdır.")
    if type(min_valid_votes) is not int or not 1 <= min_valid_votes <= window_size:
        raise ValueError("Geçerli oy alt sınırı pencere uzunluğunu aşamaz ve en az 1 olmalıdır.")
    if not 0 <= min_reverse_ratio <= 1:
        raise ValueError("Minimum ters yön oranı 0 ile 1 arasında olmalıdır.")

    windows = defaultdict(lambda: deque(maxlen=window_size))
    votes_by_track = defaultdict(list)
    for frame, _, key, previous_frame, candidate in iter_unique_candidates(
        frame_results, cosine_threshold=cosine_threshold
    ):
        window = windows[key]
        if previous_frame is None or frame != previous_frame + 1:
            window.clear()
        window.append(candidate)

        valid_count = sum(vote is not None for vote in window)
        reverse_count = sum(vote is True for vote in window)
        reverse_ratio = reverse_count / valid_count if valid_count else None
        passed = None
        if len(window) == window_size and valid_count >= min_valid_votes:
            passed = reverse_ratio >= min_reverse_ratio

        votes_by_track[key].append(WindowVote(frame, tuple(window), valid_count, reverse_ratio, passed))
    return dict(votes_by_track)

DISPLACEMENT_WINDOW_SIZE = 10
MIN_NORMALIZED_DISPLACEMENT = 0.25


@dataclass(frozen=True)
class DisplacementResult:
    net_px: float
    median_box_scale_px: float
    normalized: float
    passed: bool


def evaluate_displacement(
    window: list[tuple[TrackObservation, tuple[float, float] | None]],
    *,
    window_size: int,
    min_displacement: float,
) -> DisplacementResult | None:
    if type(window_size) is not int or window_size < 2:
        raise ValueError("Pencere uzunluğu en az 2 olmalıdır.")
    if not math.isfinite(min_displacement) or min_displacement <= 0:
        raise ValueError("Yer değiştirme eşiği pozitif ve sonlu olmalıdır.")
    if len(window) < window_size:
        return None

    samples = window[-window_size:]
    points = [_finite_pair(obs.ground_point_px) for obs, _ in samples]
    if any(point is None for point in points):
        return None

    scales = []
    for _, dimensions in samples:
        dimensions = _finite_pair(dimensions)
        if dimensions is None or min(dimensions) <= 0:
            return None
        width, height = dimensions
        scale = math.sqrt(width * height)
        if not math.isfinite(scale) or scale == 0:
            return None
        scales.append(scale)

    net = math.dist(points[0], points[-1])
    scale = median(scales)
    normalized = net / scale
    if not math.isfinite(normalized):
        return None
    return DisplacementResult(net, scale, normalized, normalized >= min_displacement)


@dataclass(frozen=True)
class IntegratedDecision:
    frame: int
    timestamp: float
    conditions: tuple[bool | None, bool | None, bool | None, bool | None]
    anomaly: bool | None
    reason: str

    @property
    def event_type(self) -> str | None:
        return "wrong_way" if self.anomaly is True else None


def evaluate_wrong_way(
    frame_results: list[tuple[int, RoiResult]],
    box_sizes: dict[tuple[TrackKey, int], BoxSize | None],
    *,
    cosine_threshold: float = COSINE_THRESHOLD,
    persistence_k: int = PERSISTENCE_K,
    vote_window_size: int = VOTE_WINDOW_SIZE,
    min_reverse_ratio: float = MIN_REVERSE_RATIO,
    min_valid_votes: int = MIN_VALID_VOTES,
    displacement_window_size: int = DISPLACEMENT_WINDOW_SIZE,
    min_displacement: float = MIN_NORMALIZED_DISPLACEMENT,
) -> dict[TrackKey, list[IntegratedDecision]]:
    """Evaluate Phase 4 results and explicit Phase 3 side inputs by source frame."""
    if not -1 <= cosine_threshold <= 1:
        raise ValueError("Kosinüs eşiği −1 ile 1 arasında olmalıdır.")
    persistence = evaluate_persistence(frame_results, k=persistence_k, cosine_threshold=cosine_threshold)
    majority = evaluate_majority(
        frame_results, window_size=vote_window_size, min_reverse_ratio=min_reverse_ratio,
        min_valid_votes=min_valid_votes, cosine_threshold=cosine_threshold,
    )
    votes = {(key, vote.frame): vote for key, history in majority.items() for vote in history}
    windows = defaultdict(lambda: deque(maxlen=displacement_window_size))
    previous_frames = {
        (key, frame): previous_frame
        for frame, _, key, previous_frame, _ in iter_unique_candidates(
            frame_results, cosine_threshold=cosine_threshold,
        )
    }
    decisions = defaultdict(list)
    labels = ("Kosinüs", "Süreklilik", "Çoğunluk", "Yer değiştirme")

    for frame, roi_result, candidate, _, persistent in persistence:
        obs = roi_result.observation
        key = observation_key(obs)
        window = windows[key]
        if previous_frames[key, frame] != frame - 1:
            window.clear()
        window.append((obs, box_sizes.get((key, frame))))
        displacement = evaluate_displacement(
            list(window), window_size=displacement_window_size, min_displacement=min_displacement,
        )
        conditions = (
            candidate, persistent if candidate is not None else None, votes[key, frame].passed,
            displacement.passed if displacement is not None else None,
        )
        unavailable = [label for label, value in zip(labels, conditions) if value is None]
        failed = [label for label, value in zip(labels, conditions) if value is False]
        if unavailable:
            anomaly = None
            reason = "Eksik koşul · " + ", ".join(unavailable)
        elif failed:
            anomaly = False
            reason = "Sağlanmadı · " + ", ".join(failed)
        else:
            anomaly = True
            reason = "Dört koşul sağlandı"
        decisions[key].append(IntegratedDecision(frame, obs.timestamp, conditions, anomaly, reason))
    return dict(decisions)

INITIAL_MOTION_MIN_SPEED = 0.5


def evaluate_initial_motion(
    previous_speed: float | None, *, min_speed: float = INITIAL_MOTION_MIN_SPEED,
) -> bool | None:
    if not math.isfinite(min_speed) or min_speed < 0:
        raise ValueError("Minimum hız sonlu ve sıfır veya daha büyük olmalıdır.")
    if not _valid_speed(previous_speed):
        return None
    return bool(previous_speed > min_speed)

LONGITUDINAL_ACCEL_THRESHOLD = 2.0


def evaluate_longitudinal_acceleration(
    acceleration: float | None, *, tau_a: float = LONGITUDINAL_ACCEL_THRESHOLD,
) -> bool | None:
    if not math.isfinite(tau_a) or tau_a <= 0:
        raise ValueError("İvme eşiği pozitif ve sonlu olmalıdır.")
    if not _finite(acceleration):
        return None
    return bool(acceleration < -tau_a)

SPEED_DROP_WINDOW_SECONDS = 0.5
SPEED_DROP_THRESHOLD = 0.40


@dataclass(frozen=True)
class SpeedDropResult:
    previous: TrackObservation | None
    current: TrackObservation
    ratio: float | None
    passed: bool | None
    reason: str


def evaluate_relative_speed_drop(
    observations: list[TrackObservation],
    *,
    window_seconds: float = SPEED_DROP_WINDOW_SECONDS,
    tau_drop: float = SPEED_DROP_THRESHOLD,
) -> dict[TrackKey, list[SpeedDropResult]]:
    """Measure endpoint speed loss per track using its own elapsed time."""
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Zaman penceresi pozitif ve sonlu olmalıdır.")
    if not 0 <= tau_drop <= 1:
        raise ValueError("Hız düşüşü eşiği 0 ile 1 arasında olmalıdır.")
    histories = defaultdict(deque)
    results = defaultdict(list)
    tolerance = min(1e-9, window_seconds / 2)
    timed, untimed = [], []
    for obs in observations:
        (timed if _finite(obs.timestamp) and obs.timestamp >= 0 else untimed).append(obs)
    by_time = groupby(sorted(timed, key=lambda obs: obs.timestamp), key=lambda obs: obs.timestamp)
    for _, time_group in by_time:
        by_track = defaultdict(list)
        for obs in time_group:
            by_track[observation_key(obs)].append(obs)
        for key, (current, *duplicates) in by_track.items():
            speed = current.normalized_speed
            signature = speed if _valid_speed(speed) else None
            conflict = any(
                (obs.normalized_speed if _valid_speed(obs.normalized_speed) else None) != signature
                for obs in duplicates
            )
            if conflict:
                current = replace(current, normalized_speed=None)
            entry = _relative_speed_drop(
                current, histories[key], window_seconds, tolerance, tau_drop,
            )
            if conflict:
                entry = replace(entry, reason="Aynı anda çelişkili hız ölçümü")
            results[key].append(entry)
    for current in untimed:
        key = observation_key(current)
        results[key].append(SpeedDropResult(None, current, None, None, "Geçersiz zaman damgası"))
    return dict(results)


def _relative_speed_drop(
    current: TrackObservation, history: deque[TrackObservation],
    window_seconds: float, tolerance: float, tau_drop: float,
) -> SpeedDropResult:
    cutoff = current.timestamp - window_seconds + tolerance
    # Keep the last sample at the window boundary and all newer samples.
    while len(history) > 1 and history[1].timestamp <= cutoff:
        history.popleft()
    previous = history[0] if history and history[0].timestamp <= cutoff else None
    history.append(current)
    if previous is None:
        return SpeedDropResult(None, current, None, None, "Yetersiz geçmiş")

    v_prev, v_current = previous.normalized_speed, current.normalized_speed
    if not _valid_speed(v_prev) or not _valid_speed(v_current):
        return SpeedDropResult(previous, current, None, None, "Eksik / geçersiz hız")
    if v_prev == 0:
        return SpeedDropResult(previous, current, None, None, "Sıfır başlangıç hızı")

    drop = (float(v_prev) - float(v_current)) / float(v_prev)
    if not math.isfinite(drop):
        return SpeedDropResult(previous, current, None, None, "Sonlu olmayan oran")
    passed = drop > tau_drop
    return SpeedDropResult(previous, current, drop, passed, "Eşik aşıldı" if passed else "Eşik aşılmadı")

DECEL_MAX_GAP_SECONDS = 0.20
DECEL_MAX_BASELINE_LAG_SECONDS = 0.10


@dataclass(frozen=True)
class DecelerationSample:
    observation: TrackObservation
    longitudinal_acceleration: float | None


@dataclass(frozen=True)
class DecelerationDecision:
    timestamp: float
    conditions: tuple[bool | None, bool | None, bool | None]
    event_type: str | None
    reason: str

    @property
    def anomaly(self) -> bool | None:
        return None if None in self.conditions else self.event_type == "sudden_decel"


def evaluate_sudden_deceleration(
    samples: list[DecelerationSample],
    *,
    min_speed: float = INITIAL_MOTION_MIN_SPEED,
    tau_a: float = LONGITUDINAL_ACCEL_THRESHOLD,
    window_seconds: float = SPEED_DROP_WINDOW_SECONDS,
    tau_drop: float = SPEED_DROP_THRESHOLD,
    max_gap_seconds: float = DECEL_MAX_GAP_SECONDS,
    max_baseline_lag_seconds: float = DECEL_MAX_BASELINE_LAG_SECONDS,
) -> dict[TrackKey, list[DecelerationDecision]]:
    """Evaluate contemporaneous deceleration conditions per scope, with no future inputs."""
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("Boşluk sınırı pozitif ve sonlu olmalıdır.")
    if not math.isfinite(max_baseline_lag_seconds) or max_baseline_lag_seconds < 0:
        raise ValueError("Başlangıç gecikmesi sınırı sonlu ve negatif olmayan bir değer olmalıdır.")
    by_track = defaultdict(list)
    untimed = []
    for sample in samples:
        obs = sample.observation
        if _finite(obs.timestamp) and obs.timestamp >= 0:
            by_track[observation_key(obs)].append(sample)
        else:
            untimed.append(obs)

    decisions = defaultdict(list)
    for key, track_samples in by_track.items():
        ordered = sorted(track_samples, key=lambda item: item.observation.timestamp)
        segments = [[]]
        conflicts = set()
        for timestamp, group in groupby(ordered, key=lambda item: item.observation.timestamp):
            first, *duplicates = group
            if any(
                item.observation.normalized_speed != first.observation.normalized_speed
                or item.longitudinal_acceleration != first.longitudinal_acceleration
                for item in duplicates
            ):
                conflicts.add(timestamp)
                first = DecelerationSample(replace(first.observation, normalized_speed=None), None)
            segment = segments[-1]
            if segment and timestamp - segment[-1].observation.timestamp > max_gap_seconds + 1e-9:
                segments.append([])
            segments[-1].append(first)

        for segment_index, segment in enumerate(segments):
            drops = evaluate_relative_speed_drop(
                [item.observation for item in segment],
                window_seconds=window_seconds, tau_drop=tau_drop,
            )[key]
            for item, drop in zip(segment, drops, strict=True):
                timestamp = drop.current.timestamp
                baseline = drop.previous
                baseline_issue = ""
                if baseline is None:
                    baseline_issue = "Kesinti sonrası yetersiz geçmiş" if segment_index else "Yetersiz geçmiş"
                elif timestamp - baseline.timestamp > window_seconds + max_baseline_lag_seconds + 1e-9:
                    baseline_issue = "Başlangıç ölçümü fazla eski"
                    baseline = None

                conditions = (
                    evaluate_initial_motion(
                        baseline.normalized_speed if baseline is not None else None, min_speed=min_speed,
                    ),
                    evaluate_longitudinal_acceleration(item.longitudinal_acceleration, tau_a=tau_a),
                    drop.passed if baseline is not None else None,
                )
                labels = ("başlangıç hareketi", "negatif ivme", "hız düşüşü")
                event_type = None
                if timestamp in conflicts:
                    reason = "Aynı anda çelişkili ölçüm"
                elif baseline_issue:
                    reason = baseline_issue
                elif None in conditions:
                    reason = "Eksik / geçersiz · " + ", ".join(
                        label for label, value in zip(labels, conditions) if value is None
                    )
                elif all(conditions):
                    event_type = "sudden_decel"
                    reason = "Üç koşul sağlandı"
                else:
                    reason = "Sağlanmadı · " + ", ".join(
                        label for label, value in zip(labels, conditions) if value is False
                    )
                decisions[key].append(DecelerationDecision(timestamp, conditions, event_type, reason))
    for obs in untimed:
        decisions[observation_key(obs)].append(
            DecelerationDecision(obs.timestamp, (None, None, None), None, "Geçersiz zaman damgası")
        )
    return dict(decisions)
