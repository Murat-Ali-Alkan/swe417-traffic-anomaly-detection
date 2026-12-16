"""Independent traffic anomaly baselines."""

import math

import cv2


# [BASELINE: MOG2 + BLOB]
def _blobs(mask, kernel, contours_out=None):
    """Return the area and centroid of each valid contour."""
    # Keep foreground (255), excluding shadows (127) and background (0).
    foreground = cv2.inRange(mask, 255, 255)
    clean = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.001 * mask.size  # Ignore specks below 0.1% of the frame.
    blobs = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        blobs.append((area, center))
        if contours_out is not None:
            contours_out.append(contour)
    return blobs


def _match_blobs(previous, current, max_distance):
    """Pair nearby centroids, shortest distance first, without reusing blobs."""
    pairs = []
    for i, (_, old_center) in enumerate(previous):
        for j, (_, center) in enumerate(current):
            distance = math.dist(old_center, center)
            if distance <= max_distance:
                pairs.append((distance, i, j))

    used_old, used_new = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_old and j not in used_new:
            used_old.add(i)
            used_new.add(j)
            yield i, j


def _change_score(old, new, diagonal):
    """A score of 1 means a twofold area change or a 5% diagonal shift."""
    area_ratio = max(old[0], new[0]) / min(old[0], new[0])
    shift = math.dist(old[1], new[1]) / diagonal
    return max(area_ratio - 1, shift / 0.05)


def run_mog2_baseline(video_path, *, confirmed_blobs=None) -> list[dict]:
    """Detect generic anomalies in a fixed-camera video.

    MOG2: Zivkovic (2004), Improved Adaptive Gaussian Mixture Model for
    Background Subtraction, DOI: 10.1109/ICPR.2004.1333992.
    Blob selection, anomaly thresholds and event grouping are our adaptation.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video must have a valid frame rate")

        model = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        warmup_frames = math.ceil(2 * fps)
        merge_gap = round(0.5 * fps)
        events = []
        previous = []
        pending = {}
        frame_index = -1
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index < warmup_frames:
                model.apply(frame)
                continue
            # Slow adaptation so moving objects stay visible after warm-up.
            mask = model.apply(frame, learningRate=1 / model.getHistory())

            current = _blobs(mask, kernel)
            diagonal = math.hypot(*mask.shape)
            # Allow up to twice the motion threshold, rejecting distant swaps.
            next_pending = {}
            score = 0
            for i, j in _match_blobs(previous, current, 0.10 * diagonal):
                if i in pending:
                    origin, first_score = pending[i]
                    # A -> B -> A is a flash. Ignore the return jump too.
                    if _change_score(origin, current[j], diagonal) < 1:
                        continue
                    if confirmed_blobs is not None:
                        confirmed_blobs.setdefault(frame_index - 1, []).append(i)
                    score = max(score, first_score)

                change = _change_score(previous[i], current[j], diagonal)
                if change >= 1:
                    next_pending[j] = (previous[i], change)

            pending = next_pending
            previous = current
            if not score:
                continue

            # Confirmation arrives one frame after the jump.
            hit = frame_index - 1
            time_sec = hit / fps
            if not events or hit - last_hit > merge_gap:
                events.append(dict(event_type="anomaly", start_sec=time_sec,
                                   peak_sec=time_sec, end_sec=time_sec))
                peak_score = score
            else:
                events[-1]["end_sec"] = time_sec
                if score > peak_score:
                    events[-1]["peak_sec"] = time_sec
                    peak_score = score
            last_hit = hit
        return events
    finally:
        capture.release()


# [BASELINE: ISOLATION FOREST]
def run_isolation_forest_baseline(tracks_df, *, return_details=False) -> list[dict]:
    """Fit an unsupervised outlier detector on one video's unlabeled tracks.

    Liu, Ting and Zhou (2008), Isolation Forest, DOI: 10.1109/ICDM.2008.17.
    The four traffic features and event time estimates are our adaptation.
    """
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import IsolationForest

    if tracks_df.empty:
        return []

    columns = ["track_id", "timestamp_sec", "x1", "y1", "x2", "y2"]
    data = tracks_df[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    data = data[np.isfinite(data).all(axis=1)]
    data = data[(data.timestamp_sec >= 0) & (data.x2 > data.x1) & (data.y2 > data.y1)]
    data = data.drop_duplicates(["track_id", "timestamp_sec"]).sort_values("timestamp_sec")

    features, directions, intervals = [], [], []
    for track_id, track in data.groupby("track_id"):
        if len(track) < 3:  # Two speeds are needed to measure a drop.
            continue
        times, x1, y1, x2, y2 = track[columns[1:]].to_numpy().T
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            speeds = np.hypot(np.diff(x), np.diff(y)) / np.diff(times)
            mean_speed_px = speeds.mean()
            max_speed_drop_px = max(0.0, -np.diff(speeds).min())
            mean_bbox_area = ((x2 - x1) * (y2 - y1)).mean()
            displacement = np.array([x[-1] - x[0], y[-1] - y[0]])
            length = np.hypot(*displacement)
            direction = displacement / length if length else np.zeros(2)

        # IsolationForest converts inputs to float32.
        values = [mean_speed_px, max_speed_drop_px, mean_bbox_area]
        if not np.isfinite(length) or not np.all(np.abs(values) <= np.finfo(np.float32).max):
            continue
        features.append(values)
        directions.append(direction)
        intervals.append((track_id, float(times[0]), float(times[-1])))

    if len(features) < 3:  # One or two tracks give no useful isolation contrast.
        return []

    # Each moving vehicle contributes one unit vector, regardless of speed.
    traffic = np.mean(directions, axis=0)
    norm = np.linalg.norm(traffic)
    if norm > 1e-12:
        traffic = traffic / norm
    else:
        traffic = np.zeros(2)  # No preferred direction.
    direction_cosine = np.clip(np.asarray(directions) @ traffic, -1, 1)
    samples = np.column_stack((features, direction_cosine))
    if np.all(samples == samples[0]):
        return []  # Identical tracks cannot be isolated from each other.
    model = IsolationForest(n_estimators=100, contamination="auto", random_state=42)
    labels = model.fit_predict(samples)

    events = []
    for label, (track_id, start, end) in zip(labels, intervals):
        if label == -1:
            # A track label has no frame-level peak. Use the interval midpoint.
            events.append(dict(event_type="anomaly", start_sec=start,
                               peak_sec=start + (end - start) / 2, end_sec=end))
            if return_details:
                events[-1]["track_ids"] = [int(track_id)]
    return sorted(events, key=lambda event: event["start_sec"])


# [BASELINE: SIMPLE YOLO + IOU]
def run_simple_yolo_iou_baseline(tracks_df, *, return_details=False) -> list[dict]:
    """Use existing raw detections and tracks. Our four-class adaptation is
    inspired by Ijjina et al. (2019), DOI: 10.1109/ICCCNT45670.2019.8944469.
    """
    from itertools import combinations
    import numpy as np
    import pandas as pd

    if tracks_df.empty:
        return []
    columns = ["frame_idx", "timestamp_sec", "track_id", "x1", "y1", "x2", "y2"]
    data = tracks_df[columns].apply(pd.to_numeric, errors="coerce").astype(float)
    data = data[np.isfinite(data).all(axis=1)]
    data = data[(data.frame_idx >= 0) & (data.timestamp_sec >= 0)
                & (data.x2 > data.x1) & (data.y2 > data.y1)]
    data = data.sort_values(["frame_idx", "timestamp_sec", "track_id"])
    data = data.drop_duplicates(["track_id", "frame_idx"])
    data = data.drop_duplicates(["track_id", "timestamp_sec"]).copy()
    data["cx"] = (data.x1 + data.x2) / 2
    data["cy"] = (data.y1 + data.y2) / 2
    data["area"] = (data.x2 - data.x1) * (data.y2 - data.y1)
    data = data[np.isfinite(data.area) & (data.area > 0)]

    # Keep separate histories for each class and vehicle or unordered pair.
    events, latest, pending = [], {}, {}

    def record(kind, ids, frame_idx, time, strength):
        # Missing video frames break both the streak and its duration.
        key = (kind, ids)
        prev, start, last, count, peak, best = pending.get(key, (-2, time, time, 0, time, 0))
        if frame_idx != prev + 1 or time - last > 0.5:
            start, count, peak, best = time, 0, time, strength
        if strength > best:
            peak, best = time, strength
        count += 1
        pending[key] = frame_idx, start, time, count, peak, best
        if count < 3 and time - start < 0.2 - 1e-9:
            return

        event, prior_best = latest.get(key, (None, -1))
        if event is None or start - event["end_sec"] > 0.5:
            event = dict(event_type=kind, start_sec=start, peak_sec=peak, end_sec=time)
            if return_details:
                event["track_ids"] = [int(x) for x in ids]
            events.append(event)
            prior_best = best
        event["end_sec"] = time
        if best > prior_best and kind != "sudden_decel":
            event["peak_sec"] = peak
        latest[key] = event, max(prior_best, best)

    for frame_idx, frame in data.groupby("frame_idx", sort=False):
        for a, b in combinations(frame.itertuples(), 2):
            pair = tuple(sorted((a.track_id, b.track_id)))
            width = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
            height = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
            overlap = width * height
            iou = overlap / (a.area + b.area - overlap)
            distance = math.hypot(a.cx - b.cx, a.cy - b.cy)
            if iou >= 0.15:
                record("collision", pair, frame_idx, a.timestamp_sec, iou)
            elif distance < 50:  # pixels
                record("near_miss", pair, frame_idx, a.timestamp_sec, 50 - distance)

    # One vote per moving track, including the vehicle being evaluated.
    tracks = data.groupby("track_id")
    centers = tracks[["cx", "cy"]]
    displacement = (centers.last() - centers.first()).to_numpy()
    lengths = np.linalg.norm(displacement, axis=1)
    moving = lengths >= 2.0
    traffic = (displacement[moving] / lengths[moving, None]).sum(axis=0)
    norm = np.linalg.norm(traffic)

    for track_id, track in tracks:
        ids = (track_id,)
        before_drop = None
        frames = track.frame_idx.to_numpy()
        times = track.timestamp_sec.to_numpy()
        steps = np.diff(track[["cx", "cy"]].to_numpy(), axis=0)
        distances = np.linalg.norm(steps, axis=1)
        speeds = distances / np.diff(times)
        for i, distance in enumerate(distances):
            frame_idx = frames[i + 1]
            time = float(times[i + 1])
            if frame_idx != frames[i] + 1:
                before_drop = None
                continue
            if before_drop is not None and (speeds[i] >= before_drop or time - times[i] > 0.5):
                before_drop = None
            if before_drop is None and i > 0 and frames[i] == frames[i - 1] + 1 and speeds[i - 1] - speeds[i] > 100:
                before_drop = speeds[i - 1]
            if before_drop is not None:
                # Confirm the lower speed, without requiring repeated drops.
                record("sudden_decel", ids, frame_idx, time, 1.0)
            if distance >= 2.0 and norm > 1e-12:
                cosine = np.dot(steps[i], traffic) / (distance * norm)
                if cosine < -0.5:  # more than 120 degrees from traffic
                    record("wrong_way", ids, frame_idx, time, -cosine)
    return sorted(events, key=lambda event: event["start_sec"])


def evaluate_all_baselines(video_path, config_path=None, *, return_details=False, alt_config_path=None):
    """Compare one video with a single detector pass and independent MOG2."""
    from pathlib import Path
    from time import perf_counter
    from src.eval import evaluate_track_baselines
    from src.preprocess import inspect_video
    from src.kinematics import compute_kinematics, estimate_fps
    from src.roi import compute_roi_and_flow
    from src.anomalies import detect_all_anomalies

    path = Path(video_path).resolve()
    meta = inspect_video(path)
    if not meta.get("ok"):
        raise RuntimeError(f"Cannot open video: {path}")
    size = (int(meta["width"]), int(meta["height"]))
    frames = int(meta["frames"])

    def _run_proposed(tracks, cfg_path):
        # Same post-tracking stages as visualizer.run_video_pipeline.
        start = perf_counter()
        fps = estimate_fps(tracks) if not tracks.empty else float(meta["fps"])
        fps = float(fps) if math.isfinite(fps) and fps > 0 else 25.0
        kin = compute_kinematics(tracks, config_path=cfg_path, fps=fps, frame_size=size)
        roi, _ = compute_roi_and_flow(kin, config_path=cfg_path, frame_size=size)
        events = detect_all_anomalies(roi, video_id=path.name, config_path=cfg_path,
                                      video_path=path, frame_size=size, mode="all")
        return dict(video_path=path, video_name=path.name, frame_size=size, fps=fps,
                    duration_sec=float(meta["duration_sec"]), n_frames=frames,
                    roi_df=roi, events=events, elapsed_sec=perf_counter() - start)

    alt_path = Path(alt_config_path) if alt_config_path else None
    use_alt = bool(alt_path and alt_path.is_file())

    def summarize(tracks):
        out = {"system": _run_proposed(tracks, config_path)}
        if use_alt:
            alt = _run_proposed(tracks, alt_path)
            out["alt"] = dict(events=alt["events"], elapsed_sec=alt["elapsed_sec"])
        return out

    if return_details:
        from src.detect_track import detect_and_track_video
        start = perf_counter()
        tracks = detect_and_track_video(path, config_path=config_path)
        tracking_sec = perf_counter() - start
        runs = {}
        for name, method in (("b2", run_isolation_forest_baseline),
                             ("b3", run_simple_yolo_iou_baseline)):
            start = perf_counter()
            events = method(tracks, return_details=True)
            runs[name] = dict(events=events, elapsed_sec=perf_counter() - start)
        bundle = summarize(tracks)
        system = bundle["system"]
        if "alt" in bundle:
            runs["alt"] = bundle["alt"]
        system["tracks_df"] = tracks
    else:
        runs = evaluate_track_baselines(path, config_path, summarize=summarize)
        bundle = runs.pop("summary")
        system = bundle["system"]
        if "alt" in bundle:
            runs["alt"] = bundle["alt"]
        tracking_sec = runs.pop("tracking_sec")

    shared = [system, runs["b2"], runs["b3"]]
    if "alt" in runs:
        shared.append(runs["alt"])
    for method in shared:
        method["elapsed_sec"] += tracking_sec

    start = perf_counter()
    if return_details:
        system["confirmed_blobs"] = {}
        events = run_mog2_baseline(path, confirmed_blobs=system["confirmed_blobs"])
    else:
        events = run_mog2_baseline(path)
    runs["b1"] = dict(events=events, elapsed_sec=perf_counter() - start)
    for method in (system, *runs.values()):
        method["fps_proc"] = round(frames / max(method["elapsed_sec"], 1e-4), 2)
    return system, runs
