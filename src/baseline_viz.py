
"""Synchronized comparison of four methods on the same decoded frames."""

import math
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from src.baselines import _blobs, evaluate_all_baselines


# [BASELINE: 4-WAY VISUALIZER]
RED, CYAN, WHITE = (55, 60, 255), (255, 235, 30), (245, 245, 245)
COLORS = {
    "anomaly": RED,
    "collision": RED,
    "near_miss": (15, 235, 255),
    "sudden_decel": (0, 135, 255),
    "wrong_way": (245, 90, 205),
}
NAMES = (
    "MOG2 + Blob",
    "Isolation Forest",
    "Simple YOLO + IoU",
    "Proposed System (Ours)",
)


def _text(image, label, x, y, color=WHITE, scale=0.43):
    for ink, width in [((18, 15, 12), 3), (color, 1)]:
        cv2.putText(
            image, label, (x, y),
            cv2.FONT_HERSHEY_SIMPLEX, scale,
            ink, width, cv2.LINE_AA
        )


def _vehicles(panel, group, active, scale, method):
    neutral = (190, 196, 202)
    by_id, pairs, centers = {}, [], {}

    for event in active:
        kind = str(event.get("event_type") or "unknown")
        color = COLORS.get(kind, neutral)
        ids = event.get("track_ids")

        if isinstance(ids, np.ndarray):
            ids = ids.tolist()

        if isinstance(ids, (list, tuple, set)):
            ids = [
                int(t) for t in ids
                if isinstance(
                    t, (int, float, np.integer, np.floating)
                )
                and math.isfinite(t)
                and float(t).is_integer()
            ]

            for tid in ids:
                by_id.setdefault(tid, set()).add(kind)

            if (
                kind in ("collision", "near_miss")
                and len(ids) == 2
                and ids[0] != ids[1]
            ):
                pairs.append((ids[0], ids[1], color))

        if method == 3 and event.get("bbox") is not None:
            box = np.asarray(event["bbox"], dtype=float)
            if box.shape == (4,) and np.isfinite(box).all():
                x, y, r, b = np.rint(box * scale).astype(int)
                cv2.rectangle(panel, (x, y), (r, b), color, 2)

    if group is None:
        return

    for row in group.itertuples(index=False):
        tid = int(row.track_id)
        kinds = by_id.get(tid, set())

        x, y, r, b = [
            round(v * scale)
            for v in (row.x1, row.y1, row.x2, row.y2)
        ]

        centers[tid] = ((x + r) // 2, (y + b) // 2)

        color = neutral
        for pad, kind in enumerate(sorted(kinds) or [None]):
            color = COLORS.get(kind, color)
            cv2.rectangle(
                panel,
                (x - pad * 2, y - pad * 2),
                (r + pad * 2, b + pad * 2),
                color,
                2 if kinds else 1
            )

        label = f"#{tid}" + (
            " OUTLIER" if method == 1 and kinds else ""
        )
        _text(panel, label, x, max(12, y - 3), color, 0.37)

        if method == 3 and not getattr(row, "is_parked", False):
            vx = getattr(row, "vx_px", 0)
            vy = getattr(row, "vy_px", 0)
            speed = math.hypot(vx, vy)

            if math.isfinite(speed) and speed > 0:
                center = ((x + r) // 2, b)
                tip = (
                    center[0] + round(22 * vx / speed),
                    b + round(22 * vy / speed)
                )
                cv2.arrowedLine(
                    panel, center, tip,
                    color if kinds else CYAN,
                    2, tipLength=0.3
                )

    for first, second, color in pairs:
        if first in centers and second in centers:
            cv2.line(
                panel, centers[first], centers[second],
                color, 2, cv2.LINE_AA
            )


def _foreground(panel, mask, kernel, confirmed, scale):
    contours = []
    blobs = _blobs(mask, kernel, contours)

    small = cv2.resize(
        mask, panel.shape[1::-1],
        interpolation=cv2.INTER_NEAREST
    )

    pixels = small == 255
    panel[pixels] = (
        panel[pixels] * 0.6 + np.array(CYAN) * 0.4
    )

    for i, (area, (x, y)) in enumerate(blobs):
        color = RED if i in confirmed else CYAN
        contour = np.rint(contours[i] * scale).astype(np.int32)

        cv2.drawContours(
            panel, [contour], 0,
            color, 3 if i in confirmed else 1
        )

        _text(
            panel, f"{area:.0f} px2",
            round(x * scale), round(y * scale),
            color, 0.37
        )


def _timeline(canvas, index, count, fps, gt):
    width = canvas.shape[1]
    end = max(1, count - 1)
    y = canvas.shape[0] - 19

    x = lambda frame: (
        16 + round(
            (width - 32) * min(1, max(0, frame / end))
        )
    )

    _text(
        canvas,
        f"{index/fps:06.2f} / {count/fps:.2f} s"
        f"     FRAME {index+1} / {count}",
        16, y - 17
    )

    cv2.line(
        canvas, (16, y), (width - 16, y),
        (84, 72, 62), 4
    )

    cv2.line(
        canvas, (16, y), (x(index), y),
        (135, 219, 95), 4
    )

    if gt:
        _text(canvas, "GROUND TRUTH", width - 145, y - 17, CYAN)

        for event in gt:
            a = x(event["start_sec"] * fps)
            b = x(event["end_sec"] * fps)
            cv2.line(canvas, (a, y + 9), (b, y + 9), CYAN, 5)

    cv2.circle(canvas, (x(index), y), 5, WHITE, -1)


def render_baseline_comparison_video(
    video_path,
    output_path=None,
    config_path=None,
    gt_events=None,
    target_width=1280,
    system_label=None,
):
    """Write a four-way H.264 MP4 and return its path and per-method counts."""

    import av

    path = Path(video_path)
    output = Path(
        output_path
        or f"outputs/videos/baselines/{path.stem}_4way.mp4"
    )

    if (
        output.resolve() == path.resolve()
        or target_width < 960
        or target_width % 2
    ):
        raise ValueError(
            "Use a separate output file and an even width of at least 960."
        )

    label = system_label or (
        "Proposed System (v1)"
        if config_path and Path(config_path).stem.lower() == "v1"
        else "Proposed System (v2)"
    )
    names = (*NAMES[:3], label)

    system, runs = evaluate_all_baselines(
        path, config_path, return_details=True
    )

    methods = [
        runs["b1"],
        runs["b2"],
        runs["b3"],
        system
    ]

    groups = [
        dict(tuple(df.groupby("frame_idx"))) if not df.empty else {}
        for df in (system["tracks_df"], system["roi_df"])
    ]

    count = system["n_frames"]
    w = target_width // 2
    scale = w / system["frame_size"][0]
    h = round(system["frame_size"][1] * scale)
    header = 46

    # Replay the same background model to avoid storing masks for the entire video.
    model = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(path))

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError(f"Invalid video metadata: {path}")

        with av.open(str(output), "w") as container:
            stream = container.add_stream(
                "libx264",
                rate=Fraction(fps).limit_denominator(1000000)
            )

            stream.width = target_width
            stream.height = 2 * (h + header) + 60
            stream.pix_fmt = "yuv420p"
            stream.options = {
                "preset": "veryfast",
                "crf": "19"
            }

            for index in range(count):
                ok, frame = capture.read()

                if not ok:
                    raise OSError(
                        f"Cannot decode frame {index} of {path}"
                    )

                time = index / fps

                base = cv2.resize(
                    frame, (w, h),
                    interpolation=cv2.INTER_AREA
                )

                canvas = np.full(
                    (stream.height, target_width, 3),
                    (34, 25, 18),
                    np.uint8
                )

                for i, method in enumerate(methods):
                    active = [
                        e for e in method["events"]
                        if e["start_sec"] - 1e-6
                        <= time
                        <= e["end_sec"] + 1e-6
                    ]

                    x, y = (
                        (i % 2) * w,
                        (i // 2) * (h + header)
                    )

                    status = "ALERT" if active else "NORMAL"

                    _text(
                        canvas, names[i],
                        x + 12, y + 18,
                        WHITE, 0.51
                    )

                    counts = (
                        f"{status}   ACTIVE {len(active)}"
                        f"   TOTAL {len(method['events'])}"
                    )

                    text_width = cv2.getTextSize(
                        counts,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43, 1
                    )[0][0]

                    _text(
                        canvas, counts,
                        x + w - text_width - 12,
                        y + 18,
                        RED if active else CYAN
                    )

                    labels = sorted({
                        str(e.get("event_type") or "unknown").upper()
                        for e in active
                    })

                    _text(
                        canvas,
                        "  /  ".join(labels) or "-",
                        x + 12, y + 37,
                        WHITE, 0.38
                    )

                    panel = canvas[
                        y + header:y + header + h,
                        x:x + w
                    ]

                    panel[:] = base

                    if i == 0:
                        if index < math.ceil(2 * fps):
                            model.apply(frame)
                            _text(panel, "WARM-UP", 12, 22)
                        else:
                            mask = model.apply(
                                frame,
                                learningRate=1 / model.getHistory()
                            )

                            _foreground(
                                panel,
                                mask,
                                kernel,
                                system["confirmed_blobs"].get(index, []),
                                scale
                            )
                    else:
                        _vehicles(
                            panel,
                            groups[int(i == 3)].get(index),
                            active,
                            scale,
                            i
                        )

                _timeline(canvas, index, count, fps, gt_events)

                # Encode the current frame and mux every returned packet.
                video_frame = av.VideoFrame.from_ndarray(
                    canvas, format="bgr24"
                )

                for packet in stream.encode(video_frame):
                    container.mux(packet)

            # Flush the encoder and mux all remaining packets.
            for packet in stream.encode():
                container.mux(packet)

    finally:
        capture.release()

    return output, {
        name: len(method["events"])
        for name, method in zip(names, methods)
    }
