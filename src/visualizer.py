"""Sunum Odaklı Görselleştirme ve Uçtan Uca Video Pipeline (`src/visualizer.py`)."""

from pathlib import Path
import time
import cv2
import numpy as np

from src.anomalies import detect_all_anomalies
from src.kinematics import compute_kinematics, estimate_fps
from src.preprocess import inspect_video, iter_clean_frames, load_config
from src.roi import compute_roi_and_flow

EVENT_COLORS = {"collision": (25, 25, 255), "near_miss": (0, 215, 255), "wrong_way": (210, 40, 235), "sudden_decel": (0, 130, 255)}
EVENT_PRIORITY = {"collision": 4, "near_miss": 3, "wrong_way": 2, "sudden_decel": 1}
SHORT_CLASS = {"car": "car", "motorcycle": "moto", "truck": "truck", "bus": "bus"}


def _event_display_window(ev):
    """Olayın videoda çok erken görünmemesi için daraltılmış görselleştirme aralığını döner."""
    et = ev["event_type"]
    s, p, e = float(ev["start_sec"]), float(ev["peak_sec"]), float(ev["end_sec"])
    if et == "collision":
        return max(s, p - 0.25), min(max(e, p + 0.80), p + 1.50)
    if et == "near_miss":
        return max(s, p - 0.35), min(max(e, p + 0.60), p + 1.00)
    return s, e + 0.10


def find_project_root(start=None):
    base = Path(start).resolve() if start is not None else Path.cwd().resolve()
    for cand in (base, *base.parents, Path(__file__).resolve().parent.parent):
        if (cand / "src" / "default.yaml").is_file():
            return cand
    raise FileNotFoundError(f"src/default.yaml bulunamadı (konum: {base})")


def run_video_pipeline(video_path, config_path=None, mode="all", verbose=True):
    """Tek videoda Katman 0 -> 5 pipeline'ını RAM üzerinden çalıştırır."""
    vp = Path(video_path).resolve()
    meta = inspect_video(vp)
    if not meta.get("ok"):
        raise RuntimeError(f"Video açılamadı: {vp} ({meta.get('error')})")

    t0 = time.perf_counter()
    if verbose:
        print(f"[Pipeline] İşleniyor: {vp.name} ...")
    from src.detect_track import detect_and_track_video

    frame_size = (int(meta["width"]), int(meta["height"]))
    tracks_df = detect_and_track_video(vp, config_path=config_path)
    fps = estimate_fps(tracks_df) if not tracks_df.empty else float(meta["fps"])
    fps = fps if (np.isfinite(fps) and fps > 0) else 25.0

    kin_df = compute_kinematics(tracks_df, config_path=config_path, fps=fps, frame_size=frame_size)
    roi_df, _ = compute_roi_and_flow(kin_df, config_path=config_path, frame_size=frame_size)
    events = detect_all_anomalies(roi_df, video_id=vp.name, config_path=config_path, video_path=vp, frame_size=frame_size, mode=mode)
    elapsed = max(1e-4, time.perf_counter() - t0)
    n_frames = int(meta["frames"])

    return {
        "video_path": vp, "video_name": vp.name, "frame_size": frame_size, "fps": float(fps),
        "duration_sec": float(meta["duration_sec"]), "n_frames": n_frames, "roi_df": roi_df,
        "events": events, "elapsed_sec": round(elapsed, 3), "fps_proc": round(n_frames / elapsed, 2),
    }


def _draw_pill(img, x, y_bottom, text, bg, fg=(255, 255, 255), scale=0.45, thick=1):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    h, w = img.shape[:2]
    x1, y2 = max(2, min(w - tw - 10, x)), max(th + 8, min(h - 2, y_bottom))
    y1 = y2 - th - 6
    cv2.rectangle(img, (x1, y1), (x1 + tw + 8, y2), bg, -1)
    cv2.putText(img, text, (x1 + 4, y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)
    return y1 - 2


def _draw_corner_box(img, x1, y1, x2, y2, col, thick=2):
    cv2.rectangle(img, (x1, y1), (x2, y2), col, max(1, thick - 1), cv2.LINE_AA)
    cl = max(8, min(20, int(0.22 * min(max(1, x2 - x1), max(1, y2 - y1)))))
    for px, py, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * cl, py), col, thick + 1, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * cl), col, thick + 1, cv2.LINE_AA)


def _draw_legend(canvas, n_active, has_gt=False):
    h, w = canvas.shape[:2]
    if h < 100 or w < 480:
        return
    lx1, ly1, lx2, ly2 = 12, h - 82, 460, h - 10
    ov = canvas.copy()
    cv2.rectangle(ov, (lx1, ly1), (lx2, ly2), (18, 22, 26), -1)
    cv2.addWeighted(ov, 0.70, canvas, 0.30, 0, canvas)
    cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (75, 85, 95), 1)
    for i, (lbl, key) in enumerate((("COLLISION", "collision"), ("NEAR_MISS", "near_miss"), ("WRONG_WAY", "wrong_way"), ("SUDDEN_DECEL", "sudden_decel"))):
        cx = lx1 + 10 + i * 108
        cv2.circle(canvas, (cx + 5, ly1 + 22), 5, EVENT_COLORS[key], -1)
        cv2.putText(canvas, lbl, (cx + 14, ly1 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Aktif Arac: {n_active} | Ok: Yon (0.45s) | v: bl/s, a: bl/s^2{' | Cyan: GT' if has_gt else ''}", (lx1 + 10, ly1 + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (190, 205, 215), 1, cv2.LINE_AA)


# [CANLI OPTICAL FLOW PIP] Aktif çarpışma/near-miss anında sağ altta canlı Farnebäck ısı haritası
def _draw_flow_pip(canvas, prev_gray, curr_gray, ev, sx, sy):
    """Aktif collision/near_miss anında sağ altta canlı Farnebäck ısı haritası gösterir."""
    if prev_gray is None:
        return
    h, w = canvas.shape[:2]
    bx1, by1, bx2, by2 = [int(round(v * s)) for v, s in zip(ev["bbox"], (sx, sy, sx, sy))]
    pw, ph = max(24, int(0.35 * (bx2 - bx1))), max(20, int(0.35 * (by2 - by1)))
    rx1, ry1, rx2, ry2 = max(0, bx1 - pw), max(0, by1 - ph), min(w, bx2 + pw), min(h, by2 + ph)
    px1, py1, px2, py2 = w - 232, h - 136, w - 12, h - 12
    if rx2 - rx1 < 16 or ry2 - ry1 < 16 or px1 < 480 or py1 < 30:
        return
    g0 = cv2.resize(prev_gray[ry1:ry2, rx1:rx2], (160, 96), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(curr_gray[ry1:ry2, rx1:rx2], (160, 96), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 13, 3, 5, 1.2, 0)
    mag = np.hypot(flow[..., 0], flow[..., 1])
    norm = np.clip((mag / max(2.5, float(np.percentile(mag, 98)))) * 255.0, 0, 255).astype(np.uint8)
    canvas[py1:py2, px1:px2] = cv2.resize(cv2.applyColorMap(norm, cv2.COLORMAP_TURBO), (220, 124))
    col = EVENT_COLORS[ev["event_type"]]
    cv2.rectangle(canvas, (px1, py1 - 22), (px2, py1), (18, 22, 26), -1)
    cv2.putText(canvas, "LOCAL FARNEBACK FLOW (DIP)", (px1 + 8, py1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (px1, py1 - 22), (px2, py2), col, 2)


def render_annotated_video(
    result, output_path, config_path=None, target_width=1280, trail_len=22,
    show_normal=True, show_telemetry=True, show_arrows=True, show_flow_pip=True,
    gt_events=None, verbose=True,
):
    """Pipeline sonucundan sunum kalitesinde açıklamalı MP4 dosyası üretir."""
    vp, out_mp4 = Path(result["video_path"]), Path(output_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    prep = load_config("preprocess", config_path)
    roi_df, events = result["roi_df"], result["events"]
    frame_groups = {int(f): g for f, g in roi_df.groupby("frame_idx", sort=False)} if not roi_df.empty else {}

    orig_w, orig_h = result["frame_size"]
    out_w = min(int(target_width), int(orig_w)) & ~1
    out_h = max(2, int(round(out_w * orig_h / float(orig_w)))) & ~1
    sx, sy, dur = out_w / float(orig_w), out_h / float(orig_h), max(1.0, float(result["duration_sec"]))

    has_gt = bool(gt_events)
    hud_h = 70 if has_gt else 62
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(result["fps"]), (out_w, out_h + hud_h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter açılamadı: {out_mp4}")

    trails, prev_gray, written = {}, None, 0
    try:
        for f_idx, t_sec, _dt, bgr in iter_clean_frames(vp, prep["duplicate_diff_thresh"], prep["diff_resize_width"]):
            canvas = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
            curr_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY) if show_flow_pip else None
            active = [e for e in events if (w := _event_display_window(e))[0] <= t_sec <= w[1]]

            tid_evs = {}
            for ev in sorted(active, key=lambda e: EVENT_PRIORITY[e["event_type"]], reverse=True):
                if ev["details"].get("source") != "blind_dip":
                    for tid in ev["track_ids"]:
                        tid_evs.setdefault(int(tid), []).append(ev)

            # 1) Aktif collision / near_miss bölge çerçevesi
            pip_ev = None
            for ev in active:
                if ev["event_type"] in ("collision", "near_miss"):
                    if pip_ev is None or EVENT_PRIORITY[ev["event_type"]] > EVENT_PRIORITY[pip_ev["event_type"]]:
                        pip_ev = ev
                    if ev["details"].get("source") != "blind_dip" and not (-0.25 <= (t_sec - ev["peak_sec"]) <= 0.60):
                        continue
                    col = EVENT_COLORS[ev["event_type"]]
                    bx1, by1, bx2, by2 = [int(round(v * s)) for v, s in zip(ev["bbox"], (sx, sy, sx, sy))]
                    cv2.rectangle(canvas, (bx1 - 8, by1 - 8), (bx2 + 8, by2 + 8), col, 3 if ev["event_type"] == "collision" else 2, cv2.LINE_AA)
                    tag = " [DIP IMPACT]" if ev["details"].get("source") == "blind_dip" else ""
                    fg = (15, 15, 15) if ev["event_type"] == "near_miss" else (255, 255, 255)
                    _draw_pill(canvas, bx1 - 8, by2 + 28, f"{ev['event_type'].upper()}{tag}", col, fg, 0.50, 2)

            # 2) Araç kutuları, yörünge izi, yön oku ve hız/ivme telemetrisi
            grp = frame_groups.get(int(f_idx))
            centers, n_active = {}, 0
            if grp is not None and not grp.empty:
                for r in grp.itertuples(index=False):
                    tid = int(r.track_id)
                    x1, y1, x2, y2 = int(round(r.x1 * sx)), int(round(r.y1 * sy)), int(round(r.x2 * sx)), int(round(r.y2 * sy))
                    gx, gy = int(round(r.gx_smooth * sx)), int(round(r.gy_smooth * sy))
                    centers[tid] = (gx, gy)
                    spd, acc, parked = float(r.speed_norm), float(r.accel_long_norm), bool(r.is_parked)
                    cls_s = SHORT_CLASS.get(str(r.dominant_class), str(r.dominant_class))
                    n_active += int(not parked)

                    elist = tid_evs.get(tid)
                    if elist:
                        col = EVENT_COLORS[elist[0]["event_type"]]
                        pts = trails.setdefault(tid, []); pts.append((gx, gy)); del pts[:-trail_len]
                        if len(pts) >= 2:
                            cv2.polylines(canvas, [np.asarray(pts, np.int32).reshape((-1, 1, 2))], False, col, 3, cv2.LINE_AA)
                        _draw_corner_box(canvas, x1, y1, x2, y2, col, 3)
                        if len(elist) >= 2:
                            cv2.rectangle(canvas, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), EVENT_COLORS[elist[1]["event_type"]], 2, cv2.LINE_AA)
                        cy = _draw_pill(canvas, x1, y1 - 4, f"#{tid} {cls_s} | v:{spd:.1f} a:{acc:+.1f}", (0, 95, 235) if acc <= -1.2 else (25, 30, 36), scale=0.44) if show_telemetry else (y1 - 4)
                        for ev in reversed(elist):
                            cy = _draw_pill(canvas, x1, cy, ev["event_type"].upper(), EVENT_COLORS[ev["event_type"]], (15, 15, 15) if ev["event_type"] == "near_miss" else (255, 255, 255), 0.46, 2)
                    elif show_normal:
                        if parked:
                            cv2.rectangle(canvas, (x1, y1), (x2, y2), (135, 135, 135), 1)
                            cv2.putText(canvas, f"#{tid}", (x1 + 2, max(13, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (165, 165, 165), 1, cv2.LINE_AA)
                        else:
                            ncol = (0, 145, 255) if (bool(r.accel_valid) and acc <= -1.3) else (60, 220, 95)
                            pts = trails.setdefault(tid, []); pts.append((gx, gy)); del pts[:-14]
                            if len(pts) >= 2:
                                cv2.polylines(canvas, [np.asarray(pts, np.int32).reshape((-1, 1, 2))], False, (45, 165, 75), 1, cv2.LINE_AA)
                            _draw_corner_box(canvas, x1, y1, x2, y2, ncol, 2)
                            _draw_pill(canvas, x1, y1 - 3, f"#{tid} {cls_s} v:{spd:.1f} a:{acc:+.1f}" if show_telemetry else f"#{tid} {cls_s}", (22, 28, 34), ncol, 0.40)

                    if show_arrows and (not parked) and spd >= 0.25:
                        dx_p, dy_p = float(r.vx_px) * sx * 0.45, float(r.vy_px) * sy * 0.45
                        nd = float(np.hypot(dx_p, dy_p))
                        if nd >= 4.0:
                            sc_a = float(np.clip(nd, 18.0, 72.0)) / nd
                            cv2.arrowedLine(canvas, (gx, gy), (int(round(gx + dx_p * sc_a)), int(round(gy + dy_p * sc_a))), EVENT_COLORS[elist[0]["event_type"]] if elist else (255, 240, 80), 2, cv2.LINE_AA, tipLength=0.30)

            for ev in active:
                if ev["event_type"] in ("collision", "near_miss") and ev["details"].get("source") != "blind_dip":
                    pts_p = [centers[int(t)] for t in ev["track_ids"] if int(t) in centers]
                    for p1, p2 in zip(pts_p, pts_p[1:]):
                        cv2.line(canvas, p1, p2, EVENT_COLORS[ev["event_type"]], 3, cv2.LINE_AA)

            _draw_legend(canvas, n_active, has_gt=has_gt)
            if show_flow_pip and pip_ev is not None and curr_gray is not None:
                _draw_flow_pip(canvas, prev_gray, curr_gray, pip_ev, sx, sy)
            prev_gray = curr_gray if show_flow_pip else None

            # 3) Üst HUD ve zaman çizelgesi (+ opsiyonel cyan GT şeridi)
            if active:
                top_ev = max(active, key=lambda e: (EVENT_PRIORITY[e["event_type"]], e["score"]))
                hud_bg = EVENT_COLORS[top_ev["event_type"]]
                hud_fg = (15, 15, 15) if top_ev["event_type"] == "near_miss" else (255, 255, 255)
                top_txt = f"ALERT | {vp.name} | t={t_sec:5.2f}s | " + " + ".join(f"{e['event_type'].upper()} (IDs={e['track_ids']})" for e in active)
            else:
                hud_bg, hud_fg, top_txt = (24, 28, 34), (255, 255, 255), f"STATUS: NORMAL | {vp.name} | f={f_idx} | t={t_sec:5.2f}s | Olay: {len(events)}"

            hud = np.full((hud_h, out_w, 3), hud_bg, dtype=np.uint8)
            cv2.putText(hud, top_txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.54, hud_fg, 2, cv2.LINE_AA)
            if has_gt:
                cv2.rectangle(hud, (0, hud_h - 19), (out_w, hud_h - 13), (32, 36, 42), -1)
                for g in gt_events or []:
                    if g.get("start_sec") is not None and np.isfinite(g["start_sec"]):
                        gs, ge = float(g["start_sec"]), float(g["end_sec"]) if (g.get("end_sec") is not None and np.isfinite(g["end_sec"])) else float(g["start_sec"])
                        gx1 = int(np.clip(gs / dur, 0.0, 1.0) * out_w)
                        cv2.rectangle(hud, (gx1, hud_h - 19), (min(out_w, max(gx1 + 8, int(np.clip(ge / dur, 0.0, 1.0) * out_w))), hud_h - 13), (255, 240, 0), -1)

            b1, b2, px = hud_h - 10, hud_h - 2, int(np.clip(t_sec / dur, 0.0, 1.0) * out_w)
            cv2.rectangle(hud, (0, b1), (out_w, b2), (40, 44, 50), -1)
            cv2.rectangle(hud, (0, b1), (px, b2), (110, 125, 140), -1)
            for ev in events:
                ds, de = _event_display_window(ev)
                ex1 = int(np.clip(ds / dur, 0.0, 1.0) * out_w)
                cv2.rectangle(hud, (ex1, b1), (min(out_w, max(ex1 + 6, int(np.clip(de / dur, 0.0, 1.0) * out_w))), b2), EVENT_COLORS[ev["event_type"]], -1)
            cv2.circle(hud, (px, (b1 + b2) // 2), 4, (255, 255, 255), -1)

            writer.write(np.vstack([hud, canvas]))
            written += 1
    finally:
        writer.release()

    if verbose:
        print(f"[OK] Video kaydedildi ({written} kare, {out_mp4.stat().st_size / 1e6:.2f} MB): {out_mp4.name}")
    return out_mp4
