"""Katman 5A & 5B — Birleşik Anomali Olay Motoru (`wrong_way`, `sudden_decel`, `near_miss`, `collision`).

- **Katman 5A (Tekil Araç):** Ters yön (`wrong_way`) ve ani yavaşlama (`sudden_decel`).
- **Katman 5B (Çift-Bazlı & Klasik DIP):** TTC/CPA yaklaşması, olay sonrası momentum takibi,
  trend-artığı lokal OSD, sabit union-bbox (+%20 marj) lokal `Farnebäck Optical Flow` +
  `Sobel` kenar enerjisi ve gece/parlama dedektör-kör kaza kurtarması (`blind_collision`).

Tüm 4 sınıf ortak olay şemasında (`video_id, event_type, start_sec, peak_sec, end_sec,
track_ids, dominant_classes, bbox, score, details`) zaman-konum NMS ile birleştirilerek üretilir.

Kullanım:
    python -m src.anomalies --tracks-csv outputs/dev_02_collision_tracks.csv --video data/dev/dev_02_collision.mp4
    python -m src.anomalies --tracks-csv outputs/dev_03_nearmiss_tracks.csv --video data/dev/dev_03_nearmiss.mp4 --save-json outputs/dev_03_events.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from src.kinematics import compute_kinematics
from src.preprocess import inspect_video, iter_clean_frames, load_preprocess_config
from src.roi import compute_roi_and_flow

DEFAULT_ANOMALIES_CONFIG: dict[str, dict[str, float]] = {
    "wrong_way": {
        "cos_thresh": -0.50,
        "min_duration_sec": 0.70,
        "max_gap_sec": 0.35,
        "min_majority_ratio": 0.55,
        "min_disp_scale": 1.00,
        "merge_gap_sec": 1.50,
        "merge_dist_scale": 3.50,
    },
    "sudden_decel": {
        "accel_thresh": -1.50,
        "min_rel_speed_drop": 0.35,
        "min_speed_prev": 0.80,
        "min_duration_sec": 0.25,
        "max_gap_sec": 1.00,
    },
    "near_miss": {
        "min_scale_px": 24.0,
        "max_pair_dist_bl": 3.50,
        "max_min_dist_bl": 2.00,
        "max_gap_sec": 0.50,
        "ttc_thresh": 1.50,
        "cpa_dist_bl": 0.35,
        "min_closing_speed": 1.00,
        "min_pre_speed_both": 0.45,
        "min_pre_speed_fast": 0.80,
        "max_iou": 0.40,
        "evasive_accel_thresh": -1.20,
        "evasive_rel_drop": 0.40,
        "evasive_min_speed_prev": 0.80,
        "evasive_lat_thresh": 1.80,
        "evasive_turn_deg": 25.0,
        "merge_gap_sec": 2.00,
    },
    "collision": {
        "contact_dist_bl": 0.65,
        "contact_iou": 0.15,
        "contact_iomin": 0.40,
        "min_closing_speed": 0.60,
        "min_rel_speed": 0.70,
        "min_pre_speed_fast": 0.60,
        "post_stop_speed": 0.40,
        "post_collapse_ratio": 0.30,
        "edge_loss_margin_px": 40.0,
        "osd_scale_thresh": 0.18,
        "osd_aspect_thresh": 0.25,
        "dip_of_delta_thresh": 2.50,
        "dip_grad_delta_thresh": 2.00,
        "dip_chaos_thresh": 0.35,
        "merge_gap_sec": 2.50,
    },
    "blind_collision": {
        "min_appear_sec": 2.00,
        "min_track_dur_sec": 1.20,
        "min_cluster_dur_sec": 4.00,
        "single_track_dur_sec": 6.00,
        "max_tail_speed": 0.20,
        "min_in_roi_ratio": 0.60,
        "dip_of_delta_thresh": 6.00,
        "dip_of_mag_thresh": 15.00,
        "dip_grad_delta_thresh": 6.00,
        "dip_chaos_thresh": 0.50,
    },
    "local_dip": {
        "union_pad_ratio": 0.20,
        "blind_pad_ratio": 0.65,
        "max_crop_side_px": 160.0,
        "min_baseline_frames": 3.0,
    },
}


def load_anomalies_config(config_path: str | Path = "configs/default.yaml") -> dict[str, dict[str, float]]:
    """`configs/default.yaml` içinden `anomalies:` bloğunu güvenli varsayılanlarla okur."""
    cfg = {k: dict(v) for k, v in DEFAULT_ANOMALIES_CONFIG.items()}
    path = Path(config_path)
    if not path.is_file():
        return cfg

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = raw.get("anomalies")
    if isinstance(block, dict):
        for section in DEFAULT_ANOMALIES_CONFIG:
            sub = block.get(section)
            if isinstance(sub, dict):
                for key in cfg[section]:
                    if sub.get(key) is not None:
                        cfg[section][key] = float(sub[key])
    return cfg


def _group_intervals(timestamps: np.ndarray, max_gap_sec: float) -> list[tuple[int, int]]:
    """Sıralı zaman dizisini `<= max_gap_sec` boşluk toleransıyla `[start_i, end_i]` dilimlerine böler."""
    n = len(timestamps)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if float(timestamps[i] - timestamps[i - 1]) > max_gap_sec:
            spans.append((start, i - 1))
            start = i
    spans.append((start, n - 1))
    return spans


def _bbox_from_row(row: pd.Series) -> list[float]:
    return [
        round(float(row["x1"]), 1),
        round(float(row["y1"]), 1),
        round(float(row["x2"]), 1),
        round(float(row["y2"]), 1),
    ]


def _bbox_overlap(b1: np.ndarray | list[float], b2: np.ndarray | list[float]) -> tuple[float, float]:
    """İki `[x1, y1, x2, y2]` kutusu için `(IoU, IoMin)` döndürür."""
    ix1, iy1 = max(float(b1[0]), float(b2[0])), max(float(b1[1]), float(b2[1]))
    ix2, iy2 = min(float(b1[2]), float(b2[2])), min(float(b1[3]), float(b2[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = max(1.0, float(b1[2] - b1[0]) * float(b1[3] - b1[1]))
    a2 = max(1.0, float(b2[2] - b2[0]) * float(b2[3] - b2[1]))
    return inter / max(1.0, a1 + a2 - inter), inter / min(a1, a2)


def _angle_diff_deg(angles: np.ndarray) -> float:
    """Geçerli `heading_rad` dizisindeki başlangıca göre maksimum açısal sapmayı (derece) döndürür."""
    valid = angles[np.isfinite(angles)]
    if len(valid) < 2:
        return 0.0
    diffs = np.abs(np.arctan2(np.sin(valid - valid[0]), np.cos(valid - valid[0])))
    return float(np.degrees(np.max(diffs)))


def _expand_clamp_roi(
    box: list[float],
    pad_ratio: float,
    fw: int,
    fh: int,
    min_pad: float = 16.0,
) -> tuple[int, int, int, int]:
    """Kutuyu `pad_ratio` oranında genişletip görüntü sınırlarına kırpar."""
    w, h = max(16.0, box[2] - box[0]), max(16.0, box[3] - box[1])
    px, py = max(min_pad, pad_ratio * w), max(min_pad, pad_ratio * h)
    return (
        max(0, int(np.floor(box[0] - px))),
        max(0, int(np.floor(box[1] - py))),
        min(fw, int(np.ceil(box[2] + px))),
        min(fh, int(np.ceil(box[3] + py))),
    )


# ---------------------------------------------------------------------------
# Katman 5A — Tekil Araç Anomalileri (`wrong_way` & `sudden_decel`)
# ---------------------------------------------------------------------------


def _merge_nearby_wrong_way(events: list[dict[str, Any]], ww_cfg: dict[str, float]) -> list[dict[str, Any]]:
    """Farklı ID'ye bölünmüş ama zaman ve konum olarak uç uca gelen `wrong_way` olaylarını birleştirir."""
    if len(events) <= 1:
        return events

    max_gap = float(ww_cfg["merge_gap_sec"])
    max_dist_mult = float(ww_cfg["merge_dist_scale"])
    ordered = sorted(events, key=lambda e: (e["start_sec"], e["end_sec"]))
    merged: list[dict[str, Any]] = [ordered[0]]

    for ev in ordered[1:]:
        prev = merged[-1]
        gap = float(ev["start_sec"]) - float(prev["end_sec"])
        p_end, c_start = prev["_end_pt"], ev["_start_pt"]
        ref_scale = max(10.0, 0.5 * (float(prev["_scale"]) + float(ev["_scale"])))
        dist = float(np.hypot(c_start[0] - p_end[0], c_start[1] - p_end[1]))

        if gap <= max_gap and dist <= (max_dist_mult * ref_scale):
            prev["end_sec"] = round(max(float(prev["end_sec"]), float(ev["end_sec"])), 2)
            for tid in ev["track_ids"]:
                if tid not in prev["track_ids"]:
                    prev["track_ids"].append(tid)
            for cls_name in ev["dominant_classes"]:
                if cls_name not in prev["dominant_classes"]:
                    prev["dominant_classes"].append(cls_name)
            if float(ev["score"]) > float(prev["score"]):
                prev["peak_sec"] = ev["peak_sec"]
                prev["bbox"] = ev["bbox"]
                prev["score"] = ev["score"]
            prev["details"]["frames"] = int(prev["details"]["frames"]) + int(ev["details"]["frames"])
            prev["details"]["merged_parts"] = int(prev["details"].get("merged_parts", 1)) + 1
            prev["_end_pt"] = ev["_end_pt"]
        else:
            merged.append(ev)
    return merged


def detect_wrong_way_events(
    roi_df: pd.DataFrame,
    video_id: str,
    ww_cfg: dict[str, float],
) -> list[dict[str, Any]]:
    """Katman 4 çıktısından süreklilik + çoğunluk oylaması + yer değiştirme ile `wrong_way` olayları üretir."""
    if roi_df.empty or "flow_cos_sim" not in roi_df.columns:
        return []

    cos_thr = float(ww_cfg["cos_thresh"])
    min_dur = float(ww_cfg["min_duration_sec"])
    max_gap = float(ww_cfg["max_gap_sec"])
    min_ratio = float(ww_cfg["min_majority_ratio"])
    min_disp = float(ww_cfg["min_disp_scale"])

    events: list[dict[str, Any]] = []
    for tid, grp in roi_df.groupby("track_id", sort=True):
        if ("is_parked" in grp.columns and bool(grp["is_parked"].iloc[0])) or (
            "is_short_track" in grp.columns and bool(grp["is_short_track"].iloc[0])
        ):
            continue

        g = grp.sort_values("frame_idx").reset_index(drop=True)
        border = g["is_border_clipped"] if "is_border_clipped" in g.columns else False
        valid_flow = g[(~border) & g["flow_cos_sim"].notna()]
        if valid_flow.empty:
            continue

        ww_rows = valid_flow.loc[valid_flow["in_roi"] & (valid_flow["flow_cos_sim"] <= cos_thr)].reset_index(drop=True)
        if ww_rows.empty:
            continue

        ww_ratio = float(len(ww_rows) / len(valid_flow))
        if ww_ratio < min_ratio or float(valid_flow["flow_cos_sim"].median()) > cos_thr:
            continue

        ts = ww_rows["timestamp_sec"].to_numpy(dtype=float)
        for lo, hi in _group_intervals(ts, max_gap):
            seg = ww_rows.iloc[lo : hi + 1]
            dur = float(seg["timestamp_sec"].iloc[-1] - seg["timestamp_sec"].iloc[0])
            if dur < min_dur:
                continue

            gx = seg["gx_smooth"].to_numpy(dtype=float)
            gy = seg["gy_smooth"].to_numpy(dtype=float)
            med_scale = max(1.0, float(np.median(seg["scale_smooth"].to_numpy(dtype=float))))
            disp_bl = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0]) / med_scale)
            if disp_bl < min_disp:
                continue

            strength = (-seg["flow_cos_sim"].to_numpy(dtype=float)) * seg["flow_confidence"].to_numpy(dtype=float)
            peak_row = seg.iloc[int(np.argmax(strength))]
            med_cos = float(seg["flow_cos_sim"].median())
            med_r = float(seg["flow_confidence"].median())
            score = float(np.clip((-med_cos) * med_r * (0.6 + 0.4 * min(1.0, dur / 2.0)), 0.0, 1.0))

            events.append(
                {
                    "video_id": video_id,
                    "event_type": "wrong_way",
                    "start_sec": round(float(seg["timestamp_sec"].iloc[0]), 2),
                    "peak_sec": round(float(peak_row["timestamp_sec"]), 2),
                    "end_sec": round(float(seg["timestamp_sec"].iloc[-1]), 2),
                    "track_ids": [int(tid)],
                    "dominant_classes": [str(seg["dominant_class"].iloc[0])],
                    "bbox": _bbox_from_row(peak_row),
                    "score": round(score, 4),
                    "details": {
                        "frames": int(len(seg)),
                        "med_cos": round(med_cos, 3),
                        "ww_ratio": round(ww_ratio, 3),
                        "med_R": round(med_r, 3),
                        "disp_bl": round(disp_bl, 2),
                    },
                    "_start_pt": (float(gx[0]), float(gy[0])),
                    "_end_pt": (float(gx[-1]), float(gy[-1])),
                    "_scale": med_scale,
                }
            )

    merged = _merge_nearby_wrong_way(events, ww_cfg)
    for ev in merged:
        ev.pop("_start_pt", None)
        ev.pop("_end_pt", None)
        ev.pop("_scale", None)
    return merged


def detect_sudden_decel_events(
    df: pd.DataFrame,
    video_id: str,
    sd_cfg: dict[str, float],
) -> list[dict[str, Any]]:
    """Katman 3–4 çıktısından bileşik sert fren (ivme + bağıl hız düşüşü + ön hız) olayları üretir."""
    if df.empty:
        return []

    a_thr = float(sd_cfg["accel_thresh"])
    drop_thr = float(sd_cfg["min_rel_speed_drop"])
    v_prev_thr = float(sd_cfg["min_speed_prev"])
    min_dur = float(sd_cfg["min_duration_sec"])
    max_gap = float(sd_cfg["max_gap_sec"])

    events: list[dict[str, Any]] = []
    for tid, grp in df.groupby("track_id", sort=True):
        if ("is_parked" in grp.columns and bool(grp["is_parked"].iloc[0])) or (
            "is_short_track" in grp.columns and bool(grp["is_short_track"].iloc[0])
        ):
            continue

        g = grp.sort_values("frame_idx").reset_index(drop=True)
        mask = (
            g["accel_valid"].astype(bool)
            & (g["accel_long_norm"] <= a_thr)
            & (g["rel_speed_drop"] >= drop_thr)
            & (g["speed_prev_norm"] >= v_prev_thr)
        )
        hard = g.loc[mask].reset_index(drop=True)
        if hard.empty:
            continue

        ts = hard["timestamp_sec"].to_numpy(dtype=float)
        for lo, hi in _group_intervals(ts, max_gap):
            seg = hard.iloc[lo : hi + 1]
            dur = float(seg["timestamp_sec"].iloc[-1] - seg["timestamp_sec"].iloc[0])
            if dur < min_dur:
                continue

            peak_row = seg.iloc[int(np.argmin(seg["accel_long_norm"].to_numpy(dtype=float)))]
            min_accel = float(seg["accel_long_norm"].min())
            max_drop = float(seg["rel_speed_drop"].max())
            max_v_prev = float(seg["speed_prev_norm"].max())
            score = float(np.clip(0.55 * min(1.0, abs(min_accel) / 3.5) + 0.45 * min(1.0, max_drop / 0.85), 0.0, 1.0))

            events.append(
                {
                    "video_id": video_id,
                    "event_type": "sudden_decel",
                    "start_sec": round(float(seg["timestamp_sec"].iloc[0]), 2),
                    "peak_sec": round(float(peak_row["timestamp_sec"]), 2),
                    "end_sec": round(float(seg["timestamp_sec"].iloc[-1]), 2),
                    "track_ids": [int(tid)],
                    "dominant_classes": [str(seg["dominant_class"].iloc[0])],
                    "bbox": _bbox_from_row(peak_row),
                    "score": round(score, 4),
                    "details": {
                        "frames": int(len(seg)),
                        "min_accel": round(min_accel, 3),
                        "max_rel_drop": round(max_drop, 3),
                        "max_speed_prev": round(max_v_prev, 3),
                    },
                }
            )
    return events


def detect_single_vehicle_anomalies(
    roi_df: pd.DataFrame,
    video_id: str = "",
    config: dict[str, dict[str, float]] | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> list[dict[str, Any]]:
    """Tek bir video için Katman 5A (`wrong_way` ve `sudden_decel`) olaylarını üretir."""
    cfg = config if config is not None else load_anomalies_config(config_path)
    events = detect_wrong_way_events(roi_df, video_id, cfg["wrong_way"])
    events.extend(detect_sudden_decel_events(roi_df, video_id, cfg["sudden_decel"]))
    events.sort(key=lambda e: (e["start_sec"], e["event_type"], -e["score"]))
    return events


# ---------------------------------------------------------------------------
# Katman 5B — Çift-Bazlı Etkileşim (`near_miss`, `collision`) & Lokal DIP
# ---------------------------------------------------------------------------


def _mine_pair_candidates(roi_df: pd.DataFrame, nm_cfg: dict[str, float]) -> list[dict[str, Any]]:
    """Kenar/ufuk ve paralel şerit korumalı yaklaşan araç çiftlerini aday pencerelere gruplar."""
    valid = roi_df[~roi_df["is_short_track"].astype(bool)] if "is_short_track" in roi_df.columns else roi_df
    if valid.empty:
        return []

    min_sc = float(nm_cfg["min_scale_px"])
    max_d = float(nm_cfg["max_pair_dist_bl"])
    max_gap = float(nm_cfg["max_gap_sec"])
    pair_rows: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for f_idx, grp in valid.groupby("frame_idx", sort=True):
        if len(grp) < 2:
            continue
        tids = grp["track_id"].to_numpy(dtype=int)
        ts = float(grp["timestamp_sec"].iloc[0])
        gx = grp["gx_smooth"].to_numpy(dtype=float)
        gy = grp["gy_smooth"].to_numpy(dtype=float)
        vx = grp["vx_px"].to_numpy(dtype=float)
        vy = grp["vy_px"].to_numpy(dtype=float)
        sc = np.maximum(1.0, grp["scale_smooth"].to_numpy(dtype=float))
        spd = grp["speed_norm"].to_numpy(dtype=float)
        parked = grp["is_parked"].to_numpy(dtype=bool) if "is_parked" in grp.columns else np.zeros(len(grp), dtype=bool)
        border = (
            grp["is_border_clipped"].to_numpy(dtype=bool)
            if "is_border_clipped" in grp.columns
            else np.zeros(len(grp), dtype=bool)
        )
        in_roi = grp["in_roi"].to_numpy(dtype=bool) if "in_roi" in grp.columns else np.ones(len(grp), dtype=bool)
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)

        n = len(grp)
        for i in range(n):
            if border[i] or sc[i] < min_sc:
                continue
            for j in range(i + 1, n):
                if border[j] or sc[j] < min_sc or (parked[i] and parked[j]) or not (in_roi[i] or in_roi[j]):
                    continue
                s_ij = 0.5 * (sc[i] + sc[j])
                dx, dy = gx[j] - gx[i], gy[j] - gy[i]
                dist_px = float(np.hypot(dx, dy))
                d_norm = dist_px / s_ij
                if d_norm > max_d:
                    continue

                dvx, dvy = vx[j] - vx[i], vy[j] - vy[i]
                rel_v = float(np.hypot(dvx, dvy)) / s_ij
                dot_pv = dx * dvx + dy * dvy
                dv2 = dvx * dvx + dvy * dvy
                v_close = (-dot_pv / max(dist_px, 1e-6)) / s_ij
                if dot_pv < 0.0 and dv2 > 1e-6:
                    t_cpa = -dot_pv / dv2
                    d_cpa = float(np.hypot(dx + t_cpa * dvx, dy + t_cpa * dvy)) / s_ij
                else:
                    t_cpa, d_cpa = 99.0, d_norm

                iou, iomin = _bbox_overlap(boxes[i], boxes[j])
                converging = (0.0 < t_cpa <= 1.8) and (d_cpa <= 0.85) and (v_close >= 0.65)
                contact = ((d_norm <= 1.0) or (iou >= 0.12) or (iomin >= 0.30)) and (v_close >= 0.35) and (rel_v >= 0.65) and (max(spd[i], spd[j]) >= 0.50)
                if not (converging or contact):
                    continue

                key = (int(tids[i]), int(tids[j])) if tids[i] < tids[j] else (int(tids[j]), int(tids[i]))
                pair_rows.setdefault(key, []).append(
                    {
                        "frame_idx": int(f_idx),
                        "t": ts,
                        "d_norm": d_norm,
                        "v_close": v_close,
                        "rel_v": rel_v,
                        "t_cpa": t_cpa,
                        "d_cpa": d_cpa,
                        "iou": iou,
                        "iomin": iomin,
                        "ubox": [
                            min(float(boxes[i][0]), float(boxes[j][0])),
                            min(float(boxes[i][1]), float(boxes[j][1])),
                            max(float(boxes[i][2]), float(boxes[j][2])),
                            max(float(boxes[i][3]), float(boxes[j][3])),
                        ],
                    }
                )

    candidates: list[dict[str, Any]] = []
    for (tid_a, tid_b), recs in pair_rows.items():
        ts_arr = np.array([r["t"] for r in recs], dtype=float)
        for lo, hi in _group_intervals(ts_arr, max_gap):
            seg = recs[lo : hi + 1]
            if len(seg) < 2:
                continue
            peak = min(seg, key=lambda r: (r["d_norm"], -r["iou"]))
            candidates.append(
                {
                    "pair": [tid_a, tid_b],
                    "frames": len(seg),
                    "start_sec": round(seg[0]["t"], 2),
                    "peak_sec": round(peak["t"], 2),
                    "end_sec": round(seg[-1]["t"], 2),
                    "min_d_bl": round(min(r["d_norm"] for r in seg), 3),
                    "min_ttc": round(min(r["t_cpa"] for r in seg), 2),
                    "min_cpa_bl": round(min(r["d_cpa"] for r in seg), 3),
                    "max_v_close": round(max(r["v_close"] for r in seg), 2),
                    "max_rel_v": round(max(r["rel_v"] for r in seg), 2),
                    "max_iou": round(max(r["iou"] for r in seg), 3),
                    "max_iomin": round(max(r["iomin"] for r in seg), 3),
                    "peak_ubox": [round(v, 1) for v in peak["ubox"]],
                    "_seg_uboxes": [r["ubox"] for r in seg if abs(r["t"] - peak["t"]) <= 0.45],
                }
            )
    return candidates


def _enrich_pair_kinematics_osd(
    roi_df: pd.DataFrame,
    candidates: list[dict[str, Any]],
    frame_size: tuple[int, int],
    nm_cfg: dict[str, float],
    col_cfg: dict[str, float],
) -> None:
    """Her çift adayına bileşik kaçınma freni, hızlı araç momentum çöküşü ve trend-artığı OSD ekler."""
    if not candidates:
        return
    fw, fh = float(frame_size[0]), float(frame_size[1])
    edge_m = float(col_cfg["edge_loss_margin_px"])
    t_video_end = float(roi_df["timestamp_sec"].max())
    by_tid = {int(tid): g.sort_values("frame_idx") for tid, g in roi_df.groupby("track_id", sort=False)}

    for c in candidates:
        ga, gb = by_tid.get(c["pair"][0]), by_tid.get(c["pair"][1])
        if ga is None or gb is None:
            continue
        t_pk = float(c["peak_sec"])
        c["classes"] = [str(ga["dominant_class"].iloc[0]), str(gb["dominant_class"].iloc[0])]
        c["any_parked"] = bool(ga["is_parked"].iloc[0]) or bool(gb["is_parked"].iloc[0])

        pre_vs, post_vs, lost_flags, evasive_flags = [], [], [], []
        min_acc, max_drop, max_turn = 0.0, 0.0, 0.0
        osd_sc_max, osd_asp_max = 0.0, 0.0

        for g in (ga, gb):
            t_col = g["timestamp_sec"].to_numpy(dtype=float)
            pre_g = g[(t_col >= t_pk - 1.5) & (t_col <= t_pk - 0.3)]
            post_g = g[(t_col >= t_pk + 0.3) & (t_col <= t_pk + 2.0)]
            pre_v = float(pre_g["speed_norm"].quantile(0.75)) if not pre_g.empty else float(g["speed_norm"].max())
            pre_vs.append(round(pre_v, 2))

            t_lost = False
            if not post_g.empty:
                post_vs.append(round(float(post_g["speed_norm"].median()), 2))
            else:
                post_vs.append(-1.0)
                t_last, last_r = float(t_col[-1]), g.iloc[-1]
                near_edge = (
                    float(last_r["x1"]) <= edge_m
                    or float(last_r["y1"]) <= edge_m
                    or (fw - float(last_r["x2"])) <= edge_m
                    or (fh - float(last_r["y2"])) <= edge_m
                )
                if (t_last <= t_pk + 0.5) and (not near_edge) and (t_video_end - t_last > 1.0):
                    t_lost = True
            lost_flags.append(t_lost)

            # Hareketli araçta bileşik kaçınma freni veya savrulması
            shock_g = g[(t_col >= t_pk - 0.8) & (t_col <= t_pk + 0.6)]
            t_evasive = False
            if not shock_g.empty:
                av = shock_g[shock_g["accel_valid"].astype(bool)]
                if not av.empty:
                    min_acc = min(min_acc, float(av["accel_long_norm"].min()))
                    max_drop = max(max_drop, float(av["rel_speed_drop"].max()))
                    brake_ok = (
                        (av["accel_long_norm"] <= float(nm_cfg["evasive_accel_thresh"]))
                        & (av["rel_speed_drop"] >= float(nm_cfg["evasive_rel_drop"]))
                        & (av["speed_prev_norm"] >= float(nm_cfg["evasive_min_speed_prev"]))
                    ).any()
                    lat_ok = float(np.abs(av["accel_lat_norm"]).max()) >= float(nm_cfg["evasive_lat_thresh"])
                else:
                    brake_ok, lat_ok = False, False
                mv = shock_g[shock_g["speed_norm"] >= 0.30]
                trn = _angle_diff_deg(mv["heading_rad"].to_numpy(dtype=float)) if len(mv) >= 3 else 0.0
                max_turn = max(max_turn, trn)
                swerve_ok = (pre_v >= float(nm_cfg["evasive_min_speed_prev"])) and lat_ok and (trn >= float(nm_cfg["evasive_turn_deg"]))
                t_evasive = bool(brake_ok or swerve_ok)
            evasive_flags.append(t_evasive)

            # Trend-artığı lokal OSD (perspektif büyümesinden etkilenmez)
            nb = g[~g["is_border_clipped"].astype(bool)]
            if len(nb) >= 5:
                w = np.maximum(1.0, (nb["x2"] - nb["x1"]).to_numpy(dtype=float))
                h = np.maximum(1.0, (nb["y2"] - nb["y1"]).to_numpy(dtype=float))
                sc_raw = nb["scale_px"].to_numpy(dtype=float)
                sc_sm = np.maximum(1.0, nb["scale_smooth"].to_numpy(dtype=float))
                asp = w / h
                asp_sm = pd.Series(asp).rolling(9, center=True, min_periods=3).median().to_numpy(dtype=float)
                nb_t = nb["timestamp_sec"].to_numpy(dtype=float)
                win = (nb_t >= t_pk - 0.45) & (nb_t <= t_pk + 0.60)
                if np.any(win):
                    osd_sc_max = max(osd_sc_max, float(np.max(np.abs(sc_raw[win] - sc_sm[win]) / sc_sm[win])))
                    osd_asp_max = max(
                        osd_asp_max,
                        float(np.max(np.abs(np.log(np.maximum(1e-3, asp[win] / np.maximum(1e-3, asp_sm[win])))))),
                    )

        fast_i = 0 if pre_vs[0] >= pre_vs[1] else 1
        fast_pre, fast_post = pre_vs[fast_i], post_vs[fast_i]
        fast_collapsed = lost_flags[fast_i] or (
            fast_post >= 0.0
            and (
                fast_post <= float(col_cfg["post_stop_speed"])
                or (fast_pre >= float(col_cfg["min_pre_speed_fast"]) and (fast_post / fast_pre) <= float(col_cfg["post_collapse_ratio"]))
            )
        )
        c.update(
            {
                "pre_v": pre_vs,
                "post_v": post_vs,
                "fast_collapsed": fast_collapsed,
                "any_evasive": any(evasive_flags),
                "fast_evasive": evasive_flags[fast_i],
                "min_accel": round(min_acc, 2),
                "max_drop": round(max_drop, 2),
                "max_turn_deg": round(max_turn, 1),
                "osd_sc": round(osd_sc_max, 3),
                "osd_asp": round(osd_asp_max, 3),
            }
        )


def _mine_blind_collision_clusters(roi_df: pd.DataFrame, bc_cfg: dict[str, float]) -> list[dict[str, Any]]:
    """Aktif yol içinde video ortasında yeni belirip kalıcı duran araç/enkaz kümelerini çıkarır."""
    if roi_df.empty:
        return []
    t0 = float(roi_df["timestamp_sec"].min())
    min_appear = float(bc_cfg["min_appear_sec"])
    min_dur = float(bc_cfg["min_track_dur_sec"])
    max_tail_v = float(bc_cfg["max_tail_speed"])
    min_roi = float(bc_cfg["min_in_roi_ratio"])
    tracks: list[dict[str, Any]] = []

    for tid, grp in roi_df.groupby("track_id", sort=True):
        g = grp.sort_values("frame_idx")
        t_first, t_last = float(g["timestamp_sec"].iloc[0]), float(g["timestamp_sec"].iloc[-1])
        if (t_first - t0) < min_appear or (t_last - t_first) < min_dur:
            continue
        if float(g["is_border_clipped"].mean()) > 0.30 or float(g["in_roi"].mean()) < min_roi:
            continue

        tail = g.iloc[len(g) // 2 :]
        med_v, tail_v = float(g["speed_norm"].median()), float(tail["speed_norm"].median())
        gx, gy = tail["gx_smooth"].to_numpy(dtype=float), tail["gy_smooth"].to_numpy(dtype=float)
        med_sc = max(1.0, float(np.median(g["scale_smooth"].to_numpy(dtype=float))))
        tail_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0])) / med_sc
        if tail_v <= max_tail_v and tail_disp <= 0.60 and (med_v <= 0.25 or float(g["speed_norm"].quantile(0.90)) >= 0.50):
            tracks.append(
                {
                    "tid": int(tid),
                    "cls": str(g["dominant_class"].iloc[0]),
                    "t_first": round(t_first, 2),
                    "t_last": round(t_last, 2),
                    "cx": float(np.median(gx)),
                    "cy": float(np.median(gy)),
                    "scale": med_sc,
                    "box": [float(g["x1"].median()), float(g["y1"].median()), float(g["x2"].median()), float(g["y2"].median())],
                }
            )

    tracks.sort(key=lambda r: r["t_first"])
    clusters: list[dict[str, Any]] = []
    for tr in tracks:
        placed = False
        for cl in clusters:
            dist = float(np.hypot(tr["cx"] - cl["cx"], tr["cy"] - cl["cy"]))
            if dist <= 3.5 * max(20.0, 0.5 * (tr["scale"] + cl["scale"])) and (tr["t_first"] - cl["t_last"]) <= 4.0:
                cl["tids"].append(tr["tid"])
                cl["classes"].append(tr["cls"])
                cl["t_last"] = max(cl["t_last"], tr["t_last"])
                cl["box"] = [
                    min(cl["box"][0], tr["box"][0]),
                    min(cl["box"][1], tr["box"][1]),
                    max(cl["box"][2], tr["box"][2]),
                    max(cl["box"][3], tr["box"][3]),
                ]
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "tids": [tr["tid"]],
                    "classes": [tr["cls"]],
                    "t_appear": tr["t_first"],
                    "t_last": tr["t_last"],
                    "cx": tr["cx"],
                    "cy": tr["cy"],
                    "scale": tr["scale"],
                    "box": list(tr["box"]),
                }
            )
    return clusters


def _extract_local_dip(
    video_path: str | Path,
    specs: list[dict[str, Any]],
    dip_cfg: dict[str, float],
    prep_cfg: dict[str, Any],
) -> None:
    """Tek bir temiz-kare geçişiyle yalnızca aday bölgelerde Farnebäck Optical Flow + Sobel enerjisi ölçer."""
    if not specs or not Path(video_path).is_file():
        return
    max_side = int(dip_cfg["max_crop_side_px"])
    min_base = int(dip_cfg["min_baseline_frames"])
    global_t_hi = max(s["t_hi"] for s in specs)

    for _f_idx, ts, _dt, frame in iter_clean_frames(
        video_path,
        duplicate_diff_thresh=float(prep_cfg["duplicate_diff_thresh"]),
        diff_resize_width=int(prep_cfg["diff_resize_width"]),
    ):
        if ts > global_t_hi + 0.1:
            break
        gray_full: np.ndarray | None = None
        for s in specs:
            if s["t_lo"] <= ts <= s["t_hi"]:
                if gray_full is None:
                    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rx1, ry1, rx2, ry2 = s["roi"]
                crop = gray_full[ry1:ry2, rx1:rx2]
                ch, cw = crop.shape[:2]
                if max(ch, cw) > max_side:
                    sc = float(max_side) / float(max(ch, cw))
                    crop = cv2.resize(crop, (max(12, int(cw * sc)), max(12, int(ch * sc))), interpolation=cv2.INTER_AREA)
                s["crops"].append((ts, crop))

    for s in specs:
        crops, out = s["crops"], s["target"]
        if len(crops) < 4:
            continue
        prev_flow: np.ndarray | None = None
        prev_grad: np.ndarray | None = None
        base_fd, imp_fd, imp_t, imp_maps = [], [], [], []
        base_gd, imp_gd, base_mag, imp_mag, imp_chaos = [], [], [], [], []

        for k in range(1, len(crops)):
            t_cur, g_cur = crops[k]
            flow = cv2.calcOpticalFlowFarneback(crops[k - 1][1], g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            grad = cv2.magnitude(cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3))
            if prev_flow is not None and prev_grad is not None:
                fd_map = np.hypot(flow[..., 0] - prev_flow[..., 0], flow[..., 1] - prev_flow[..., 1])
                fd = float(np.mean(fd_map))
                gd = float(np.mean(np.abs(grad - prev_grad)))
                m90 = float(np.percentile(mag, 90))
                if s["imp_lo"] <= t_cur <= s["imp_hi"]:
                    imp_fd.append(fd)
                    imp_gd.append(gd)
                    imp_mag.append(m90)
                    imp_t.append(t_cur)
                    imp_maps.append(fd_map)
                    act = mag >= max(0.5, float(np.percentile(mag, 75)))
                    if int(act.sum()) >= 10:
                        r_flow = float(np.hypot(flow[..., 0][act].sum(), flow[..., 1][act].sum()) / max(1e-6, float(mag[act].sum())))
                        imp_chaos.append(1.0 - r_flow)
                elif s["t_lo"] <= t_cur < s["imp_lo"]:
                    base_fd.append(fd)
                    base_gd.append(gd)
                    base_mag.append(m90)
            prev_flow, prev_grad = flow, grad

        if imp_fd and len(base_fd) >= min_base:
            pk_i = int(np.argmax(imp_fd))
            out["of_delta"] = round(imp_fd[pk_i] / max(0.15, float(np.median(base_fd))), 2)
            out["of_mag"] = round(max(imp_mag) / max(0.20, float(np.median(base_mag))), 2)
            out["of_chaos"] = round(max(imp_chaos), 3) if imp_chaos else 0.0
            out["grad_delta"] = round(max(imp_gd) / max(1.0, float(np.median(base_gd))), 2)
            out["dip_peak_sec"] = round(float(imp_t[pk_i]), 2)
            # Tepe darbe karesindeki en yüksek akış enerjisi odağını tam kare koordinatına eşle
            pk_map = imp_maps[pk_i]
            ys, xs = np.where(pk_map >= max(0.5, float(np.percentile(pk_map, 92))))
            if len(xs) >= 8:
                rx1, ry1, rx2, ry2 = s["roi"]
                ch, cw = pk_map.shape[:2]
                sx_r, sy_r = (rx2 - rx1) / float(cw), (ry2 - ry1) / float(ch)
                out["dip_hotspot_bbox"] = [
                    round(rx1 + float(np.percentile(xs, 5)) * sx_r, 1),
                    round(ry1 + float(np.percentile(ys, 5)) * sy_r, 1),
                    round(rx1 + float(np.percentile(xs, 95)) * sx_r, 1),
                    round(ry1 + float(np.percentile(ys, 95)) * sy_r, 1),
                ]


def _merge_pairwise_events(events: list[dict[str, Any]], gap_map: dict[str, float]) -> list[dict[str, Any]]:
    """Aynı türde zaman-konum veya ortak izle çakışan olayları NMS ile birleştirir; `collision`, `near_miss`'i bastırır."""
    if not events:
        return []
    ordered = sorted(events, key=lambda e: (e["event_type"] != "collision", e["start_sec"], -e["score"]))
    kept: list[dict[str, Any]] = []

    for ev in ordered:
        ev_tids = set(ev["track_ids"])
        # Çarpışma tespit edilen pencere ve bölgede fazladan `near_miss` üretme
        if ev["event_type"] == "near_miss":
            suppressed = any(
                k["event_type"] == "collision"
                and (ev["start_sec"] <= k["end_sec"] + 1.5 and ev["end_sec"] >= k["start_sec"] - 1.5)
                and (bool(ev_tids & set(k["track_ids"])) or _bbox_overlap(ev["bbox"], k["bbox"])[0] >= 0.15)
                for k in kept
            )
            if suppressed:
                continue

        max_gap = float(gap_map.get(ev["event_type"], 2.0))
        merged = False
        for prev in kept:
            if prev["event_type"] != ev["event_type"]:
                continue
            time_close = ev["start_sec"] <= prev["end_sec"] + max_gap and ev["end_sec"] >= prev["start_sec"] - max_gap
            share_id = bool(ev_tids & set(prev["track_ids"]))
            box_hit = _bbox_overlap(ev["bbox"], prev["bbox"])[0] >= 0.15
            if time_close and (share_id or box_hit):
                prev["start_sec"] = round(min(float(prev["start_sec"]), float(ev["start_sec"])), 2)
                prev["end_sec"] = round(max(float(prev["end_sec"]), float(ev["end_sec"])), 2)
                for tid, cls_n in zip(ev["track_ids"], ev["dominant_classes"]):
                    if tid not in prev["track_ids"]:
                        prev["track_ids"].append(tid)
                        prev["dominant_classes"].append(cls_n)
                if float(ev["score"]) > float(prev["score"]):
                    prev["peak_sec"] = ev["peak_sec"]
                    prev["bbox"] = ev["bbox"]
                    prev["score"] = ev["score"]
                    prev["details"] = ev["details"]
                merged = True
                break
        if not merged:
            kept.append(ev)

    kept.sort(key=lambda e: (e["start_sec"], e["event_type"], -e["score"]))
    return kept


def detect_pairwise_anomalies(
    roi_df: pd.DataFrame,
    video_id: str,
    cfg: dict[str, dict[str, float]],
    video_path: str | Path | None = None,
    frame_size: tuple[int, int] | None = None,
    config_path: str | Path = "configs/default.yaml",
) -> list[dict[str, Any]]:
    """Katman 5B: TTC/CPA + momentum çöküşü + lokal OSD + lokal Farnebäck/Sobel ile `near_miss` ve `collision` üretir."""
    if roi_df.empty:
        return []
    if frame_size is None:
        frame_size = (max(64, int(np.ceil(roi_df["x2"].max())) + 1), max(64, int(np.ceil(roi_df["y2"].max())) + 1))

    nm_cfg, col_cfg = cfg["near_miss"], cfg["collision"]
    bc_cfg, dip_cfg = cfg["blind_collision"], cfg["local_dip"]
    t_video_end = float(roi_df["timestamp_sec"].max())

    candidates = _mine_pair_candidates(roi_df, nm_cfg)
    _enrich_pair_kinematics_osd(roi_df, candidates, frame_size, nm_cfg, col_cfg)
    blind_clusters = _mine_blind_collision_clusters(roi_df, bc_cfg)

    # Sadece gerçekten çarpışma/near-miss adayı olan pencerelerde lokal DIP çalıştır (hızlı!)
    if video_path is not None and Path(video_path).is_file():
        prep_cfg = load_preprocess_config(config_path)
        specs: list[dict[str, Any]] = []
        for c in candidates:
            contact = (
                c["min_d_bl"] <= float(col_cfg["contact_dist_bl"])
                or c["max_iou"] >= float(col_cfg["contact_iou"])
                or c["max_iomin"] >= float(col_cfg["contact_iomin"])
            )
            if not (contact and c["fast_collapsed"] and max(c["pre_v"]) >= float(col_cfg["min_pre_speed_fast"])):
                continue
            uboxes = c.get("_seg_uboxes") or [c["peak_ubox"]]
            ub = [min(b[0] for b in uboxes), min(b[1] for b in uboxes), max(b[2] for b in uboxes), max(b[3] for b in uboxes)]
            roi = _expand_clamp_roi(ub, float(dip_cfg["union_pad_ratio"]), frame_size[0], frame_size[1])
            if roi[2] - roi[0] >= 12 and roi[3] - roi[1] >= 12:
                t_pk = float(c["peak_sec"])
                specs.append({"roi": roi, "t_lo": max(0.0, t_pk - 1.2), "t_hi": t_pk + 0.8, "imp_lo": t_pk - 0.35, "imp_hi": t_pk + 0.60, "crops": [], "target": c})

        for cl in blind_clusters:
            dur = float(cl["t_last"]) - float(cl["t_appear"])
            persists = (len(cl["tids"]) >= 2 and dur >= float(bc_cfg["min_cluster_dur_sec"])) or (
                dur >= float(bc_cfg["single_track_dur_sec"]) and (t_video_end - float(cl["t_last"])) <= 1.5
            )
            if not persists:
                continue
            roi = _expand_clamp_roi(cl["box"], float(dip_cfg["blind_pad_ratio"]), frame_size[0], frame_size[1], min_pad=65.0)
            if roi[2] - roi[0] >= 16 and roi[3] - roi[1] >= 16:
                ta = float(cl["t_appear"])
                specs.append({"roi": roi, "t_lo": max(0.0, ta - 6.0), "t_hi": ta + 0.6, "imp_lo": max(0.0, ta - 3.5), "imp_hi": ta + 0.5, "crops": [], "target": cl})

        _extract_local_dip(video_path, specs, dip_cfg, prep_cfg)

    raw_events: list[dict[str, Any]] = []
    for c in candidates:
        min_pre, max_pre = min(c["pre_v"]), max(c["pre_v"])
        contact = (
            c["min_d_bl"] <= float(col_cfg["contact_dist_bl"])
            or c["max_iou"] >= float(col_cfg["contact_iou"])
            or c["max_iomin"] >= float(col_cfg["contact_iomin"])
        )
        of_d, of_c, gr_d = float(c.get("of_delta") or 0.0), float(c.get("of_chaos") or 0.0), float(c.get("grad_delta") or 0.0)
        dip_hit = (of_d >= float(col_cfg["dip_of_delta_thresh"]) and gr_d >= float(col_cfg["dip_grad_delta_thresh"])) or (
            of_d >= float(col_cfg["dip_of_delta_thresh"]) + 1.0 and of_c >= float(col_cfg["dip_chaos_thresh"])
        )
        osd_hit = (c["osd_sc"] >= float(col_cfg["osd_scale_thresh"]) or c["osd_asp"] >= float(col_cfg["osd_aspect_thresh"])) and (
            c["max_turn_deg"] >= 25.0 or c["min_accel"] <= -2.0
        )

        # 1) Çift-bazlı çarpışma
        if (
            contact
            and c["max_v_close"] >= float(col_cfg["min_closing_speed"])
            and c["max_rel_v"] >= float(col_cfg["min_rel_speed"])
            and max_pre >= float(col_cfg["min_pre_speed_fast"])
            and c["fast_collapsed"]
            and (dip_hit or osd_hit)
        ):
            dip_s = min(1.0, max(of_d / 6.0, gr_d / 5.0))
            osd_s = min(1.0, max(c["osd_sc"] / 0.30, c["osd_asp"] / 0.40))
            score = float(np.clip(0.45 + 0.35 * max(dip_s, osd_s) + 0.20 * min(1.0, c["max_iou"] / 0.30), 0.0, 1.0))
            raw_events.append(
                {
                    "video_id": video_id,
                    "event_type": "collision",
                    "start_sec": c["start_sec"],
                    "peak_sec": c["peak_sec"],
                    "end_sec": c["end_sec"],
                    "track_ids": list(c["pair"]),
                    "dominant_classes": list(c["classes"]),
                    "bbox": list(c["peak_ubox"]),
                    "score": round(score, 4),
                    "details": {
                        "source": "pairwise",
                        "min_d_bl": c["min_d_bl"],
                        "max_iou": c["max_iou"],
                        "min_accel": c["min_accel"],
                        "osd_sc": c["osd_sc"],
                        "of_delta": c.get("of_delta"),
                        "of_chaos": c.get("of_chaos"),
                        "grad_delta": c.get("grad_delta"),
                    },
                }
            )
            continue

        # 2) Kıl payı atlatma (near_miss): iki araç da hareketli + gerçek yakınlaşma + dar TTC/CPA + bileşik kaçınma
        evasive_ok = c["fast_evasive"] if c["max_iou"] >= 0.15 else c["any_evasive"]
        if (
            not c["any_parked"]
            and min_pre >= float(nm_cfg["min_pre_speed_both"])
            and max_pre >= float(nm_cfg["min_pre_speed_fast"])
            and c["min_d_bl"] <= float(nm_cfg["max_min_dist_bl"])
            and c["max_v_close"] >= float(nm_cfg["min_closing_speed"])
            and c["min_ttc"] <= float(nm_cfg["ttc_thresh"])
            and c["min_cpa_bl"] <= float(nm_cfg["cpa_dist_bl"])
            and c["max_iou"] <= float(nm_cfg["max_iou"])
            and evasive_ok
        ):
            ttc_s = np.clip(1.0 - c["min_ttc"] / max(0.5, float(nm_cfg["ttc_thresh"])), 0.0, 1.0)
            cpa_s = np.clip(1.0 - c["min_cpa_bl"] / max(0.2, float(nm_cfg["cpa_dist_bl"])), 0.0, 1.0)
            ev_s = min(1.0, max(c["max_drop"] / 0.80, abs(c["min_accel"]) / 3.0))
            score = float(np.clip(0.35 * ttc_s + 0.30 * cpa_s + 0.35 * ev_s, 0.0, 1.0))
            raw_events.append(
                {
                    "video_id": video_id,
                    "event_type": "near_miss",
                    "start_sec": c["start_sec"],
                    "peak_sec": c["peak_sec"],
                    "end_sec": c["end_sec"],
                    "track_ids": list(c["pair"]),
                    "dominant_classes": list(c["classes"]),
                    "bbox": list(c["peak_ubox"]),
                    "score": round(score, 4),
                    "details": {
                        "min_ttc": c["min_ttc"],
                        "min_cpa_bl": c["min_cpa_bl"],
                        "max_v_close": c["max_v_close"],
                        "max_iou": c["max_iou"],
                        "min_accel": c["min_accel"],
                        "max_drop": c["max_drop"],
                        "max_turn_deg": c["max_turn_deg"],
                    },
                }
            )

    # 3) Dedektör-kör (gece/parlama/düşük FPS) yol-içi enkaz + lokal DIP çarpışma kurtarması
    for cl in blind_clusters:
        of_d = float(cl.get("of_delta") or 0.0)
        of_m = float(cl.get("of_mag") or 0.0)
        of_c = float(cl.get("of_chaos") or 0.0)
        gr_d = float(cl.get("grad_delta") or 0.0)
        dip_pk = cl.get("dip_peak_sec")
        if (
            dip_pk is not None
            and float(dip_pk) >= 1.5
            and of_d >= float(bc_cfg["dip_of_delta_thresh"])
            and of_m >= float(bc_cfg["dip_of_mag_thresh"])
            and gr_d >= float(bc_cfg["dip_grad_delta_thresh"])
            and of_c >= float(bc_cfg["dip_chaos_thresh"])
        ):
            score = float(np.clip(0.50 + 0.25 * min(1.0, of_d / 15.0) + 0.25 * min(1.0, gr_d / 15.0), 0.0, 1.0))
            hotspot = cl.get("dip_hotspot_bbox")
            ev_box = list(hotspot) if hotspot is not None else [round(v, 1) for v in cl["box"]]
            ev_end = round(min(float(cl["t_last"]), max(float(dip_pk), float(cl["t_appear"])) + 4.0), 2)
            raw_events.append(
                {
                    "video_id": video_id,
                    "event_type": "collision",
                    "start_sec": round(min(float(dip_pk), float(cl["t_appear"])), 2),
                    "peak_sec": round(float(dip_pk), 2),
                    "end_sec": ev_end,
                    "track_ids": list(cl["tids"]),
                    "dominant_classes": list(cl["classes"]),
                    "bbox": ev_box,
                    "score": round(score, 4),
                    "details": {
                        "source": "blind_dip",
                        "t_appear": cl["t_appear"],
                        "of_delta": of_d,
                        "of_mag": of_m,
                        "of_chaos": of_c,
                        "grad_delta": gr_d,
                    },
                }
            )

    return _merge_pairwise_events(
        raw_events,
        {"collision": float(col_cfg["merge_gap_sec"]), "near_miss": float(nm_cfg["merge_gap_sec"])},
    )


def detect_all_anomalies(
    roi_df: pd.DataFrame,
    video_id: str = "",
    config: dict[str, dict[str, float]] | None = None,
    config_path: str | Path = "configs/default.yaml",
    video_path: str | Path | None = None,
    frame_size: tuple[int, int] | None = None,
    mode: str = "all",
) -> list[dict[str, Any]]:
    """Tek bir video için tüm 4 anomali sınıfını (5A + 5B) ortak şemada birleştirir."""
    cfg = config if config is not None else load_anomalies_config(config_path)
    events: list[dict[str, Any]] = []
    if mode in ("all", "single"):
        events.extend(detect_single_vehicle_anomalies(roi_df, video_id=video_id, config=cfg))
    if mode in ("all", "pairwise"):
        events.extend(
            detect_pairwise_anomalies(
                roi_df,
                video_id=video_id,
                cfg=cfg,
                video_path=video_path,
                frame_size=frame_size,
                config_path=config_path,
            )
        )
    events.sort(key=lambda e: (e["start_sec"], e["event_type"], -e["score"]))
    return events


def events_to_dataframe(events: list[dict[str, Any]]) -> pd.DataFrame:
    """Olay listesini düz CSV-dostu DataFrame'e dönüştürür."""
    cols = [
        "video_id",
        "event_type",
        "start_sec",
        "peak_sec",
        "end_sec",
        "track_ids",
        "dominant_classes",
        "bbox",
        "score",
        "details",
    ]
    if not events:
        return pd.DataFrame(columns=cols)
    rows = [
        {
            **ev,
            "track_ids": json.dumps(ev["track_ids"]),
            "dominant_classes": json.dumps(ev["dominant_classes"]),
            "bbox": json.dumps(ev["bbox"]),
            "details": json.dumps(ev["details"], ensure_ascii=False),
        }
        for ev in events
    ]
    return pd.DataFrame(rows, columns=cols)


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası (`python -m src.anomalies`)."""
    parser = argparse.ArgumentParser(description="Katman 5A+5B: Birleşik Anomali Olay Motoru (4 Sınıf)")
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--roi-csv", type=str, help="`src.roi` çıktı CSV dosyası")
    src_grp.add_argument("--tracks-csv", type=str, help="`src.detect_track` CSV'si (Katman 3+4 otomatik çalışır)")
    parser.add_argument("--video", type=str, default=None, help="Çözünürlük ve lokal Farnebäck/Sobel DIP için video yolu")
    parser.add_argument("--video-id", type=str, default=None, help="Olay kaydında kullanılacak video adı")
    parser.add_argument("--roi-json", type=str, default=None, help="Opsiyonel manuel çokgen ROI JSON yolu")
    parser.add_argument("--mode", choices=("all", "single", "pairwise"), default="all", help="Çalıştırılacak anomali katmanı")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--save-json", type=str, default=None, help="Opsiyonel çıktı JSON yolu")
    parser.add_argument("--save-csv", type=str, default=None, help="Opsiyonel çıktı CSV yolu")
    args = parser.parse_args(argv)

    frame_size: tuple[int, int] | None = None
    if args.video:
        meta = inspect_video(args.video, check_duplicates=False)
        if meta.get("ok"):
            frame_size = (int(meta["width"]), int(meta["height"]))

    if args.roi_csv:
        roi_df = pd.read_csv(args.roi_csv)
        default_vid = Path(args.video).name if args.video else Path(args.roi_csv).stem
    else:
        tracks_df = pd.read_csv(args.tracks_csv)
        kin_df = compute_kinematics(tracks_df, config_path=args.config, frame_size=frame_size)
        roi_df, _ = compute_roi_and_flow(
            kin_df, config_path=args.config, frame_size=frame_size, roi_json=args.roi_json
        )
        default_vid = Path(args.video).name if args.video else Path(args.tracks_csv).stem

    video_id = args.video_id or default_vid
    events = detect_all_anomalies(
        roi_df,
        video_id=video_id,
        config_path=args.config,
        video_path=args.video,
        frame_size=frame_size,
        mode=args.mode,
    )

    print(f"[OK] {video_id} | mod={args.mode} | toplam_olay={len(events)}")
    for ev in events:
        print(
            f"   - {ev['event_type']:<12s} | t={ev['start_sec']:>5.2f}–{ev['end_sec']:>5.2f}s "
            f"(peak={ev['peak_sec']:>5.2f}s) | IDs={ev['track_ids']} {ev['dominant_classes']} | "
            f"score={ev['score']:.3f} | {ev['details']}"
        )

    if args.save_json:
        out_j = Path(args.save_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[JSON] Kaydedildi: {out_j}")

    if args.save_csv:
        out_c = Path(args.save_csv)
        out_c.parent.mkdir(parents=True, exist_ok=True)
        events_to_dataframe(events).to_csv(out_c, index=False, encoding="utf-8")
        print(f"[CSV] Kaydedildi: {out_c}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
