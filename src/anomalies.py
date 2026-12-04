"""Katman 5A — Tekil Araç Anomalileri: Ters Yön (`wrong_way`) ve Ani Yavaşlama (`sudden_decel`).

Katman 3 (`src/kinematics.py`) ve Katman 4 (`src/roi.py`) çıktılarından süreklilik,
çoğunluk oylaması, minimum yer değiştirme ve zaman-konum birleştirmesiyle ortak olay
şemasında (`video_id, event_type, start_sec, peak_sec, end_sec, track_ids,
dominant_classes, bbox, score, details`) zaman damgalı anomaliler üretir.

Kullanım:
    python -m src.anomalies --roi-csv outputs/dev_04_roi.csv --video-id dev_04_wrongway.mp4
    python -m src.anomalies --tracks-csv outputs/dev_05_decel_tracks.csv --video data/dev/dev_05_decel.mp4 --save-json outputs/dev_05_events.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.kinematics import compute_kinematics
from src.preprocess import inspect_video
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
        for section in ("wrong_way", "sudden_decel"):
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
        p_end = prev["_end_pt"]
        c_start = ev["_start_pt"]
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

        ww_mask = valid_flow["in_roi"] & (valid_flow["flow_cos_sim"] <= cos_thr)
        ww_rows = valid_flow.loc[ww_mask].reset_index(drop=True)
        if ww_rows.empty:
            continue

        ww_ratio = float(len(ww_rows) / len(valid_flow))
        track_med_cos = float(valid_flow["flow_cos_sim"].median())
        if ww_ratio < min_ratio or track_med_cos > cos_thr:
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

            # En güçlü an: (-flow_cos_sim) * flow_confidence maksimumu
            strength = (-seg["flow_cos_sim"].to_numpy(dtype=float)) * seg["flow_confidence"].to_numpy(dtype=float)
            peak_row = seg.iloc[int(np.argmax(strength))]
            med_cos = float(seg["flow_cos_sim"].median())
            med_r = float(seg["flow_confidence"].median())
            dur_factor = min(1.0, dur / 2.0)
            score = float(np.clip((-med_cos) * med_r * (0.6 + 0.4 * dur_factor), 0.0, 1.0))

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

            peak_idx = int(np.argmin(seg["accel_long_norm"].to_numpy(dtype=float)))
            peak_row = seg.iloc[peak_idx]
            min_accel = float(seg["accel_long_norm"].min())
            max_drop = float(seg["rel_speed_drop"].max())
            max_v_prev = float(seg["speed_prev_norm"].max())

            # Normalize skor (0..1): ivme şiddeti + bağıl hız düşüşü
            a_score = min(1.0, abs(min_accel) / 3.5)
            d_score = min(1.0, max_drop / 0.85)
            score = float(np.clip(0.55 * a_score + 0.45 * d_score, 0.0, 1.0))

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
    """Tek bir video için `wrong_way` ve `sudden_decel` olaylarını ortak şemada birleştirir."""
    cfg = config if config is not None else load_anomalies_config(config_path)
    events = detect_wrong_way_events(roi_df, video_id, cfg["wrong_way"])
    events.extend(detect_sudden_decel_events(roi_df, video_id, cfg["sudden_decel"]))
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
    parser = argparse.ArgumentParser(description="Katman 5A: Tekil Araç Anomalileri (wrong_way & sudden_decel)")
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--roi-csv", type=str, help="`src.roi` çıktı CSV dosyası")
    src_grp.add_argument("--tracks-csv", type=str, help="`src.detect_track` CSV'si (Katman 3+4 otomatik çalışır)")
    parser.add_argument("--video", type=str, default=None, help="Çözünürlük ve video_id için opsiyonel video yolu")
    parser.add_argument("--video-id", type=str, default=None, help="Olay kaydında kullanılacak video adı")
    parser.add_argument("--roi-json", type=str, default=None, help="Opsiyonel manuel çokgen ROI JSON yolu")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--save-json", type=str, default=None, help="Opsiyonel çıktı JSON yolu")
    parser.add_argument("--save-csv", type=str, default=None, help="Opsiyonel çıktı CSV yolu")
    args = parser.parse_args(argv)

    if args.roi_csv:
        roi_df = pd.read_csv(args.roi_csv)
        default_vid = Path(args.video).name if args.video else Path(args.roi_csv).stem
    else:
        frame_size: tuple[int, int] | None = None
        if args.video:
            meta = inspect_video(args.video, check_duplicates=False)
            if meta.get("ok"):
                frame_size = (int(meta["width"]), int(meta["height"]))
        tracks_df = pd.read_csv(args.tracks_csv)
        kin_df = compute_kinematics(tracks_df, config_path=args.config, frame_size=frame_size)
        roi_df, _ = compute_roi_and_flow(
            kin_df, config_path=args.config, frame_size=frame_size, roi_json=args.roi_json
        )
        default_vid = Path(args.video).name if args.video else Path(args.tracks_csv).stem

    video_id = args.video_id or default_vid
    events = detect_single_vehicle_anomalies(roi_df, video_id=video_id, config_path=args.config)

    print(f"[OK] {video_id} | toplam_olay={len(events)}")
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
