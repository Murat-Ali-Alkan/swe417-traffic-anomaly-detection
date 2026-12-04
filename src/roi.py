"""Katman 4 — Otomatik Aktif Yol Maskesi (DIP Morfoloji), Park Filtresi ve LOTO Akış Alanı.

Karar 009 mimarisi:
- Varsayılan (sıfır ayar): Hareketli araç yörüngelerinden `cv2.morphologyEx(MORPH_CLOSE)` +
  `cv2.dilate` ile otomatik aktif yol maskesi (`in_roi`), park/kısa-iz filtreleri ve
  Leave-One-Track-Out (LOTO) perspektife duyarlı akış yönü haritası (`expected_heading_rad`,
  `flow_confidence`, `flow_cos_sim`).
- Opsiyonel override: `configs/roi/<video>.json` verilirse `cv2.pointPolygonTest` ile çokgen
  `active_zone` ve şerit yön vektörlerini uygular.

Kullanım:
    python -m src.roi --kinematics-csv outputs/dev_04_kinematics.csv --video data/dev/dev_04_wrongway.mp4
    python -m src.roi --kinematics-csv outputs/dev_04_kinematics.csv --video data/dev/dev_04_wrongway.mp4 --save-csv outputs/dev_04_roi.csv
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
from scipy.spatial import cKDTree
import yaml

from src.preprocess import inspect_video

DEFAULT_ROI_CONFIG: dict[str, Any] = {
    "parked_max_net_disp_scale": 0.80,
    "parked_max_p95_speed": 0.25,
    "min_track_duration_sec": 0.50,
    "road_disk_scale_ratio": 0.50,
    "flow_min_speed": 0.20,
    "flow_radius_scale_mult": 1.15,
    "flow_min_radius_px": 10.0,
    "flow_max_radius_ratio": 0.12,
    "flow_min_neighbor_tracks": 2,
    "flow_min_consistency": 0.75,
    "wrong_way_cos_thresh": -0.50,
}

ROI_EXTRA_COLUMNS: list[str] = [
    "is_parked",
    "is_short_track",
    "in_roi",
    "roi_source",
    "expected_heading_rad",
    "flow_confidence",
    "flow_cos_sim",
    "flow_neighbor_tracks",
]


def load_roi_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """`configs/default.yaml` içinden `roi:` bloğunu güvenli varsayılanlarla okur."""
    cfg = dict(DEFAULT_ROI_CONFIG)
    path = Path(config_path)
    if not path.is_file():
        return cfg

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = raw.get("roi")
    if isinstance(block, dict):
        for key in (
            "parked_max_net_disp_scale",
            "parked_max_p95_speed",
            "min_track_duration_sec",
            "road_disk_scale_ratio",
            "flow_min_speed",
            "flow_radius_scale_mult",
            "flow_min_radius_px",
            "flow_max_radius_ratio",
            "flow_min_consistency",
            "wrong_way_cos_thresh",
        ):
            if block.get(key) is not None:
                cfg[key] = float(block[key])
        if block.get("flow_min_neighbor_tracks") is not None:
            cfg["flow_min_neighbor_tracks"] = int(block["flow_min_neighbor_tracks"])
    return cfg


def load_roi_json(roi_json_path: str | Path | None) -> dict[str, Any] | None:
    """Opsiyonel manuel çokgen ROI JSON dosyasını (`active_zone`, `lanes`) okur."""
    if not roi_json_path:
        return None
    path = Path(roi_json_path)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def detect_parked_tracks(kin_df: pd.DataFrame, cfg: dict[str, Any]) -> set[int]:
    """Baştan sona neredeyse hiç yer değiştirmeyen (park/durağan) `track_id` kümesini döndürür."""
    max_disp = float(cfg["parked_max_net_disp_scale"])
    max_p95 = float(cfg["parked_max_p95_speed"])
    parked: set[int] = set()
    for tid, grp in kin_df.groupby("track_id", sort=False):
        g = grp.sort_values("frame_idx")
        gx = g["gx_smooth"].to_numpy(dtype=float)
        gy = g["gy_smooth"].to_numpy(dtype=float)
        med_scale = max(1.0, float(np.median(g["scale_smooth"].to_numpy(dtype=float))))
        net_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0]))
        p95_speed = float(np.percentile(g["speed_norm"].to_numpy(dtype=float), 95))
        if (net_disp / med_scale) < max_disp and p95_speed < max_p95:
            parked.add(int(tid))
    return parked


def detect_short_tracks(kin_df: pd.DataFrame, cfg: dict[str, Any]) -> set[int]:
    """Yaşam süresi `min_track_duration_sec` altında kalan kısa gürültü izlerini döndürür."""
    min_dur = float(cfg["min_track_duration_sec"])
    short: set[int] = set()
    for tid, grp in kin_df.groupby("track_id", sort=False):
        dur = float(grp["timestamp_sec"].max() - grp["timestamp_sec"].min())
        if dur < min_dur:
            short.add(int(tid))
    return short


def build_active_road_mask(
    kin_df: pd.DataFrame,
    frame_size: tuple[int, int],
    excluded_ids: set[int],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Hareketli araç izlerinden klasik DIP morfolojisi (`MORPH_CLOSE` + `dilate`) ile yol maskesi üretir."""
    width, height = int(frame_size[0]), int(frame_size[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    min_speed = float(cfg["flow_min_speed"])
    disk_ratio = float(cfg["road_disk_scale_ratio"])

    moving = kin_df[(~kin_df["track_id"].isin(excluded_ids)) & (kin_df["speed_norm"] >= min_speed)]
    if moving.empty:
        return mask

    xs = np.clip(np.round(moving["gx_smooth"].to_numpy(dtype=float)).astype(int), 0, width - 1)
    ys = np.clip(np.round(moving["gy_smooth"].to_numpy(dtype=float)).astype(int), 0, height - 1)
    max_r = max(8, int(min(width, height) * 0.08))
    radii = np.clip(np.round(moving["scale_smooth"].to_numpy(dtype=float) * disk_ratio).astype(int), 4, max_r)
    for x, y, r in zip(xs, ys, radii):
        cv2.circle(mask, (int(x), int(y)), int(r), 255, thickness=-1)

    close_k = max(15, int(round(min(width, height) * 0.035)) | 1)
    dilate_k = max(7, int(round(min(width, height) * 0.012)) | 1)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    )
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)))
    return mask


def compute_loto_flow(
    kin_df: pd.DataFrame,
    width: int,
    excluded_ids: set[int],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leave-One-Track-Out perspektife duyarlı yerel akış yönü, tutarlılık R ve kosinüs benzerliği."""
    n = len(kin_df)
    exp_heading = np.full(n, np.nan, dtype=float)
    flow_conf = np.zeros(n, dtype=float)
    flow_cos = np.full(n, np.nan, dtype=float)
    n_neighbors = np.zeros(n, dtype=int)

    min_speed = float(cfg["flow_min_speed"])
    r_mult = float(cfg["flow_radius_scale_mult"])
    min_r = float(cfg["flow_min_radius_px"])
    max_r = float(width) * float(cfg["flow_max_radius_ratio"])
    min_nb = int(cfg["flow_min_neighbor_tracks"])
    min_cons = float(cfg["flow_min_consistency"])

    border = (
        kin_df["is_border_clipped"].to_numpy(dtype=bool)
        if "is_border_clipped" in kin_df.columns
        else np.zeros(n, dtype=bool)
    )
    valid_ref_mask = (
        (~kin_df["track_id"].isin(excluded_ids).to_numpy(dtype=bool))
        & (~border)
        & (kin_df["speed_norm"].to_numpy(dtype=float) >= min_speed)
        & kin_df["heading_rad"].notna().to_numpy(dtype=bool)
    )
    ref_df = kin_df.loc[valid_ref_mask]
    if ref_df.empty:
        return exp_heading, flow_conf, flow_cos, n_neighbors

    ref_sub = ref_df.iloc[::3] if len(ref_df) > 1500 else ref_df
    ref_pts = ref_sub[["gx_smooth", "gy_smooth"]].to_numpy(dtype=float)
    ref_tids = ref_sub["track_id"].to_numpy(dtype=int)
    ref_h = ref_sub["heading_rad"].to_numpy(dtype=float)
    ref_ux, ref_uy = np.cos(ref_h), np.sin(ref_h)
    tree = cKDTree(ref_pts)

    gx_all = kin_df["gx_smooth"].to_numpy(dtype=float)
    gy_all = kin_df["gy_smooth"].to_numpy(dtype=float)
    sc_all = kin_df["scale_smooth"].to_numpy(dtype=float)
    tid_all = kin_df["track_id"].to_numpy(dtype=int)
    h_all = kin_df["heading_rad"].to_numpy(dtype=float)

    for i in np.flatnonzero(valid_ref_mask):
        radius = float(np.clip(sc_all[i] * r_mult, min_r, max_r))
        idxs = tree.query_ball_point((gx_all[i], gy_all[i]), r=radius)
        if not idxs:
            continue

        idxs_arr = np.asarray(idxs, dtype=int)
        other_mask = ref_tids[idxs_arr] != tid_all[i]
        if not np.any(other_mask):
            continue

        o_idx = idxs_arr[other_mask]
        o_tids = ref_tids[o_idx]
        uniq_tids = np.unique(o_tids)
        n_neighbors[i] = len(uniq_tids)
        if len(uniq_tids) < min_nb:
            continue

        dx = ref_pts[o_idx, 0] - gx_all[i]
        dy = ref_pts[o_idx, 1] - gy_all[i]
        sigma = max(1.0, 0.5 * radius)
        w_dist = np.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma))

        vote_ux = 0.0
        vote_uy = 0.0
        for utid in uniq_tids:
            tm = o_tids == utid
            wt = w_dist[tm]
            w_sum = float(wt.sum())
            if w_sum <= 1e-9:
                continue
            tx = float(np.dot(wt, ref_ux[o_idx][tm]) / w_sum)
            ty = float(np.dot(wt, ref_uy[o_idx][tm]) / w_sum)
            norm = float(np.hypot(tx, ty))
            if norm > 1e-6:
                vote_ux += tx / norm
                vote_uy += ty / norm

        r_cons = float(np.hypot(vote_ux, vote_uy) / len(uniq_tids))
        flow_conf[i] = r_cons
        if r_cons >= min_cons:
            exp_h = float(np.arctan2(vote_uy, vote_ux))
            exp_heading[i] = exp_h
            flow_cos[i] = float(np.cos(h_all[i] - exp_h))

    return exp_heading, flow_conf, flow_cos, n_neighbors


def _apply_json_override(
    gx: np.ndarray,
    gy: np.ndarray,
    heading: np.ndarray,
    roi_data: dict[str, Any],
    in_roi: np.ndarray,
    exp_heading: np.ndarray,
    flow_conf: np.ndarray,
    flow_cos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Varsa JSON `active_zone` ve `lanes` çokgenlerini `cv2.pointPolygonTest` ile uygular."""
    source = "auto"
    active_poly = roi_data.get("active_zone")
    if isinstance(active_poly, list) and len(active_poly) >= 3:
        cnt = np.asarray(active_poly, dtype=np.float32).reshape(-1, 1, 2)
        in_roi = np.array(
            [cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0 for x, y in zip(gx, gy)],
            dtype=bool,
        )
        source = "json"

    lanes = roi_data.get("lanes")
    if isinstance(lanes, list) and lanes:
        for lane in lanes:
            poly = lane.get("polygon")
            direction = lane.get("direction")
            if not (isinstance(poly, list) and len(poly) >= 3 and isinstance(direction, list) and len(direction) == 2):
                continue
            dx, dy = float(direction[0]), float(direction[1])
            if np.hypot(dx, dy) <= 1e-6:
                continue
            lane_h = float(np.arctan2(dy, dx))
            cnt = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
            for i, (x, y) in enumerate(zip(gx, gy)):
                if cv2.pointPolygonTest(cnt, (float(x), float(y)), False) >= 0:
                    exp_heading[i] = lane_h
                    flow_conf[i] = 1.0
                    if np.isfinite(heading[i]):
                        flow_cos[i] = float(np.cos(heading[i] - lane_h))
        source = "json"

    return in_roi, exp_heading, flow_conf, flow_cos, source


def compute_roi_and_flow(
    kin_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
    frame_size: tuple[int, int] | None = None,
    roi_json: str | Path | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Kinematik DataFrame'e ROI üyeliği, park/kısa-iz bayrakları ve beklenen akış yönünü ekler."""
    if kin_df.empty:
        empty = kin_df.copy()
        for col in ROI_EXTRA_COLUMNS:
            empty[col] = pd.Series(dtype=object)
        return empty, None

    cfg = dict(config) if config is not None else load_roi_config(config_path)
    if frame_size is None:
        w = max(64, int(np.ceil(kin_df["x2"].max())) + 1)
        h = max(64, int(np.ceil(kin_df["y2"].max())) + 1)
        frame_size = (w, h)
    width, height = int(frame_size[0]), int(frame_size[1])

    parked_ids = detect_parked_tracks(kin_df, cfg)
    short_ids = detect_short_tracks(kin_df, cfg)
    excluded_ids = parked_ids | short_ids

    road_mask = build_active_road_mask(kin_df, (width, height), excluded_ids, cfg)
    exp_h, flow_conf, flow_cos, n_nb = compute_loto_flow(kin_df, width, excluded_ids, cfg)

    gx = kin_df["gx_smooth"].to_numpy(dtype=float)
    gy = kin_df["gy_smooth"].to_numpy(dtype=float)
    xs = np.clip(np.round(gx).astype(int), 0, width - 1)
    ys = np.clip(np.round(gy).astype(int), 0, height - 1)
    in_roi = road_mask[ys, xs] > 0
    roi_source = "auto"

    roi_data = load_roi_json(roi_json)
    if roi_data is not None:
        in_roi, exp_h, flow_conf, flow_cos, roi_source = _apply_json_override(
            gx,
            gy,
            kin_df["heading_rad"].to_numpy(dtype=float),
            roi_data,
            in_roi,
            exp_h,
            flow_conf,
            flow_cos,
        )

    out = kin_df.copy()
    out["is_parked"] = out["track_id"].isin(parked_ids)
    out["is_short_track"] = out["track_id"].isin(short_ids)
    out["in_roi"] = in_roi
    out["roi_source"] = roi_source
    out["expected_heading_rad"] = np.round(exp_h, 4)
    out["flow_confidence"] = np.round(flow_conf, 4)
    out["flow_cos_sim"] = np.round(flow_cos, 4)
    out["flow_neighbor_tracks"] = n_nb
    return out, road_mask


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası (`python -m src.roi`)."""
    parser = argparse.ArgumentParser(description="Katman 4: Otomatik Aktif Yol Maskesi & LOTO Akış Alanı")
    parser.add_argument("--kinematics-csv", type=str, required=True, help="`src.kinematics` çıktı CSV dosyası")
    parser.add_argument("--video", type=str, default=None, help="Tam çözünürlük için opsiyonel video yolu")
    parser.add_argument("--roi-json", type=str, default=None, help="Opsiyonel manuel çokgen ROI JSON yolu")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--save-csv", type=str, default=None, help="Opsiyonel çıktı CSV yolu")
    args = parser.parse_args(argv)

    frame_size: tuple[int, int] | None = None
    if args.video:
        meta = inspect_video(args.video, check_duplicates=False)
        if meta.get("ok"):
            frame_size = (int(meta["width"]), int(meta["height"]))

    cfg = load_roi_config(args.config)
    kin_df = pd.read_csv(args.kinematics_csv)
    roi_df, road_mask = compute_roi_and_flow(
        kin_df, config=cfg, frame_size=frame_size, roi_json=args.roi_json
    )

    cos_thr = float(cfg["wrong_way_cos_thresh"])
    border = roi_df["is_border_clipped"] if "is_border_clipped" in roi_df.columns else False
    ww_rows = roi_df[
        roi_df["in_roi"]
        & (~roi_df["is_parked"])
        & (~roi_df["is_short_track"])
        & (~border)
        & (roi_df["flow_cos_sim"] < cos_thr)
    ]
    ww_counts = ww_rows.groupby("track_id").size() if not ww_rows.empty else pd.Series(dtype=int)
    ww_ids = sorted(int(tid) for tid, cnt in ww_counts.items() if cnt >= 10)

    n_ids = int(roi_df["track_id"].nunique()) if not roi_df.empty else 0
    n_parked = int(roi_df.loc[roi_df["is_parked"], "track_id"].nunique()) if not roi_df.empty else 0
    n_short = int(roi_df.loc[roi_df["is_short_track"], "track_id"].nunique()) if not roi_df.empty else 0
    road_pct = float((road_mask > 0).mean() * 100.0) if road_mask is not None else 0.0
    flow_pct = float(roi_df["expected_heading_rad"].notna().mean() * 100.0) if not roi_df.empty else 0.0
    src_mode = str(roi_df["roi_source"].iloc[0]) if not roi_df.empty else "auto"

    print(
        f"[OK] {Path(args.kinematics_csv).name} | mod={src_mode} | ID={n_ids} "
        f"(park={n_parked}, kısa={n_short}) | yol=%{road_pct:.1f} | akış=%{flow_pct:.1f} | "
        f"cos<{cos_thr:.2f}: {len(ww_rows)} kare | aday_IDs={ww_ids}"
    )
    for tid in ww_ids:
        sub = ww_rows[ww_rows["track_id"] == tid]
        all_v = roi_df[(roi_df["track_id"] == tid) & roi_df["flow_cos_sim"].notna()]
        ratio = len(sub) / max(1, len(all_v))
        print(
            f"   -> #{tid} ({sub['dominant_class'].iloc[0]}): {len(sub)}/{len(all_v)} (%{ratio * 100:.0f}) | "
            f"t={sub['timestamp_sec'].min():.1f}–{sub['timestamp_sec'].max():.1f}s | "
            f"tüm_iz_med_cos={all_v['flow_cos_sim'].median():+.2f}"
        )

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        roi_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[CSV] Kaydedildi: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
