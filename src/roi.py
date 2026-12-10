"""Katman 4 — Otomatik Aktif Yol Maskesi (DIP Morfoloji) ve LOTO Akış Alanı (`src/roi.py`).

1. Park hâlindeki araçları ve çok kısa (<0.5 sn) gürültü izlerini ayırır.
2. Hareketli araç yörüngelerinden OpenCV morfoloji (`MORPH_CLOSE` + `dilate`) ile yol maskesi çıkarır.
3. Leave-One-Track-Out (LOTO) ile çevredeki komşu araçların baskın akış yönünü oylar.
"""

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.preprocess import load_config

ROI_EXTRA_COLUMNS = [
    "is_parked", "is_short_track", "in_roi",
    "expected_heading_rad", "flow_confidence", "flow_cos_sim", "flow_neighbor_tracks",
]


# [PARK & KISA IZ FILTRESI] Durağan park araçlarını ve kısa gürültü izlerini ayırır
def _detect_parked_and_short(kin_df, cfg):
    parked, short = set(), set()
    for tid, grp in kin_df.groupby("track_id", sort=False):
        g = grp.sort_values("frame_idx")
        if float(g["timestamp_sec"].iloc[-1] - g["timestamp_sec"].iloc[0]) < cfg["min_track_duration_sec"]:
            short.add(int(tid))
        gx, gy = g["gx_smooth"].to_numpy(float), g["gy_smooth"].to_numpy(float)
        med_sc = max(1.0, float(np.median(g["scale_smooth"].to_numpy(float))))
        net_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0])) / med_sc
        if net_disp < cfg["parked_max_net_disp_scale"] and float(np.percentile(g["speed_norm"].to_numpy(float), 95)) < cfg["parked_max_p95_speed"]:
            parked.add(int(tid))
    return parked, short


def _build_road_mask(kin_df, frame_size, excluded, cfg):
    """Hareketli araç izlerini morfolojik kapama + genişletmeyle aktif yol maskesine çevirir."""
    w, h = int(frame_size[0]), int(frame_size[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    moving = kin_df[(~kin_df["track_id"].isin(excluded)) & (kin_df["speed_norm"] >= cfg["flow_min_speed"])]
    if moving.empty:
        return mask

    xs = np.clip(np.round(moving["gx_smooth"].to_numpy(float)).astype(int), 0, w - 1)
    ys = np.clip(np.round(moving["gy_smooth"].to_numpy(float)).astype(int), 0, h - 1)
    radii = np.clip(np.round(moving["scale_smooth"].to_numpy(float) * cfg["road_disk_scale_ratio"]).astype(int), 4, max(8, int(min(w, h) * 0.08)))
    for x, y, r in zip(xs, ys, radii):
        cv2.circle(mask, (int(x), int(y)), int(r), 255, thickness=-1)

    close_k = max(15, int(round(min(w, h) * 0.035)) | 1)
    dilate_k = max(7, int(round(min(w, h) * 0.012)) | 1)
    # [DIP MORFOLOJI] Hareketli iz boşluklarını kapat (MORPH_CLOSE) ve yumuşat (dilate)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)))


# [LOTO AKIS ALANI] cKDTree ile her aracın çevresindeki diğer araçların baskın şerit yönünü oylar
def _compute_loto_flow(kin_df, width, excluded, cfg):
    """Her araç için çevresindeki diğer araçların (LOTO) yerel baskın yönünü hesaplar."""
    n = len(kin_df)
    exp_h, flow_conf, flow_cos, n_nb = np.full(n, np.nan), np.zeros(n), np.full(n, np.nan), np.zeros(n, dtype=int)
    border = kin_df["is_border_clipped"].to_numpy(bool) if "is_border_clipped" in kin_df.columns else np.zeros(n, bool)
    valid = (~kin_df["track_id"].isin(excluded).to_numpy(bool)) & (~border) & (kin_df["speed_norm"].to_numpy(float) >= cfg["flow_min_speed"]) & kin_df["heading_rad"].notna().to_numpy(bool)
    ref = kin_df.loc[valid]
    if ref.empty:
        return exp_h, flow_conf, flow_cos, n_nb

    ref_sub = ref.iloc[::3] if len(ref) > 1500 else ref
    ref_pts = ref_sub[["gx_smooth", "gy_smooth"]].to_numpy(float)
    ref_tids = ref_sub["track_id"].to_numpy(int)
    ref_ux, ref_uy = np.cos(ref_sub["heading_rad"].to_numpy(float)), np.sin(ref_sub["heading_rad"].to_numpy(float))
    tree = cKDTree(ref_pts)

    gx, gy = kin_df["gx_smooth"].to_numpy(float), kin_df["gy_smooth"].to_numpy(float)
    sc, tids, hdg = kin_df["scale_smooth"].to_numpy(float), kin_df["track_id"].to_numpy(int), kin_df["heading_rad"].to_numpy(float)
    max_r = float(width) * cfg["flow_max_radius_ratio"]

    for i in np.flatnonzero(valid):
        rad = float(np.clip(sc[i] * cfg["flow_radius_scale_mult"], cfg["flow_min_radius_px"], max_r))
        idxs = np.asarray(tree.query_ball_point((gx[i], gy[i]), r=rad), dtype=int)
        o_idx = idxs[ref_tids[idxs] != tids[i]] if idxs.size else idxs
        if o_idx.size == 0:
            continue

        o_tids = ref_tids[o_idx]
        uniq = np.unique(o_tids)
        n_nb[i] = len(uniq)
        if len(uniq) < int(cfg["flow_min_neighbor_tracks"]):
            continue

        dx, dy = ref_pts[o_idx, 0] - gx[i], ref_pts[o_idx, 1] - gy[i]
        w_dist = np.exp(-0.5 * (dx * dx + dy * dy) / max(1.0, 0.5 * rad) ** 2)
        vx_sum = vy_sum = 0.0
        for ut in uniq:
            tm = o_tids == ut
            ws = float(w_dist[tm].sum())
            if ws <= 1e-9:
                continue
            tx, ty = float(np.dot(w_dist[tm], ref_ux[o_idx][tm]) / ws), float(np.dot(w_dist[tm], ref_uy[o_idx][tm]) / ws)
            norm = float(np.hypot(tx, ty))
            if norm > 1e-6:
                vx_sum += tx / norm
                vy_sum += ty / norm

        r_cons = float(np.hypot(vx_sum, vy_sum) / len(uniq))
        flow_conf[i] = r_cons
        if r_cons >= cfg["flow_min_consistency"]:
            eh = float(np.arctan2(vy_sum, vx_sum))
            exp_h[i], flow_cos[i] = eh, float(np.cos(hdg[i] - eh))

    return exp_h, flow_conf, flow_cos, n_nb


def compute_roi_and_flow(kin_df, config=None, config_path=None, frame_size=None):
    """Kinematik tabloya otomatik yol maskesi, park/kısa-iz bayrakları ve LOTO akış yönünü ekler."""
    if kin_df.empty:
        empty = kin_df.copy()
        for c in ROI_EXTRA_COLUMNS:
            empty[c] = pd.Series(dtype=object)
        return empty, None

    cfg = config if config is not None else load_config("roi", config_path)
    if frame_size is None:
        frame_size = (max(64, int(np.ceil(kin_df["x2"].max())) + 1), max(64, int(np.ceil(kin_df["y2"].max())) + 1))
    w, h = int(frame_size[0]), int(frame_size[1])

    parked, short = _detect_parked_and_short(kin_df, cfg)
    excluded = parked | short
    road_mask = _build_road_mask(kin_df, (w, h), excluded, cfg)
    exp_h, flow_conf, flow_cos, n_nb = _compute_loto_flow(kin_df, w, excluded, cfg)

    xs = np.clip(np.round(kin_df["gx_smooth"].to_numpy(float)).astype(int), 0, w - 1)
    ys = np.clip(np.round(kin_df["gy_smooth"].to_numpy(float)).astype(int), 0, h - 1)

    out = kin_df.copy()
    out["is_parked"] = out["track_id"].isin(parked)
    out["is_short_track"] = out["track_id"].isin(short)
    out["in_roi"] = road_mask[ys, xs] > 0
    out["expected_heading_rad"] = np.round(exp_h, 4)
    out["flow_confidence"] = np.round(flow_conf, 4)
    out["flow_cos_sim"] = np.round(flow_cos, 4)
    out["flow_neighbor_tracks"] = n_nb
    return out, road_mask
