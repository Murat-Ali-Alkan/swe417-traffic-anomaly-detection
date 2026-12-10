"""Katman 3 — Yörünge Yumuşatma ve Ölçek-Normalize Kinematik (`src/kinematics.py`).

Zemin temas noktası, kısa boşluk enterpolasyonu, Medyan + Savitzky-Golay filtresi ile
perspektiften bağımsız hız (`body-lengths/s`), ivme (`bl/s²`) ve bağıl hız düşüşü üretir.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import savgol_filter

from src.preprocess import load_config

KINEMATICS_EXTRA_COLUMNS = [
    "segment_id", "is_interpolated", "is_border_clipped", "accel_valid",
    "gx", "gy", "scale_px", "gx_smooth", "gy_smooth", "scale_smooth",
    "vx_px", "vy_px", "speed_px", "speed_norm", "speed_prev_norm",
    "rel_speed_drop", "heading_rad", "accel_long_norm", "accel_lat_norm",
]


def estimate_fps(df):
    valid = df[(df["frame_idx"] > 0) & (df["timestamp_sec"] > 0)]
    if valid.empty:
        return 30.0
    fps = float(np.median(valid["frame_idx"].to_numpy() / valid["timestamp_sec"].to_numpy()))
    return fps if (fps > 0 and np.isfinite(fps)) else 30.0


def _odd_window(target_sec, fps, min_w, max_w):
    w = max(min_w, min(max_w, int(round(target_sec * fps))))
    return w if w % 2 == 1 else (w + 1 if w < max_w else w - 1)


def _process_segment(seg, seg_id, fps, cfg, med_w, sg_w, scale_w, drop_lag, frame_size):
    f_obs = seg["frame_idx"].to_numpy(int)
    grid_f = np.arange(f_obs[0], f_obs[-1] + 1, dtype=int)
    n, dt = len(grid_f), 1.0 / fps

    # 1) Kısa boşlukları doğrusal enterpolasyonla doldur ve zemin noktasını çıkar
    x1, y1 = np.interp(grid_f, f_obs, seg["x1"].to_numpy(float)), np.interp(grid_f, f_obs, seg["y1"].to_numpy(float))
    x2, y2 = np.interp(grid_f, f_obs, seg["x2"].to_numpy(float)), np.interp(grid_f, f_obs, seg["y2"].to_numpy(float))
    conf = np.interp(grid_f, f_obs, seg["conf"].to_numpy(float))
    box_w, box_h = np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1)
    # [ZEMIN NOKTASI & OLCEK] Alt kenara yakın zemin temas noktası + kutu ölçeği sqrt(w*h)
    gx, gy, scale_px = 0.5 * (x1 + x2), y2 - cfg["ground_y_ratio"] * box_h, np.sqrt(box_w * box_h)

    # 2) Medyan filtre ile tek karelik sıçramaları temizle
    k_med = min(med_w, n if n % 2 == 1 else n - 1)
    if k_med >= 3:
        gx_m = median_filter(gx, size=k_med, mode="nearest")
        gy_m = median_filter(gy, size=k_med, mode="nearest")
        sc_m = median_filter(scale_px, size=k_med, mode="nearest")
    else:
        gx_m, gy_m, sc_m = gx, gy, scale_px

    # 3) Savitzky-Golay filtresi: konum (deriv=0), hız (deriv=1), ivme (deriv=2)
    poly, n_odd = int(cfg["savgol_polyorder"]), (n if n % 2 == 1 else n - 1)
    w_sg, w_sc = min(sg_w, n_odd), min(scale_w, n_odd)
    use_sg = w_sg >= max(5, poly + 2)
    scale_s = np.maximum(1.0, savgol_filter(sc_m, w_sc, poly, deriv=0) if w_sc >= max(5, poly + 2) else sc_m)

    # [YUMUSATMA & HIZ-IVME] Savitzky-Golay polinom filtresi: konum (0), hız (1), ivme (2)
    if use_sg:
        gx_s, gy_s = savgol_filter(gx_m, w_sg, poly, deriv=0), savgol_filter(gy_m, w_sg, poly, deriv=0)
        vx, vy = savgol_filter(gx_m, w_sg, poly, deriv=1, delta=dt), savgol_filter(gy_m, w_sg, poly, deriv=1, delta=dt)
        ax, ay = savgol_filter(gx_m, w_sg, poly, deriv=2, delta=dt), savgol_filter(gy_m, w_sg, poly, deriv=2, delta=dt)
    elif n >= 2:
        gx_s, gy_s, vx, vy = gx_m, gy_m, np.gradient(gx_m, dt), np.gradient(gy_m, dt)
        ax = ay = np.zeros(n)
    else:
        gx_s, gy_s = gx_m, gy_m
        vx = vy = ax = ay = np.zeros(n)

    # 4) Perspektifsiz hız (araç boyu/sn), yön açısı ve ekran kenarı koruması
    dom_cls = str(seg["dominant_class"].iloc[0])
    eff_scale = np.maximum(1.0, scale_s / float(cfg["class_scale_factors"].get(dom_cls, 1.0)))
    speed_px = np.hypot(vx, vy)
    # [PERSPEKTIF NORMALIZASYONU] Piksel hızını araç boyuna bölerek (body-lengths/s) perspektifi gider
    speed_norm = speed_px / eff_scale
    min_v = float(cfg["min_speed_for_heading"])
    moving = speed_norm >= min_v
    heading = np.where(moving, np.arctan2(vy, vx), np.nan)

    if frame_size is not None:
        fw, fh, m = float(frame_size[0]), float(frame_size[1]), float(cfg["border_margin_px"])
        is_border = (x1 <= m) | (y1 <= m) | ((fw - x2) <= m) | ((fh - y2) <= m)
    else:
        is_border = np.zeros(n, dtype=bool)

    # 5) Boylamasına/yanal ivme ve son 0.6 sn'deki bağıl hız düşüşü (0..1)
    # [BOYLAMASINA IVME & HIZ DUSUSU] d(speed_norm)/dt + son 0.6 sn bağıl hız kaybı
    if use_sg:
        hw = w_sg // 2
        warmup = (np.arange(n) < hw) | (np.arange(n) >= n - hw)
        border_z = binary_dilation(is_border, iterations=hw) if (hw > 0 and is_border.any()) else is_border
        accel_valid = moving & (~border_z) & (~warmup)
        accel_long = np.where(accel_valid, savgol_filter(speed_norm, w_sg, poly, deriv=1, delta=dt), 0.0)
        accel_lat = np.where(accel_valid, (vx * ay - vy * ax) / np.where(moving, speed_px, 1.0), 0.0) / eff_scale
        speed_prev = np.zeros(n)
        for i in range(hw, n - hw):
            speed_prev[i] = float(np.max(speed_norm[max(hw, i - drop_lag) : i + 1]))
        rel_drop = np.where(accel_valid & (speed_prev >= min_v), np.clip((speed_prev - speed_norm) / np.maximum(speed_prev, 1e-6), 0.0, 1.0), 0.0)
    else:
        accel_valid = np.zeros(n, dtype=bool)
        accel_long = accel_lat = speed_prev = rel_drop = np.zeros(n)

    raw_lookup = dict(zip(f_obs, seg["raw_class"].to_numpy()))
    return pd.DataFrame({
        "frame_idx": grid_f, "timestamp_sec": np.round(grid_f / fps, 6),
        "dt": np.round(np.concatenate(([0.0], np.full(n - 1, dt))) if n > 0 else np.array([]), 6),
        "track_id": int(seg["track_id"].iloc[0]),
        "x1": np.round(x1, 2), "y1": np.round(y1, 2), "x2": np.round(x2, 2), "y2": np.round(y2, 2),
        "conf": np.round(conf, 4), "raw_class": [raw_lookup.get(int(f), dom_cls) for f in grid_f],
        "entity_group": str(seg["entity_group"].iloc[0]), "dominant_class": dom_cls,
        "segment_id": seg_id, "is_interpolated": ~np.isin(grid_f, f_obs),
        "is_border_clipped": is_border, "accel_valid": accel_valid,
        "gx": np.round(gx, 2), "gy": np.round(gy, 2), "scale_px": np.round(scale_px, 2),
        "gx_smooth": np.round(gx_s, 2), "gy_smooth": np.round(gy_s, 2), "scale_smooth": np.round(scale_s, 2),
        "vx_px": np.round(vx, 3), "vy_px": np.round(vy, 3), "speed_px": np.round(speed_px, 3),
        "speed_norm": np.round(speed_norm, 4), "speed_prev_norm": np.round(speed_prev, 4),
        "rel_speed_drop": np.round(rel_drop, 4), "heading_rad": np.round(heading, 4),
        "accel_long_norm": np.round(accel_long, 4), "accel_lat_norm": np.round(accel_lat, 4),
    })


def compute_kinematics(tracks_df, config=None, config_path=None, fps=None, frame_size=None):
    """Tüm araç izlerinin konum, hız ve ivme tablosunu hesaplar."""
    if tracks_df.empty:
        return pd.DataFrame(columns=list(tracks_df.columns) + KINEMATICS_EXTRA_COLUMNS)

    cfg = config if config is not None else load_config("kinematics", config_path)
    video_fps = float(fps) if (fps and fps > 0) else estimate_fps(tracks_df)
    max_gap_f = max(1, int(round(cfg["max_interp_gap_sec"] * video_fps)))
    med_w = _odd_window(cfg["median_window_sec"], video_fps, 3, 5)
    sg_w = _odd_window(cfg["savgol_window_sec"], video_fps, 5, 21)
    scale_w = _odd_window(cfg["scale_window_sec"], video_fps, 5, 31)
    drop_lag = max(1, int(round(cfg["speed_drop_window_sec"] * video_fps)))

    parts = []
    for _tid, grp in tracks_df.groupby("track_id", sort=True):
        trk = grp.sort_values("frame_idx").drop_duplicates("frame_idx").reset_index(drop=True)
        seg_ids = (trk["frame_idx"].diff().fillna(1) > (max_gap_f + 1)).cumsum()
        for seg_idx, seg_df in trk.groupby(seg_ids, sort=True):
            parts.append(_process_segment(seg_df, int(seg_idx), video_fps, cfg, med_w, sg_w, scale_w, drop_lag, frame_size))

    return pd.concat(parts, ignore_index=True).sort_values(["frame_idx", "track_id"]).reset_index(drop=True)
