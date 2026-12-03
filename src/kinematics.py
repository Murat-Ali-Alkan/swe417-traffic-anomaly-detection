"""Katman 3 — Yörünge Yumuşatma ve Ölçek-Normalize Kinematik.

Katman 1–2 (`src/detect_track.py`) çıktısındaki 12 sütunlu ham kutu zaman serisini alır;
zemin temas noktası, kısa boşluk enterpolasyonu, medyan + Savitzky-Golay filtresi,
perspektiften arındırılmış boylamasına ivme (`d(speed_norm)/dt`), boyutsuz bağıl hız
düşüşü (`rel_speed_drop`) ve ekran kenarı/giriş korumasıyla Faz 4–5–6'ya hazır kinematik
DataFrame üretir.

Kullanım:
    python -m src.kinematics --tracks-csv outputs/dev_01_normal_tracks.csv --video data/dev/dev_01_normal.mp4
    python -m src.kinematics --tracks-csv outputs/dev_05_decel_tracks.csv --video data/dev/dev_05_decel.mp4 --save-csv outputs/dev_05_kinematics.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import savgol_filter
import yaml

from src.preprocess import inspect_video

DEFAULT_KINEMATICS_CONFIG: dict[str, Any] = {
    "ground_y_ratio": 0.10,
    "max_interp_gap_sec": 0.35,
    "median_window_sec": 0.16,
    "savgol_window_sec": 0.60,
    "scale_window_sec": 1.00,
    "speed_drop_window_sec": 0.60,
    "savgol_polyorder": 2,
    "min_speed_for_heading": 0.15,
    "border_margin_px": 12.0,
    "class_scale_factors": {
        "car": 1.0,
        "motorcycle": 0.65,
        "truck": 1.35,
        "bus": 1.50,
    },
}

KINEMATICS_EXTRA_COLUMNS: list[str] = [
    "segment_id",
    "is_interpolated",
    "is_border_clipped",
    "accel_valid",
    "gx",
    "gy",
    "scale_px",
    "gx_smooth",
    "gy_smooth",
    "scale_smooth",
    "vx_px",
    "vy_px",
    "speed_px",
    "speed_norm",
    "speed_prev_norm",
    "rel_speed_drop",
    "heading_rad",
    "accel_long_norm",
    "accel_lat_norm",
]


def load_kinematics_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """`configs/default.yaml` içinden `kinematics:` bloğunu güvenli varsayılanlarla okur."""
    cfg = {
        **DEFAULT_KINEMATICS_CONFIG,
        "class_scale_factors": dict(DEFAULT_KINEMATICS_CONFIG["class_scale_factors"]),
    }
    path = Path(config_path)
    if not path.is_file():
        return cfg

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    block = raw.get("kinematics")
    if isinstance(block, dict):
        for key in (
            "ground_y_ratio",
            "max_interp_gap_sec",
            "median_window_sec",
            "savgol_window_sec",
            "scale_window_sec",
            "speed_drop_window_sec",
            "min_speed_for_heading",
            "border_margin_px",
        ):
            if block.get(key) is not None:
                cfg[key] = float(block[key])
        if block.get("savgol_polyorder") is not None:
            cfg["savgol_polyorder"] = int(block["savgol_polyorder"])
        if isinstance(block.get("class_scale_factors"), dict):
            cfg["class_scale_factors"].update(
                {str(k): float(v) for k, v in block["class_scale_factors"].items()}
            )
    return cfg


def estimate_fps(df: pd.DataFrame) -> float:
    """`frame_idx / timestamp_sec` oranından orijinal video FPS'ini tahmin eder."""
    valid = df[(df["frame_idx"] > 0) & (df["timestamp_sec"] > 0)]
    if valid.empty:
        return 30.0
    fps = float(np.median(valid["frame_idx"].to_numpy() / valid["timestamp_sec"].to_numpy()))
    return fps if fps > 0.0 and np.isfinite(fps) else 30.0


def _odd_window(target_sec: float, fps: float, min_w: int, max_w: int) -> int:
    """Hedef saniye süresini `[min_w, max_w]` aralığında tek tamsayı kare penceresine çevirir."""
    w = int(round(target_sec * fps))
    w = max(min_w, min(max_w, w))
    return w if w % 2 == 1 else (w + 1 if w < max_w else w - 1)


def _process_segment(
    seg: pd.DataFrame,
    segment_id: int,
    fps: float,
    cfg: dict[str, Any],
    med_w: int,
    sg_w: int,
    scale_w: int,
    drop_lag: int,
    frame_size: tuple[int, int] | None,
) -> pd.DataFrame:
    """Tek bir kesintisiz iz segmentini eşit aralıklı ızgarada enterpole edip kinematiğini hesaplar."""
    f_obs = seg["frame_idx"].to_numpy(dtype=int)
    grid_f = np.arange(f_obs[0], f_obs[-1] + 1, dtype=int)
    grid_t = grid_f / fps
    dt_u = 1.0 / fps
    n = len(grid_f)
    is_interp = ~np.isin(grid_f, f_obs)

    x1 = np.interp(grid_f, f_obs, seg["x1"].to_numpy(dtype=float))
    y1 = np.interp(grid_f, f_obs, seg["y1"].to_numpy(dtype=float))
    x2 = np.interp(grid_f, f_obs, seg["x2"].to_numpy(dtype=float))
    y2 = np.interp(grid_f, f_obs, seg["y2"].to_numpy(dtype=float))
    conf = np.interp(grid_f, f_obs, seg["conf"].to_numpy(dtype=float))

    w_box = np.maximum(1.0, x2 - x1)
    h_box = np.maximum(1.0, y2 - y1)
    gx = 0.5 * (x1 + x2)
    gy = y2 - float(cfg["ground_y_ratio"]) * h_box
    scale_px = np.sqrt(w_box * h_box)

    # 1) Kısa medyan filtre (kenar koruyucu mode='nearest') ile tek karelik sıçramaları temizle
    k_med = min(med_w, n if n % 2 == 1 else n - 1)
    if k_med >= 3:
        gx_m = median_filter(gx, size=k_med, mode="nearest")
        gy_m = median_filter(gy, size=k_med, mode="nearest")
        scale_m = median_filter(scale_px, size=k_med, mode="nearest")
    else:
        gx_m, gy_m, scale_m = gx, gy, scale_px

    # 2) Savitzky-Golay konum, hız, sakin ölçek (~1.0 sn) ve yanal ivme bileşenleri
    poly = int(cfg["savgol_polyorder"])
    n_odd = n if n % 2 == 1 else n - 1
    w_sg = min(sg_w, n_odd)
    w_sc = min(scale_w, n_odd)
    use_savgol = w_sg >= max(5, poly + 2)

    if w_sc >= max(5, poly + 2):
        scale_s = np.maximum(1.0, savgol_filter(scale_m, w_sc, poly, deriv=0))
    else:
        scale_s = np.maximum(1.0, scale_m)

    if use_savgol:
        gx_s = savgol_filter(gx_m, w_sg, poly, deriv=0)
        gy_s = savgol_filter(gy_m, w_sg, poly, deriv=0)
        vx_px = savgol_filter(gx_m, w_sg, poly, deriv=1, delta=dt_u)
        vy_px = savgol_filter(gy_m, w_sg, poly, deriv=1, delta=dt_u)
        ax_px = savgol_filter(gx_m, w_sg, poly, deriv=2, delta=dt_u)
        ay_px = savgol_filter(gy_m, w_sg, poly, deriv=2, delta=dt_u)
    elif n >= 2:
        gx_s, gy_s = gx_m, gy_m
        vx_px = np.gradient(gx_s, dt_u)
        vy_px = np.gradient(gy_s, dt_u)
        ax_px = ay_px = np.zeros(n)
    else:
        gx_s, gy_s = gx_m, gy_m
        vx_px = vy_px = ax_px = ay_px = np.zeros(n)

    # 3) Ölçek-normalize hız (body-lengths/s) ve perspektifsiz ivme + bağıl hız düşüşü
    dom_cls = str(seg["dominant_class"].iloc[0])
    cls_factor = float(cfg["class_scale_factors"].get(dom_cls, 1.0))
    eff_scale = np.maximum(1.0, scale_s / cls_factor)

    speed_px = np.hypot(vx_px, vy_px)
    speed_norm = speed_px / eff_scale
    min_v = float(cfg["min_speed_for_heading"])
    moving = speed_norm >= min_v
    heading_rad = np.where(moving, np.arctan2(vy_px, vx_px), np.nan)

    if frame_size is not None:
        fw, fh = float(frame_size[0]), float(frame_size[1])
        margin = float(cfg["border_margin_px"])
        is_border = (x1 <= margin) | (y1 <= margin) | ((fw - x2) <= margin) | ((fh - y2) <= margin)
    else:
        is_border = np.zeros(n, dtype=bool)

    if use_savgol:
        half_w = w_sg // 2
        pos = np.arange(n, dtype=int)
        is_warmup = (pos < half_w) | (pos >= (n - half_w))
        border_zone = (
            binary_dilation(is_border, iterations=half_w) if (half_w > 0 and is_border.any()) else is_border
        )
        accel_valid = moving & (~border_zone) & (~is_warmup)
        dv_norm_dt = savgol_filter(speed_norm, w_sg, poly, deriv=1, delta=dt_u)
        safe_speed = np.where(moving, speed_px, 1.0)
        accel_long_norm = np.where(accel_valid, dv_norm_dt, 0.0)
        accel_lat_norm = np.where(accel_valid, (vx_px * ay_px - vy_px * ax_px) / safe_speed, 0.0) / eff_scale

        # Son `speed_drop_window_sec` penceresindeki geçerli tepe hızdan bağıl hız düşüşü (0..1)
        speed_prev_norm = np.zeros(n, dtype=float)
        for i in range(half_w, n - half_w):
            lo = max(half_w, i - drop_lag)
            speed_prev_norm[i] = float(np.max(speed_norm[lo : i + 1]))
        rel_speed_drop = np.where(
            accel_valid & (speed_prev_norm >= min_v),
            np.clip((speed_prev_norm - speed_norm) / np.maximum(speed_prev_norm, 1e-6), 0.0, 1.0),
            0.0,
        )
    else:
        accel_valid = np.zeros(n, dtype=bool)
        accel_long_norm = np.zeros(n)
        accel_lat_norm = np.zeros(n)
        speed_prev_norm = np.zeros(n)
        rel_speed_drop = np.zeros(n)

    raw_cls_lookup = dict(zip(f_obs, seg["raw_class"].to_numpy()))
    raw_cls_arr = [raw_cls_lookup.get(int(f), dom_cls) for f in grid_f]
    dt_arr = np.concatenate(([0.0], np.full(n - 1, dt_u))) if n > 0 else np.array([])

    return pd.DataFrame(
        {
            "frame_idx": grid_f,
            "timestamp_sec": np.round(grid_t, 6),
            "dt": np.round(dt_arr, 6),
            "track_id": int(seg["track_id"].iloc[0]),
            "x1": np.round(x1, 2),
            "y1": np.round(y1, 2),
            "x2": np.round(x2, 2),
            "y2": np.round(y2, 2),
            "conf": np.round(conf, 4),
            "raw_class": raw_cls_arr,
            "entity_group": str(seg["entity_group"].iloc[0]),
            "dominant_class": dom_cls,
            "segment_id": segment_id,
            "is_interpolated": is_interp,
            "is_border_clipped": is_border,
            "accel_valid": accel_valid,
            "gx": np.round(gx, 2),
            "gy": np.round(gy, 2),
            "scale_px": np.round(scale_px, 2),
            "gx_smooth": np.round(gx_s, 2),
            "gy_smooth": np.round(gy_s, 2),
            "scale_smooth": np.round(scale_s, 2),
            "vx_px": np.round(vx_px, 3),
            "vy_px": np.round(vy_px, 3),
            "speed_px": np.round(speed_px, 3),
            "speed_norm": np.round(speed_norm, 4),
            "speed_prev_norm": np.round(speed_prev_norm, 4),
            "rel_speed_drop": np.round(rel_speed_drop, 4),
            "heading_rad": np.round(heading_rad, 4),
            "accel_long_norm": np.round(accel_long_norm, 4),
            "accel_lat_norm": np.round(accel_lat_norm, 4),
        }
    )


def compute_kinematics(
    tracks_df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
    fps: float | None = None,
    frame_size: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Katman 1–2 track DataFrame'i için tüm araçların yumuşatılmış kinematiğini hesaplar."""
    if tracks_df.empty:
        return pd.DataFrame(columns=list(tracks_df.columns) + KINEMATICS_EXTRA_COLUMNS)

    cfg = dict(config) if config is not None else load_kinematics_config(config_path)
    video_fps = float(fps) if fps and fps > 0 else estimate_fps(tracks_df)
    max_gap_frames = max(1, int(round(float(cfg["max_interp_gap_sec"]) * video_fps)))
    med_w = _odd_window(float(cfg["median_window_sec"]), video_fps, min_w=3, max_w=5)
    sg_w = _odd_window(float(cfg["savgol_window_sec"]), video_fps, min_w=5, max_w=21)
    scale_w = _odd_window(float(cfg["scale_window_sec"]), video_fps, min_w=5, max_w=31)
    drop_lag = max(1, int(round(float(cfg["speed_drop_window_sec"]) * video_fps)))

    parts: list[pd.DataFrame] = []
    for _tid, group in tracks_df.groupby("track_id", sort=True):
        trk = group.sort_values("frame_idx").drop_duplicates("frame_idx").reset_index(drop=True)
        diffs = trk["frame_idx"].diff().fillna(1)
        seg_ids = (diffs > (max_gap_frames + 1)).cumsum()
        for seg_idx, seg_df in trk.groupby(seg_ids, sort=True):
            parts.append(
                _process_segment(
                    seg_df, int(seg_idx), video_fps, cfg, med_w, sg_w, scale_w, drop_lag, frame_size
                )
            )

    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["frame_idx", "track_id"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası (`python -m src.kinematics`)."""
    parser = argparse.ArgumentParser(description="Katman 3: Yörünge Yumuşatma ve Ölçek-Normalize Kinematik")
    parser.add_argument("--tracks-csv", type=str, required=True, help="`src.detect_track` çıktı CSV dosyası")
    parser.add_argument("--video", type=str, default=None, help="Kenar kırpma koruması için opsiyonel video yolu")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--save-csv", type=str, default=None, help="Opsiyonel çıktı CSV yolu")
    args = parser.parse_args(argv)

    frame_size: tuple[int, int] | None = None
    if args.video:
        meta = inspect_video(args.video, check_duplicates=False)
        if meta.get("ok"):
            frame_size = (int(meta["width"]), int(meta["height"]))

    tracks_df = pd.read_csv(args.tracks_csv)
    kin_df = compute_kinematics(tracks_df, config_path=args.config, frame_size=frame_size)

    n_interp = int(kin_df["is_interpolated"].sum()) if not kin_df.empty else 0
    n_ids = int(kin_df["track_id"].nunique()) if not kin_df.empty else 0
    n_a15 = int((kin_df["accel_long_norm"] <= -1.5).sum()) if not kin_df.empty else 0
    hard_mask = (
        (kin_df["accel_long_norm"] <= -1.5)
        & (kin_df["rel_speed_drop"] >= 0.35)
        & (kin_df["speed_prev_norm"] >= 0.8)
    ) if not kin_df.empty else pd.Series(dtype=bool)
    n_hard = int(hard_mask.sum())
    hard_ids = sorted(int(x) for x in kin_df.loc[hard_mask, "track_id"].unique()) if n_hard > 0 else []
    p95_v = float(kin_df["speed_norm"].quantile(0.95)) if not kin_df.empty else 0.0
    min_a = float(kin_df["accel_long_norm"].min()) if not kin_df.empty else 0.0
    print(
        f"[OK] {Path(args.tracks_csv).name} | satır={len(kin_df)} (enterpole={n_interp}) | "
        f"ID={n_ids} | p95_hız={p95_v:.2f} bl/s | min_ivme={min_a:.2f} bl/s² | "
        f"a<=-1.5: {n_a15} kare | bileşik_sert_fren: {n_hard} kare (IDs={hard_ids})"
    )

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        kin_df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[CSV] Kaydedildi: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
