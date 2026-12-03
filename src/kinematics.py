"""Katman 3 — Yörünge Temizleme ve Ölçek-Normalize Kinematik.

Bu modül, SWE 417 Project-9 kapsamında Katman 1–2 (`src/detect_track.py`) çıktısı olan
12 sütunlu araç takip tablosunu tüketerek Faz 4 (ROI/akış), Faz 5 (ters yön / ani yavaşlama)
ve Faz 6 (near-miss / çarpışma) için gürültüsüz, kamera açısına/mesafesine göre
ölçek-normalize kinematik zaman serileri üretir:

1. Kutu merkezi yerine zemin temas noktası (`x_c, y_bottom - 0.10 * h`) kullanır.
2. Aynı `track_id` içindeki kısa örtüşme kopmalarını (`<= max_gap_frames`) videonun
   temiz kare zaman çizelgesine göre lineer enterpolasyonla yamalar (kaza yapıp
   duran izleri asla silmez).
3. 5-kare medyan filtre + Savitzky-Golay yumuşatma ile kutu titremesini temizler.
4. Gerçek `timestamp_sec` (Katman 0 `dt`) üzerinden hız vektörü `(vx, vy)`, yön
   açısı `heading_rad`, ivme vektörü `(ax, ay)` ve boylamasına ivme `accel_long`
   hesaplar.
5. Kutu ölçeğine (`s = sqrt(w * h) * class_scale_factor`) bölerek kameraya yakın
   ve uzak araçları ortak birimde (`body-lengths/s`, `body-lengths/s²`) normalize eder.

Referans:
    docs/agent/01_ARCHITECTURE.md & docs/tools-and-reasons.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import yaml

from src.detect_track import TRACK_COLUMNS

DEFAULT_CLASS_SCALE_FACTORS: dict[str, float] = {
    "car": 1.0,
    "motorcycle": 1.0,
    "bus": 1.0,
    "truck": 1.0,
}

DEFAULT_KINEMATICS_CONFIG: dict[str, Any] = {
    "ground_y_offset_ratio": 0.10,
    "max_gap_frames": 6,
    "median_window": 5,
    "savgol_window": 9,
    "savgol_polyorder": 2,
    "min_speed_for_heading_norm": 0.05,
    "class_scale_factors": dict(DEFAULT_CLASS_SCALE_FACTORS),
}

KINEMATICS_EXTRA_COLUMNS: tuple[str, ...] = (
    "is_interpolated",
    "bbox_w",
    "bbox_h",
    "scale_px",
    "gx",
    "gy",
    "gx_smooth",
    "gy_smooth",
    "vx_px_s",
    "vy_px_s",
    "speed_px_s",
    "speed_norm",
    "ux",
    "uy",
    "heading_rad",
    "ax_px_s2",
    "ay_px_s2",
    "accel_long_px_s2",
    "accel_long_norm",
)

KINEMATICS_COLUMNS: tuple[str, ...] = TRACK_COLUMNS + KINEMATICS_EXTRA_COLUMNS


def load_kinematics_config(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """YAML konfigürasyon dosyasından `kinematics:` bloğunu okur."""
    cfg: dict[str, Any] = {
        **DEFAULT_KINEMATICS_CONFIG,
        "class_scale_factors": dict(DEFAULT_CLASS_SCALE_FACTORS),
    }

    path = Path(config_path)
    if not path.is_file():
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    kin = raw.get("kinematics")
    if isinstance(kin, dict):
        if kin.get("ground_y_offset_ratio") is not None:
            cfg["ground_y_offset_ratio"] = float(kin["ground_y_offset_ratio"])
        if kin.get("max_gap_frames") is not None:
            cfg["max_gap_frames"] = int(kin["max_gap_frames"])
        if kin.get("median_window") is not None:
            cfg["median_window"] = int(kin["median_window"])
        if kin.get("savgol_window") is not None:
            cfg["savgol_window"] = int(kin["savgol_window"])
        if kin.get("savgol_polyorder") is not None:
            cfg["savgol_polyorder"] = int(kin["savgol_polyorder"])
        if kin.get("min_speed_for_heading_norm") is not None:
            cfg["min_speed_for_heading_norm"] = float(kin["min_speed_for_heading_norm"])

        csf = kin.get("class_scale_factors")
        if isinstance(csf, dict):
            for k, v in csf.items():
                if v is not None:
                    cfg["class_scale_factors"][str(k)] = float(v)

    return cfg


def _odd_window_at_most(desired: int, n: int, min_window: int = 3) -> int:
    """`n` uzunluğundaki seri için `desired` değerini aşmayan en büyük tek pencereyi döner."""
    if n < min_window:
        return 0
    w = min(int(desired), n)
    if w % 2 == 0:
        w -= 1
    return w if w >= min_window else 0


def _rolling_median_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """Kenarlarda NaN üretmeden merkezli 1B medyan filtre uygular."""
    n = len(arr)
    w = _odd_window_at_most(window, n, min_window=3)
    if w == 0:
        return arr.astype(float, copy=True)
    return (
        pd.Series(arr, dtype=float)
        .rolling(window=w, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=float)
    )


def _savgol_smooth_1d(arr: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Kısa izlerde pencere/polinom derecesini güvenli daraltarak Savitzky-Golay uygular."""
    n = len(arr)
    w = _odd_window_at_most(window, n, min_window=3)
    if w == 0:
        return arr.astype(float, copy=True)
    p = min(int(polyorder), w - 1)
    if p < 1:
        return arr.astype(float, copy=True)
    return savgol_filter(arr.astype(float), window_length=w, polyorder=p, mode="interp")


def _safe_time_gradient(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Düzgün olmayan gerçek zaman damgalarına (`timestamp_sec`) göre 1. türev hesaplar."""
    n = len(values)
    if n < 2:
        return np.zeros(n, dtype=float)

    # Ardışık zaman damgalarının kesin artan olduğunu garanti altına al
    t = timestamps.astype(float, copy=True)
    for i in range(1, n):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-6

    edge_order = 2 if n >= 3 else 1
    return np.gradient(values.astype(float), t, edge_order=edge_order)


def interpolate_short_gaps(
    track_df: pd.DataFrame,
    timeline: pd.DataFrame,
    max_gap_frames: int = 6,
) -> pd.DataFrame:
    """Tek bir `track_id` içindeki `<= max_gap_frames` temiz kare boşluklarını lineer yamalar.

    Args:
        track_df: Tek bir araca ait, `frame_idx` sırasına göre dizilmiş kayıtlar.
        timeline: Videodaki tüm benzersiz `(frame_idx, timestamp_sec)` temiz kare çizelgesi.
        max_gap_frames: Enterpole edilecek en büyük ara boşluk (temiz kare sayısı).

    Returns:
        `is_interpolated` sütunu eklenmiş ve kısa boşlukları doldurulmuş `pd.DataFrame`.
    """
    df = track_df.sort_values("frame_idx").drop_duplicates("frame_idx").reset_index(drop=True)
    df["is_interpolated"] = False

    if max_gap_frames <= 0 or len(df) < 2 or timeline.empty:
        return df

    frame_to_pos = {int(f): idx for idx, f in enumerate(timeline["frame_idx"].to_numpy())}
    tl_frames = timeline["frame_idx"].to_numpy(dtype=int)
    tl_times = timeline["timestamp_sec"].to_numpy(dtype=float)

    new_rows: list[dict[str, Any]] = []
    for i in range(len(df) - 1):
        r0 = df.iloc[i]
        r1 = df.iloc[i + 1]
        f0, f1 = int(r0["frame_idx"]), int(r1["frame_idx"])
        p0, p1 = frame_to_pos.get(f0), frame_to_pos.get(f1)
        if p0 is None or p1 is None:
            continue

        missing_count = p1 - p0 - 1
        if missing_count < 1 or missing_count > max_gap_frames:
            continue

        t0 = float(r0["timestamp_sec"])
        t1 = float(r1["timestamp_sec"])
        span_t = t1 - t0

        prev_t = t0
        for pos in range(p0 + 1, p1):
            f_mid = int(tl_frames[pos])
            t_mid = float(tl_times[pos])
            alpha = (t_mid - t0) / span_t if span_t > 1e-9 else (pos - p0) / (p1 - p0)

            new_rows.append(
                {
                    "frame_idx": f_mid,
                    "timestamp_sec": round(t_mid, 6),
                    "dt": round(max(0.0, t_mid - prev_t), 6),
                    "track_id": int(r0["track_id"]),
                    "x1": round(float(r0["x1"]) + alpha * (float(r1["x1"]) - float(r0["x1"])), 2),
                    "y1": round(float(r0["y1"]) + alpha * (float(r1["y1"]) - float(r0["y1"])), 2),
                    "x2": round(float(r0["x2"]) + alpha * (float(r1["x2"]) - float(r0["x2"])), 2),
                    "y2": round(float(r0["y2"]) + alpha * (float(r1["y2"]) - float(r0["y2"])), 2),
                    "conf": round(float(r0["conf"]) + alpha * (float(r1["conf"]) - float(r0["conf"])), 4),
                    "raw_class": str(r0["raw_class"]),
                    "entity_group": str(r0["entity_group"]),
                    "dominant_class": str(r0["dominant_class"]),
                    "is_interpolated": True,
                }
            )
            prev_t = t_mid

    if not new_rows:
        return df

    merged = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    merged = merged.sort_values("frame_idx").reset_index(drop=True)
    # Enterpolasyon sonrası `dt` sütununu gerçek zaman farkıyla tutarlı hale getir
    t_vals = merged["timestamp_sec"].to_numpy(dtype=float)
    dt_vals = np.zeros_like(t_vals)
    dt_vals[1:] = np.maximum(0.0, np.diff(t_vals))
    merged["dt"] = np.round(dt_vals, 6)
    return merged


def compute_track_kinematics(
    track_df: pd.DataFrame,
    timeline: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Tek bir araç izi (`track_id`) için tüm Katman 3 kinematik sütunlarını hesaplar."""
    df = interpolate_short_gaps(
        track_df,
        timeline=timeline,
        max_gap_frames=int(cfg["max_gap_frames"]),
    )

    x1 = df["x1"].to_numpy(dtype=float)
    y1 = df["y1"].to_numpy(dtype=float)
    x2 = df["x2"].to_numpy(dtype=float)
    y2 = df["y2"].to_numpy(dtype=float)
    t = df["timestamp_sec"].to_numpy(dtype=float)

    w = np.maximum(1.0, x2 - x1)
    h = np.maximum(1.0, y2 - y1)

    ground_ratio = float(cfg["ground_y_offset_ratio"])
    gx = 0.5 * (x1 + x2)
    gy = y2 - ground_ratio * h

    dom_cls = str(df["dominant_class"].iloc[0]) if not df.empty else "car"
    class_factor = float(cfg.get("class_scale_factors", {}).get(dom_cls, 1.0))
    raw_scale = np.sqrt(w * h) * class_factor

    med_win = int(cfg["median_window"])
    sg_win = int(cfg["savgol_window"])
    sg_poly = int(cfg["savgol_polyorder"])

    # Konum ve kutu ölçeği yumuşatma (medyan -> Savitzky-Golay)
    gx_med = _rolling_median_1d(gx, med_win)
    gy_med = _rolling_median_1d(gy, med_win)
    scale_smooth = np.maximum(
        1.0,
        _savgol_smooth_1d(_rolling_median_1d(raw_scale, med_win), sg_win, sg_poly),
    )

    gx_smooth = _savgol_smooth_1d(gx_med, sg_win, sg_poly)
    gy_smooth = _savgol_smooth_1d(gy_med, sg_win, sg_poly)

    # 1. türev: gerçek zaman damgası üzerinden hız vektörü (px/s)
    vx_raw = _safe_time_gradient(gx_smooth, t)
    vy_raw = _safe_time_gradient(gy_smooth, t)
    vx = _savgol_smooth_1d(vx_raw, sg_win, sg_poly)
    vy = _savgol_smooth_1d(vy_raw, sg_win, sg_poly)

    speed_px_s = np.hypot(vx, vy)
    speed_norm = speed_px_s / scale_smooth

    # Birim hareket vektörü ve yön açısı (duran araç jitter'ını bastır)
    min_v_norm = float(cfg["min_speed_for_heading_norm"])
    moving_mask = (speed_norm >= min_v_norm) & (speed_px_s > 1e-6)

    ux = np.where(moving_mask, vx / np.where(moving_mask, speed_px_s, 1.0), 0.0)
    uy = np.where(moving_mask, vy / np.where(moving_mask, speed_px_s, 1.0), 0.0)
    heading_rad = np.where(moving_mask, np.arctan2(vy, vx), np.nan)

    # 2. türev: ivme vektörü (px/s²) ve boylamasına ivme a_parallel = (a . v) / ||v||
    ax = _safe_time_gradient(vx, t)
    ay = _safe_time_gradient(vy, t)
    accel_long_px_s2 = np.where(moving_mask, ax * ux + ay * uy, 0.0)
    accel_long_norm = accel_long_px_s2 / scale_smooth

    df["bbox_w"] = np.round(w, 2)
    df["bbox_h"] = np.round(h, 2)
    df["scale_px"] = np.round(scale_smooth, 2)
    df["gx"] = np.round(gx, 2)
    df["gy"] = np.round(gy, 2)
    df["gx_smooth"] = np.round(gx_smooth, 2)
    df["gy_smooth"] = np.round(gy_smooth, 2)
    df["vx_px_s"] = np.round(vx, 3)
    df["vy_px_s"] = np.round(vy, 3)
    df["speed_px_s"] = np.round(speed_px_s, 3)
    df["speed_norm"] = np.round(speed_norm, 4)
    df["ux"] = np.round(ux, 4)
    df["uy"] = np.round(uy, 4)
    df["heading_rad"] = np.round(heading_rad, 4)
    df["ax_px_s2"] = np.round(ax, 3)
    df["ay_px_s2"] = np.round(ay, 3)
    df["accel_long_px_s2"] = np.round(accel_long_px_s2, 3)
    df["accel_long_norm"] = np.round(accel_long_norm, 4)

    return df[list(KINEMATICS_COLUMNS)]


def compute_kinematics(
    tracks_df: pd.DataFrame,
    config_path: str | Path = "configs/default.yaml",
    *,
    config_override: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Katman 1–2 takip tablosundaki tüm `track_id`'ler için ölçek-normalize kinematik üretir.

    Args:
        tracks_df: `src.detect_track.detect_and_track_video` çıktısı (`TRACK_COLUMNS`).
        config_path: Merkezi YAML ayar dosyası (`configs/default.yaml`).
        config_override: Test/deney amaçlı opsiyonel parametre geçersiz kılma sözlüğü.

    Returns:
        `KINEMATICS_COLUMNS` şemasına sahip, `(frame_idx, track_id)` sıralı `pd.DataFrame`.
    """
    missing_cols = [c for c in TRACK_COLUMNS if c not in tracks_df.columns]
    if missing_cols:
        raise ValueError(f"Girdi tablosunda eksik sütunlar var: {missing_cols}")

    if tracks_df.empty:
        return pd.DataFrame(columns=list(KINEMATICS_COLUMNS))

    cfg = load_kinematics_config(config_path)
    if config_override:
        cfg.update(config_override)

    timeline = (
        tracks_df[["frame_idx", "timestamp_sec"]]
        .drop_duplicates("frame_idx")
        .sort_values("frame_idx")
        .reset_index(drop=True)
    )

    per_track_frames: list[pd.DataFrame] = []
    for _tid, group in tracks_df.groupby("track_id", sort=True):
        per_track_frames.append(compute_track_kinematics(group, timeline=timeline, cfg=cfg))

    out = pd.concat(per_track_frames, ignore_index=True)
    out = out.sort_values(["frame_idx", "track_id"]).reset_index(drop=True)
    return out[list(KINEMATICS_COLUMNS)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SWE 417 Project-9 — Katman 3 Yörünge Temizleme & Ölçek-Normalize Kinematik"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Katman 1–2 takip CSV dosyası (ör. outputs/dev02_smoke_tracks.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="İsteğe bağlı kinematik CSV çıktı yolu (ör. outputs/dev02_kinematics.csv)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Merkezi YAML ayar dosyası (varsayılan: configs/default.yaml)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(f"Girdi CSV dosyası bulunamadı: {args.input}")

    t0 = time.perf_counter()
    tracks_df = pd.read_csv(args.input)
    kin_df = compute_kinematics(tracks_df, config_path=args.config)
    elapsed = time.perf_counter() - t0

    n_tracks = int(kin_df["track_id"].nunique()) if not kin_df.empty else 0
    n_interp = int(kin_df["is_interpolated"].sum()) if not kin_df.empty else 0
    max_v = float(kin_df["speed_norm"].max()) if not kin_df.empty else 0.0
    min_a = float(kin_df["accel_long_norm"].min()) if not kin_df.empty else 0.0

    print(
        f"[kinematics] Girdi: {args.input.name} | Satır: {len(kin_df)} "
        f"(enterpole: {n_interp}) | Track ID: {n_tracks} | "
        f"Max speed_norm: {max_v:.3f} bl/s | Min accel_long_norm: {min_a:.3f} bl/s^2 | "
        f"Süre: {elapsed:.3f}s"
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        kin_df.to_csv(args.output, index=False, encoding="utf-8")
        print(f"[kinematics] CSV kaydedildi: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
