"""Faz 3 Kinematik Tanı Deneyi — Sahte Fren Röntgeni (A vs B vs C).

Büyük CSV üretmez! Hazır `outputs/*_tracks.csv` dosyaları üzerinde (< 2 sn):
  - Yöntem A (Mevcut): `a_px / eff_scale` (`src/kinematics.py`)
  - Yöntem B (Perspektif Temiz): `d(speed_norm) / dt` (`savgol_filter` ile ölçek-normalize hızın türevi)
  - Yöntem C (B + Kenar & Giriş Maskesi): Ekran kenarı kırpılması (`<= 12 px`) ve
    segment başı/sonu Savitzky-Golay kenar bölgesini maskeleme

Çıktılar (kompakt, bağlam dostu):
  1. `outputs/phase3_diag_summary.json` (~100 satır özet + klip başına en sert 5 olay)
  2. `outputs/figures/phase3_diag_<video>.png` (en sert 3 fren anının video karesi + A/B/C eğrileri)

Çalıştırma (`Proje/Codes/` kökünden):
    python experiments/phase3_kinematics_diagnostics.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import _odd_window, compute_kinematics, estimate_fps, load_kinematics_config  # noqa: E402
from src.preprocess import inspect_video  # noqa: E402

BORDER_MARGIN_PX: float = 12.0
THRESHOLDS: tuple[float, ...] = (-1.0, -1.5, -2.0)

DEFAULT_TARGETS: list[tuple[str, str]] = [
    ("dev_01_normal.mp4", "dev_01_normal_tracks.csv"),
    ("dev_05_decel.mp4", "dev_05_decel_tracks.csv"),
    ("dev_04_wrongway.mp4", "dev_04_tracks.csv"),
]


def add_abc_methods(
    kin_df: pd.DataFrame,
    width: int,
    height: int,
    fps: float,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Her (track_id, segment_id) için Yöntem A, B, C ivmelerini ve röntgen bayraklarını hesaplar."""
    df = kin_df.copy()
    dt_u = 1.0 / fps
    poly = int(cfg["savgol_polyorder"])
    sg_w = _odd_window(float(cfg["savgol_window_sec"]), fps, min_w=5, max_w=15)
    min_v = float(cfg["min_speed_for_heading"])
    half_w = sg_w // 2

    df["a_A"] = df["accel_long_norm"].to_numpy(dtype=float)
    df["a_B"] = 0.0
    df["a_C"] = 0.0
    df["ds_dt_rel"] = 0.0
    df["seg_pos"] = 0
    df["seg_len"] = 1
    df["is_warmup_edge"] = False

    dist_border = np.minimum.reduce(
        [
            df["x1"].to_numpy(dtype=float),
            df["y1"].to_numpy(dtype=float),
            float(width) - df["x2"].to_numpy(dtype=float),
            float(height) - df["y2"].to_numpy(dtype=float),
        ]
    )
    df["dist_to_border_px"] = np.round(dist_border, 1)
    df["is_border_clipped"] = dist_border <= BORDER_MARGIN_PX

    for (_tid, _sid), grp in df.groupby(["track_id", "segment_id"], sort=False):
        idx = grp.sort_values("frame_idx").index
        v_norm = df.loc[idx, "speed_norm"].to_numpy(dtype=float)
        scale_s = np.maximum(1.0, df.loc[idx, "scale_smooth"].to_numpy(dtype=float))
        n = len(idx)

        w_use = min(sg_w, n if n % 2 == 1 else n - 1)
        if w_use >= max(5, poly + 2):
            dv_dt = savgol_filter(v_norm, w_use, poly, deriv=1, delta=dt_u)
            ds_dt = savgol_filter(scale_s, w_use, poly, deriv=1, delta=dt_u)
        elif n >= 2:
            dv_dt = np.gradient(v_norm, dt_u)
            ds_dt = np.gradient(scale_s, dt_u)
        else:
            dv_dt = np.zeros(n)
            ds_dt = np.zeros(n)

        moving = v_norm >= min_v
        a_b = np.where(moving, dv_dt, 0.0)

        pos = np.arange(n, dtype=int)
        edge_w = min(half_w, max(1, n // 4))
        warmup_mask = (pos < edge_w) | (pos >= (n - edge_w))
        border_mask = df.loc[idx, "is_border_clipped"].to_numpy(dtype=bool)
        a_c = np.where(warmup_mask | border_mask, 0.0, a_b)

        df.loc[idx, "a_B"] = np.round(a_b, 4)
        df.loc[idx, "a_C"] = np.round(a_c, 4)
        df.loc[idx, "ds_dt_rel"] = np.round(ds_dt / scale_s, 4)
        df.loc[idx, "seg_pos"] = pos
        df.loc[idx, "seg_len"] = n
        df.loc[idx, "is_warmup_edge"] = warmup_mask

    return df


def read_specific_frames(video_path: Path, target_frames: set[int]) -> dict[int, np.ndarray]:
    """Videodan yalnızca istenen frame_idx karelerini BGR olarak okur."""
    found: dict[int, np.ndarray] = {}
    if not target_frames or not video_path.is_file():
        return found
    cap = cv2.VideoCapture(str(video_path))
    try:
        for f_idx in sorted(target_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok, frame = cap.read()
            if ok and frame is not None:
                found[int(f_idx)] = frame
    finally:
        cap.release()
    return found


def render_diagnostic_figure(
    video_path: Path,
    df: pd.DataFrame,
    top_events: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """En sert 3 Yöntem-A fren olayı için sol: video karesi, sağ: A vs B vs C eğrisi çizer."""
    chosen = top_events[:3]
    if not chosen:
        return

    frames = read_specific_frames(video_path, {int(e["frame_idx"]) for e in chosen})
    fig, axes = plt.subplots(len(chosen), 2, figsize=(15, 4.2 * len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray([axes])

    fig.suptitle(
        f"Faz 3 Sahte Fren Röntgeni — {video_path.name} (A: a_px/s | B: d(v_norm)/dt | C: B + Kenar/Giriş Maskesi)",
        fontsize=12,
        fontweight="bold",
    )

    for row_idx, ev in enumerate(chosen):
        tid = int(ev["track_id"])
        f_idx = int(ev["frame_idx"])
        t_ev = float(ev["timestamp_sec"])

        # Sol panel: Olay anı video karesi + kutu
        ax_img = axes[row_idx, 0]
        bgr = frames.get(f_idx)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x1, y1, x2, y2 = int(ev["x1"]), int(ev["y1"]), int(ev["x2"]), int(ev["y2"])
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (255, 40, 40), 4)
            ax_img.imshow(rgb)
        ax_img.set_title(
            f"#{tid} ({ev['dominant_class']}) @ f={f_idx} (t={t_ev:.2f}s) | "
            f"kenar={ev['dist_to_border_px']}px | seg={ev['seg_pos']}/{ev['seg_len']} | ds/s={ev['ds_dt_rel']:+.2f}/s",
            fontsize=9,
        )
        ax_img.axis("off")

        # Sağ panel: A vs B vs C ivme zaman serisi
        ax_plt = axes[row_idx, 1]
        g = df[(df["track_id"] == tid) & (df["segment_id"] == int(ev["segment_id"]))].sort_values("frame_idx")
        ts = g["timestamp_sec"].to_numpy()
        ax_plt.plot(ts, g["a_A"].to_numpy(), color="#d62728", linewidth=1.6, alpha=0.85, label="A: Mevcut (a_px/s)")
        ax_plt.plot(ts, g["a_B"].to_numpy(), color="#1f77b4", linewidth=1.8, alpha=0.90, label="B: d(v_norm)/dt")
        ax_plt.plot(ts, g["a_C"].to_numpy(), color="#2ca02c", linewidth=2.2, label="C: B + Kenar/Giriş Maskesi")
        ax_plt.axhline(-1.5, color="black", linestyle="--", linewidth=1.0, label="Sert fren (-1.5)")
        ax_plt.axvline(t_ev, color="red", linestyle=":", linewidth=1.2)
        ax_plt.set_ylabel("Boylamasına İvme (bl/s²)")
        ax_plt.set_xlabel("Zaman (sn)")
        ax_plt.set_title(
            f"Olay anı: A={ev['a_A']:+.2f} | B={ev['a_B']:+.2f} | C={ev['a_C']:+.2f} | v={ev['speed_norm']:.2f} bl/s",
            fontsize=9,
        )
        ax_plt.legend(fontsize=8, loc="lower right")
        ax_plt.grid(alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=135, bbox_inches="tight")
    plt.close(fig)


def summarize_clip(video_name: str, video_path: Path, df: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Klip için kompakt özet sözlüğü ve en sert 5 Yöntem-A fren olayını döndürür."""
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for m in ("a_A", "a_B", "a_C"):
        counts[m] = {}
        for thr in THRESHOLDS:
            sub = df[df[m] <= thr]
            counts[m][f"le_{thr}"] = {
                "frames": int(len(sub)),
                "tracks": int(sub["track_id"].nunique()),
            }

    # Yöntem A <= -1.5 sahte/gerçek fren röntgeni
    spikes_a = df[df["a_A"] <= -1.5]
    n_sp = len(spikes_a)
    if n_sp > 0:
        xray = {
            "total_frames_a_le_m15": int(n_sp),
            "unique_tracks_a_le_m15": int(spikes_a["track_id"].nunique()),
            "border_clipped_pct": round(float(spikes_a["is_border_clipped"].mean() * 100.0), 1),
            "warmup_edge_pct": round(float(spikes_a["is_warmup_edge"].mean() * 100.0), 1),
            "border_or_warmup_pct": round(
                float((spikes_a["is_border_clipped"] | spikes_a["is_warmup_edge"]).mean() * 100.0), 1
            ),
            "receding_ds_lt_0_pct": round(float((spikes_a["ds_dt_rel"] < 0.0).mean() * 100.0), 1),
        }
    else:
        xray = {"total_frames_a_le_m15": 0}

    # Her track'in en negatif Yöntem-A anı (en sert 5 araç)
    top_events: list[dict[str, Any]] = []
    if not df.empty:
        idx_min = df.groupby("track_id")["a_A"].idxmin()
        worst = df.loc[idx_min].sort_values("a_A").head(5)
        for r in worst.itertuples(index=False):
            top_events.append(
                {
                    "track_id": int(r.track_id),
                    "segment_id": int(r.segment_id),
                    "dominant_class": str(r.dominant_class),
                    "frame_idx": int(r.frame_idx),
                    "timestamp_sec": round(float(r.timestamp_sec), 2),
                    "a_A": round(float(r.a_A), 2),
                    "a_B": round(float(r.a_B), 2),
                    "a_C": round(float(r.a_C), 2),
                    "speed_norm": round(float(r.speed_norm), 2),
                    "dist_to_border_px": round(float(r.dist_to_border_px), 1),
                    "is_border_clipped": bool(r.is_border_clipped),
                    "is_warmup_edge": bool(r.is_warmup_edge),
                    "seg_pos": int(r.seg_pos),
                    "seg_len": int(r.seg_len),
                    "ds_dt_rel": round(float(r.ds_dt_rel), 3),
                    "x1": round(float(r.x1), 1),
                    "y1": round(float(r.y1), 1),
                    "x2": round(float(r.x2), 1),
                    "y2": round(float(r.y2), 1),
                }
            )

    summary = {
        "video": video_name,
        "total_rows": int(len(df)),
        "unique_tracks": int(df["track_id"].nunique()),
        "method_counts": counts,
        "method_A_le_m15_xray": xray,
        "top5_worst_A_tracks": [
            {k: v for k, v in ev.items() if k not in ("x1", "y1", "x2", "y2")}
            for ev in top_events
        ],
    }
    return summary, top_events


def main() -> int:
    cfg = load_kinematics_config(PROJECT_ROOT / "configs" / "default.yaml")
    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = out_dir / "figures"
    dev_dir = PROJECT_ROOT / "data" / "dev"

    all_summaries: list[dict[str, Any]] = []
    saved_pngs: list[str] = []

    print("=" * 102)
    print("FAZ 3 KİNEMATİK SAHTE FREN RÖNTGENİ — A (Mevcut) vs B (d(v_norm)/dt) vs C (B + Kenar/Giriş Maskesi)")
    print("=" * 102)

    for video_name, csv_name in DEFAULT_TARGETS:
        csv_path = out_dir / csv_name
        video_path = dev_dir / video_name
        if not csv_path.is_file() or not video_path.is_file():
            print(f"[ATLANDI] Eksik dosya: {csv_name} veya {video_name}")
            continue

        meta = inspect_video(video_path, check_duplicates=False)
        tracks_df = pd.read_csv(csv_path)
        fps = estimate_fps(tracks_df)
        kin_df = compute_kinematics(tracks_df, config=cfg, fps=fps)
        diag_df = add_abc_methods(kin_df, int(meta["width"]), int(meta["height"]), fps, cfg)

        summary, top_events = summarize_clip(video_name, video_path, diag_df)
        all_summaries.append(summary)

        png_path = fig_dir / f"phase3_diag_{video_path.stem}.png"
        render_diagnostic_figure(video_path, diag_df, top_events, png_path)
        saved_pngs.append(str(png_path.relative_to(PROJECT_ROOT)))

        c = summary["method_counts"]
        xr = summary["method_A_le_m15_xray"]
        print(f"\n[{video_name}] (satır={summary['total_rows']}, ID={summary['unique_tracks']}, FPS={fps:.2f})")
        for thr in THRESHOLDS:
            k = f"le_{thr}"
            print(
                f"  Eşik <= {thr:>4.1f} bl/s² | "
                f"A: {c['a_A'][k]['frames']:>4d} kare ({c['a_A'][k]['tracks']:>2d} ID) | "
                f"B: {c['a_B'][k]['frames']:>4d} kare ({c['a_B'][k]['tracks']:>2d} ID) | "
                f"C: {c['a_C'][k]['frames']:>4d} kare ({c['a_C'][k]['tracks']:>2d} ID)"
            )
        if xr.get("total_frames_a_le_m15", 0) > 0:
            print(
                f"  Röntgen (A <= -1.5): kenar_kırpma=%{xr['border_clipped_pct']} | "
                f"giriş/çıkış_kenarı=%{xr['warmup_edge_pct']} | "
                f"kenar_veya_giriş=%{xr['border_or_warmup_pct']} | "
                f"uzaklaşan(ds<0)=%{xr['receding_ds_lt_0_pct']}"
            )
        print(f"  [PNG] {png_path}")

    out_json = out_dir / "phase3_diag_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {"border_margin_px": BORDER_MARGIN_PX, "clips": all_summaries, "pngs": saved_pngs},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[JSON Kaydedildi — kompakt özet] {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
