"""Faz 4 Prototip — Yörünge + DIP Morfoloji Aktif Yol Maskesi & Leave-One-Track-Out Akış Alanı.

Karar 009 tasarımını `src/roi.py` modülüne geçirmeden önce `data/dev/` üzerindeki hazır
`outputs/*_tracks.csv` dosyalarıyla hem sayısal hem görsel (`outputs/figures/phase4_roi_*.png`)
olarak doğrular.

Çalıştırma (`Proje/Codes/` kökünden):
    python experiments/phase4_roi_prototype.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kinematics import compute_kinematics, load_kinematics_config  # noqa: E402
from src.preprocess import inspect_video  # noqa: E402

DEFAULT_TARGETS: list[tuple[str, str]] = [
    ("dev_01_normal.mp4", "dev_01_normal_tracks.csv"),
    ("dev_04_wrongway.mp4", "dev_04_tracks.csv"),
    ("dev_05_decel.mp4", "dev_05_decel_tracks.csv"),
]

# Prototip hiperparametreleri (doğrulandıktan sonra configs/default.yaml `roi:` bloğuna taşınacak)
PARKED_MAX_NET_DISP_SCALE: float = 0.80  # toplam net yer değiştirme / medyan ölçek
PARKED_MAX_P95_SPEED: float = 0.25       # body-lengths/s
MIN_TRACK_DURATION_SEC: float = 0.50     # bundan kısa izler gürültü sayılır (akışa girmez)
ROAD_DISK_SCALE_RATIO: float = 0.50      # hareketli nokta diski yarıçapı = 0.50 * scale_smooth
FLOW_MIN_SPEED: float = 0.20             # akış referansına girecek minimum hız (bl/s)
FLOW_RADIUS_SCALE_MULT: float = 1.15     # yakın geniş şeritlerde kapsama, uzakta scale ile daralır
FLOW_MIN_RADIUS_PX: float = 10.0         # uzak perspektifte karşı şeride taşmayı önleyen alt sınır
FLOW_MIN_NEIGHBOR_TRACKS: int = 2        # tenha kliplerde de çalışması için en az 2 farklı komşu araç
FLOW_MIN_CONSISTENCY: float = 0.75       # yön tutarlılığı R eşiği (çift yönlü şerit / kavşak göbeği koruması)
WRONG_WAY_COS_THRESH: float = -0.50      # cos(phi) < -0.50 (~120°+ ters açı)
WRONG_WAY_MIN_FRAMES: int = 10           # kısa jitter'ı elemek için süreklilik ön-kontrolü


def detect_parked_tracks(kin_df: pd.DataFrame) -> set[int]:
    """Baştan sona neredeyse hiç yer değiştirmeyen (park/durağan) `track_id` kümesini döndürür."""
    parked: set[int] = set()
    for tid, grp in kin_df.groupby("track_id", sort=False):
        g = grp.sort_values("frame_idx")
        gx = g["gx_smooth"].to_numpy(dtype=float)
        gy = g["gy_smooth"].to_numpy(dtype=float)
        med_scale = max(1.0, float(np.median(g["scale_smooth"].to_numpy(dtype=float))))
        net_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0]))
        p95_speed = float(np.percentile(g["speed_norm"].to_numpy(dtype=float), 95))
        if (net_disp / med_scale) < PARKED_MAX_NET_DISP_SCALE and p95_speed < PARKED_MAX_P95_SPEED:
            parked.add(int(tid))
    return parked


def detect_short_tracks(kin_df: pd.DataFrame) -> set[int]:
    """Yaşam süresi `MIN_TRACK_DURATION_SEC` altında kalan çok kısa gürültü izlerini döndürür."""
    short: set[int] = set()
    for tid, grp in kin_df.groupby("track_id", sort=False):
        dur = float(grp["timestamp_sec"].max() - grp["timestamp_sec"].min())
        if dur < MIN_TRACK_DURATION_SEC:
            short.add(int(tid))
    return short


def build_active_road_mask(
    kin_df: pd.DataFrame,
    width: int,
    height: int,
    parked_ids: set[int],
) -> np.ndarray:
    """Hareketli araç izlerinden klasik DIP morfolojisi (`MORPH_CLOSE` + `dilate`) ile yol maskesi üretir."""
    mask = np.zeros((height, width), dtype=np.uint8)
    moving = kin_df[(~kin_df["track_id"].isin(parked_ids)) & (kin_df["speed_norm"] >= FLOW_MIN_SPEED)]
    if moving.empty:
        return mask

    xs = np.clip(np.round(moving["gx_smooth"].to_numpy(dtype=float)).astype(int), 0, width - 1)
    ys = np.clip(np.round(moving["gy_smooth"].to_numpy(dtype=float)).astype(int), 0, height - 1)
    radii = np.clip(
        np.round(moving["scale_smooth"].to_numpy(dtype=float) * ROAD_DISK_SCALE_RATIO).astype(int),
        4,
        max(8, int(min(width, height) * 0.08)),
    )
    for x, y, r in zip(xs, ys, radii):
        cv2.circle(mask, (int(x), int(y)), int(r), 255, thickness=-1)

    close_k = max(15, int(round(min(width, height) * 0.035)) | 1)
    dilate_k = max(7, int(round(min(width, height) * 0.012)) | 1)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
    )
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)))
    return mask


def compute_loto_flow(
    kin_df: pd.DataFrame,
    width: int,
    parked_ids: set[int],
    short_ids: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Leave-One-Track-Out perspektife duyarlı yerel akış yönü, tutarlılık R ve kosinüs benzerliği."""
    n = len(kin_df)
    exp_heading = np.full(n, np.nan, dtype=float)
    flow_conf = np.zeros(n, dtype=float)
    flow_cos = np.full(n, np.nan, dtype=float)
    n_neighbors = np.zeros(n, dtype=int)

    excluded = parked_ids | short_ids
    valid_ref_mask = (
        (~kin_df["track_id"].isin(excluded))
        & (~kin_df["is_border_clipped"])
        & (kin_df["speed_norm"] >= FLOW_MIN_SPEED)
        & kin_df["heading_rad"].notna()
    )
    ref_df = kin_df.loc[valid_ref_mask]
    if ref_df.empty:
        return exp_heading, flow_conf, flow_cos, n_neighbors

    # Her track'ten en fazla 3 karede bir referans noktası alarak hız + eşit katkı sağla
    ref_sub = ref_df.iloc[::3] if len(ref_df) > 1500 else ref_df
    ref_pts = ref_sub[["gx_smooth", "gy_smooth"]].to_numpy(dtype=float)
    ref_tids = ref_sub["track_id"].to_numpy(dtype=int)
    ref_h = ref_sub["heading_rad"].to_numpy(dtype=float)
    ref_ux = np.cos(ref_h)
    ref_uy = np.sin(ref_h)
    tree = cKDTree(ref_pts)

    gx_all = kin_df["gx_smooth"].to_numpy(dtype=float)
    gy_all = kin_df["gy_smooth"].to_numpy(dtype=float)
    sc_all = kin_df["scale_smooth"].to_numpy(dtype=float)
    tid_all = kin_df["track_id"].to_numpy(dtype=int)
    h_all = kin_df["heading_rad"].to_numpy(dtype=float)
    mov_all = valid_ref_mask.to_numpy(dtype=bool)

    min_r = FLOW_MIN_RADIUS_PX
    max_r = width * 0.12

    for i in np.flatnonzero(mov_all):
        radius = float(np.clip(sc_all[i] * FLOW_RADIUS_SCALE_MULT, min_r, max_r))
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
        if len(uniq_tids) < FLOW_MIN_NEIGHBOR_TRACKS:
            continue

        # Her benzersiz komşu araç eşit oy kullansın (yavaş araçlar baskın çıkmasın)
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

        r_consistency = float(np.hypot(vote_ux, vote_uy) / len(uniq_tids))
        flow_conf[i] = r_consistency
        if r_consistency >= FLOW_MIN_CONSISTENCY:
            exp_h = float(np.arctan2(vote_uy, vote_ux))
            exp_heading[i] = exp_h
            flow_cos[i] = float(np.cos(h_all[i] - exp_h))

    return exp_heading, flow_conf, flow_cos, n_neighbors


def render_prototype_figure(
    video_path: Path,
    df: pd.DataFrame,
    road_mask: np.ndarray,
    ww_ids: list[int],
    out_png: Path,
) -> None:
    """Sol: otomatik aktif yol maskesi + park/hareketli izler | Sağ: akış okları + ters yön adayları."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok or bgr is None:
        return

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    fig.suptitle(
        f"Faz 4 Prototip (Karar 009) — {video_path.name} | Ters yön aday IDs={ww_ids}",
        fontsize=12,
        fontweight="bold",
    )

    # Sol panel: aktif yol maskesi bindirme + izler
    overlay = rgb.copy()
    green = np.zeros_like(rgb)
    green[:, :, 1] = 220
    m_bool = road_mask > 0
    overlay[m_bool] = (0.68 * rgb[m_bool] + 0.32 * green[m_bool]).astype(np.uint8)
    ax1.imshow(overlay)
    for tid, grp in df.groupby("track_id", sort=False):
        g = grp.sort_values("frame_idx")
        color = "#ffd000" if bool(g["is_parked"].iloc[0]) else "#00e5ff"
        lw = 1.6 if bool(g["is_parked"].iloc[0]) else 0.9
        ax1.plot(g["gx_smooth"], g["gy_smooth"], color=color, linewidth=lw, alpha=0.75)
    ax1.set_title("Otomatik Aktif Yol Maskesi (Yeşil) | Hareketli (Camgöbeği) | Park (Sarı)", fontsize=9.5)
    ax1.axis("off")

    # Sağ panel: kaba ızgara akış okları + ters yön aday izleri
    ax2.imshow((rgb * 0.65).astype(np.uint8))
    gx_n, gy_n = 14, 10
    valid = df[df["expected_heading_rad"].notna()]
    if not valid.empty:
        cx_arr = np.clip((valid["gx_smooth"].to_numpy() / w * gx_n).astype(int), 0, gx_n - 1)
        cy_arr = np.clip((valid["gy_smooth"].to_numpy() / h * gy_n).astype(int), 0, gy_n - 1)
        eh = valid["expected_heading_rad"].to_numpy()
        for gy_i in range(gy_n):
            for gx_i in range(gx_n):
                cm = (cx_arr == gx_i) & (cy_arr == gy_i)
                if np.count_nonzero(cm) < 5:
                    continue
                ux = float(np.mean(np.cos(eh[cm])))
                uy = float(np.mean(np.sin(eh[cm])))
                if np.hypot(ux, uy) < 0.55:
                    continue
                px = (gx_i + 0.5) * (w / gx_n)
                py = (gy_i + 0.5) * (h / gy_n)
                scale_arrow = min(w, h) * 0.045
                ax2.arrow(
                    px,
                    py,
                    ux * scale_arrow,
                    uy * scale_arrow,
                    color="#76ff03",
                    width=1.8,
                    head_width=10,
                    alpha=0.85,
                )

    for tid in ww_ids:
        g = df[df["track_id"] == tid].sort_values("frame_idx")
        ax2.plot(g["gx_smooth"], g["gy_smooth"], color="#ff1744", linewidth=2.6, alpha=0.95)
        ax2.scatter(g["gx_smooth"].iloc[0], g["gy_smooth"].iloc[0], color="#ffea00", s=40, zorder=5)
        ax2.text(
            float(g["gx_smooth"].iloc[len(g) // 2]),
            float(g["gy_smooth"].iloc[len(g) // 2]) - 8,
            f"#{tid}",
            color="white",
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "#ff1744", "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
        )
    ax2.set_title("Leave-One-Track-Out Akış Okları (Yeşil) & cos < -0.50 Adayları (Kırmızı)", fontsize=9.5)
    ax2.axis("off")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(out_png, dpi=135, bbox_inches="tight")
    plt.close(fig)


def run_clip(video_name: str, csv_name: str, kin_cfg: dict[str, Any]) -> None:
    video_path = PROJECT_ROOT / "data" / "dev" / video_name
    csv_path = PROJECT_ROOT / "outputs" / csv_name
    if not video_path.is_file() or not csv_path.is_file():
        print(f"[ATLANDI] Eksik dosya: {video_name} veya {csv_name}")
        return

    meta = inspect_video(video_path, check_duplicates=False)
    w, h = int(meta["width"]), int(meta["height"])
    tracks_df = pd.read_csv(csv_path)
    kin_df = compute_kinematics(tracks_df, config=kin_cfg, frame_size=(w, h))

    parked_ids = detect_parked_tracks(kin_df)
    short_ids = detect_short_tracks(kin_df)
    road_mask = build_active_road_mask(kin_df, w, h, parked_ids | short_ids)
    exp_h, flow_conf, flow_cos, n_nb = compute_loto_flow(kin_df, w, parked_ids, short_ids)

    xs = np.clip(np.round(kin_df["gx_smooth"].to_numpy(dtype=float)).astype(int), 0, w - 1)
    ys = np.clip(np.round(kin_df["gy_smooth"].to_numpy(dtype=float)).astype(int), 0, h - 1)

    df = kin_df.copy()
    df["is_parked"] = df["track_id"].isin(parked_ids)
    df["is_short_track"] = df["track_id"].isin(short_ids)
    df["in_roi"] = road_mask[ys, xs] > 0
    df["expected_heading_rad"] = np.round(exp_h, 4)
    df["flow_confidence"] = np.round(flow_conf, 4)
    df["flow_cos_sim"] = np.round(flow_cos, 4)
    df["flow_neighbor_tracks"] = n_nb

    ww_rows = df[
        df["in_roi"]
        & (~df["is_parked"])
        & (~df["is_short_track"])
        & (~df["is_border_clipped"])
        & (df["flow_cos_sim"] < WRONG_WAY_COS_THRESH)
    ]
    ww_counts = ww_rows.groupby("track_id").size()
    ww_ids = sorted(int(tid) for tid, cnt in ww_counts.items() if cnt >= WRONG_WAY_MIN_FRAMES)

    road_pct = float((road_mask > 0).mean() * 100.0)
    flow_valid_pct = float(df["expected_heading_rad"].notna().mean() * 100.0)
    print(
        f"[{video_name}] ID={df['track_id'].nunique()} | park={len(parked_ids)} | kısa={len(short_ids)} | "
        f"yol_maskesi=%{road_pct:.1f} | akış_geçerli=%{flow_valid_pct:.1f} | "
        f"cos<-0.5: {len(ww_rows)} kare | aday_IDs(>={WRONG_WAY_MIN_FRAMES}f)={ww_ids}"
    )
    for tid in ww_ids:
        sub = ww_rows[ww_rows["track_id"] == tid]
        all_valid = df[(df["track_id"] == tid) & df["flow_cos_sim"].notna()]
        ww_ratio = len(sub) / max(1, len(all_valid))
        print(
            f"   -> #{tid} ({sub['dominant_class'].iloc[0]}): {len(sub)}/{len(all_valid)} geçerli kare "
            f"(%{ww_ratio * 100:.0f}) | t={sub['timestamp_sec'].min():.1f}–{sub['timestamp_sec'].max():.1f}s | "
            f"tüm_iz_med_cos={all_valid['flow_cos_sim'].median():+.2f} | med_R={sub['flow_confidence'].median():.2f}"
        )

    out_png = PROJECT_ROOT / "outputs" / "figures" / f"phase4_roi_{video_path.stem}.png"
    render_prototype_figure(video_path, df, road_mask, ww_ids, out_png)
    print(f"   [PNG] {out_png.relative_to(PROJECT_ROOT)}")


def main() -> int:
    kin_cfg = load_kinematics_config(PROJECT_ROOT / "configs" / "default.yaml")
    print("=" * 92)
    print("FAZ 4 PROTOTİP — YÖRÜNGE + MORFOLOJİ AKTİF YOL MASKESİ & LEAVE-ONE-TRACK-OUT AKIŞ ALANI")
    print("=" * 92)
    for video_name, csv_name in DEFAULT_TARGETS:
        run_clip(video_name, csv_name, kin_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
