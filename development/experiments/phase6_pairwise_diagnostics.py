"""Faz 6 Çift-Bazlı Etkileşim & DIP Çarpışma Röntgeni (v2).

v2 iyileştirmeleri (`data/dev/` v1 bulgularına göre):
1. Kenar/ufuk sıkışması filtresi: `border[i] or border[j]`, `min_scale >= 24 px`, paralel hız koruması.
2. Perspektif-temiz lokal OSD: `-1.5s` tabanı yerine `scale_smooth` & yumuşak aspect trendinden anlık sapma.
3. Çift-bazlı ön karar etiketi (`near_miss` / `collision`) ile `dev_01` vs `dev_03` ayrım testi.
4. Yol içi ani duran araç + geriye dönük lokal Farnebäck/Sobel (Blind-Impact DIP Rescue):
   gece/parlama/10 FPS bulanıklığında YOLO'nun çarpma anında kaçırdığı ama sonrasında aktif yol
   içinde duran enkazları (`dev_02_collision` t=18->23s gibi) lokal akış darbesiyle yakalama testi.

Çalıştırma (`Proje/Codes/` kökünden):
    python experiments/phase6_pairwise_diagnostics.py --all-dev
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomalies import _group_intervals  # noqa: E402
from src.detect_track import detect_and_track_video  # noqa: E402
from src.kinematics import compute_kinematics  # noqa: E402
from src.preprocess import inspect_video, iter_clean_frames, load_preprocess_config  # noqa: E402
from src.roi import compute_roi_and_flow  # noqa: E402

DEFAULT_CLIPS: tuple[str, ...] = (
    "dev_02_collision.mp4",
    "dev_03_nearmiss.mp4",
    "dev_01_normal.mp4",
)
ALL_DEV_CLIPS: tuple[str, ...] = (
    "dev_01_normal.mp4",
    "dev_02_collision.mp4",
    "dev_03_nearmiss.mp4",
    "dev_04_wrongway.mp4",
    "dev_05_decel.mp4",
    "dev_06_dark.mp4",
)


def _find_or_create_tracks(video_path: Path, config_path: Path) -> pd.DataFrame:
    """`outputs/` altında hazır tracks CSV'si varsa okur, yoksa Layer 1–2 çalıştırıp kaydeder."""
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    short_prefix = "_".join(stem.split("_")[:2])
    candidates = [
        out_dir / f"{stem}_tracks.csv",
        out_dir / f"{short_prefix}_tracks.csv",
    ]
    for path in candidates:
        if path.is_file():
            print(f"  [CSV] Yüklendi: {path.relative_to(PROJECT_ROOT)}")
            return pd.read_csv(path)

    print(f"  [TRACK] Hazır CSV yok, YOLO26m + ByteTrack çalışıyor: {video_path.name} ...")
    df = detect_and_track_video(video_path, config_path=config_path)
    df.to_csv(candidates[0], index=False, encoding="utf-8")
    print(f"  [CSV] Kaydedildi: {candidates[0].relative_to(PROJECT_ROOT)} ({len(df)} satır)")
    return df


def _bbox_overlap(b1: np.ndarray, b2: np.ndarray) -> tuple[float, float]:
    """İki `[x1, y1, x2, y2]` kutusu için `(IoU, IoMin)` döndürür."""
    ix1, iy1 = max(float(b1[0]), float(b2[0])), max(float(b1[1]), float(b2[1]))
    ix2, iy2 = min(float(b1[2]), float(b2[2])), min(float(b1[3]), float(b2[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    a1 = max(1.0, float(b1[2] - b1[0]) * float(b1[3] - b1[1]))
    a2 = max(1.0, float(b2[2] - b2[0]) * float(b2[3] - b2[1]))
    return inter / max(1.0, a1 + a2 - inter), inter / min(a1, a2)


def _angle_diff_deg(a: np.ndarray) -> float:
    """Geçerli yön dizisi (`heading_rad`) içindeki maksimum açısal kırılmayı (derece) ölçer."""
    valid = a[np.isfinite(a)]
    if len(valid) < 2:
        return 0.0
    diffs = np.abs(np.arctan2(np.sin(valid - valid[0]), np.cos(valid - valid[0])))
    return float(np.degrees(np.max(diffs)))


def _expand_clamp_roi(box: list[float], pad_ratio: float, fw: int, fh: int, min_pad: float = 16.0) -> tuple[int, int, int, int]:
    """Verilen `[x1, y1, x2, y2]` kutusunu `pad_ratio` oranında genişletip kare sınırlarına kırpar."""
    w, h = max(16.0, box[2] - box[0]), max(16.0, box[3] - box[1])
    px, py = max(min_pad, pad_ratio * w), max(min_pad, pad_ratio * h)
    return (
        max(0, int(np.floor(box[0] - px))),
        max(0, int(np.floor(box[1] - py))),
        min(fw, int(np.ceil(box[2] + px))),
        min(fh, int(np.ceil(box[3] + py))),
    )


def mine_pair_candidates(roi_df: pd.DataFrame, min_scale_px: float = 24.0) -> list[dict[str, Any]]:
    """Kenar/ufuk ve paralel şerit korumalı çift adaylarını (TTC/CPA veya yaklaşan temas) toplar."""
    valid = roi_df[~roi_df["is_short_track"].astype(bool)].copy()
    if valid.empty:
        return []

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
        parked = grp["is_parked"].to_numpy(dtype=bool)
        border = grp["is_border_clipped"].to_numpy(dtype=bool)
        in_roi = grp["in_roi"].to_numpy(dtype=bool)
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)

        n = len(grp)
        for i in range(n):
            if border[i] or sc[i] < min_scale_px:
                continue
            for j in range(i + 1, n):
                if border[j] or sc[j] < min_scale_px:
                    continue
                if (parked[i] and parked[j]) or not (in_roi[i] or in_roi[j]):
                    continue

                s_ij = 0.5 * (sc[i] + sc[j])
                dx, dy = gx[j] - gx[i], gy[j] - gy[i]
                dist_px = float(np.hypot(dx, dy))
                d_norm = dist_px / s_ij
                if d_norm > 3.5:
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
                # Paralel giden/uzaklaşan araçları ele: gerçek pozitif yaklaşma şartı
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
        for lo, hi in _group_intervals(ts_arr, max_gap_sec=0.50):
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

    candidates.sort(key=lambda c: (c["min_d_bl"] - 0.8 * c["max_iou"] + 0.15 * min(c["min_ttc"], 5.0)))
    return candidates


def enrich_kinematics_post_osd(
    roi_df: pd.DataFrame,
    candidates: list[dict[str, Any]],
    frame_size: tuple[int, int],
) -> None:
    """Kinematik şok, olay sonrası momentum çöküşü ve perspektif-temiz lokal OSD hesaplar."""
    if not candidates:
        return
    fw, fh = float(frame_size[0]), float(frame_size[1])
    t_video_end = float(roi_df["timestamp_sec"].max())
    by_tid = {int(tid): g.sort_values("frame_idx") for tid, g in roi_df.groupby("track_id", sort=False)}

    for c in candidates:
        tid_a, tid_b = c["pair"]
        t_pk = float(c["peak_sec"])
        ga, gb = by_tid.get(tid_a), by_tid.get(tid_b)
        if ga is None or gb is None:
            continue

        c["classes"] = [str(ga["dominant_class"].iloc[0]), str(gb["dominant_class"].iloc[0])]
        c["any_parked"] = bool(ga["is_parked"].iloc[0]) or bool(gb["is_parked"].iloc[0])
        min_acc, max_drop, max_lat, max_turn = 0.0, 0.0, 0.0, 0.0
        post_stopped, lost_mid = False, False
        pre_vs, post_vs, lost_flags = [], [], []
        osd_sc_max, osd_asp_max = 0.0, 0.0

        for g in (ga, gb):
            t_col = g["timestamp_sec"].to_numpy(dtype=float)
            shock_g = g[(t_col >= t_pk - 0.8) & (t_col <= t_pk + 0.6)]
            if not shock_g.empty:
                av = shock_g[shock_g["accel_valid"].astype(bool)]
                if not av.empty:
                    min_acc = min(min_acc, float(av["accel_long_norm"].min()))
                    max_drop = max(max_drop, float(av["rel_speed_drop"].max()))
                    max_lat = max(max_lat, float(np.abs(av["accel_lat_norm"]).max()))
                mv = shock_g[shock_g["speed_norm"] >= 0.30]
                if len(mv) >= 2:
                    max_turn = max(max_turn, _angle_diff_deg(mv["heading_rad"].to_numpy(dtype=float)))

            pre_g = g[(t_col >= t_pk - 1.5) & (t_col <= t_pk - 0.3)]
            post_g = g[(t_col >= t_pk + 0.3) & (t_col <= t_pk + 2.0)]
            pre_v = float(pre_g["speed_norm"].quantile(0.75)) if not pre_g.empty else float(g["speed_norm"].max())
            pre_vs.append(round(pre_v, 2))
            t_lost = False
            if not post_g.empty:
                post_v = float(post_g["speed_norm"].median())
                post_vs.append(round(post_v, 2))
                if pre_v >= 0.50 and post_v <= 0.25:
                    post_stopped = True
            else:
                post_vs.append(-1.0)
                t_last = float(t_col[-1])
                last_r = g.iloc[-1]
                # Kenardan normal çıkışları (<= 40 px) orta-kavşak iz kaybı sanma
                near_edge = (
                    float(last_r["x1"]) <= 40.0
                    or float(last_r["y1"]) <= 40.0
                    or (fw - float(last_r["x2"])) <= 40.0
                    or (fh - float(last_r["y2"])) <= 40.0
                )
                if (t_last <= t_pk + 0.5) and (not near_edge) and (t_video_end - t_last > 1.0):
                    t_lost = True
                    lost_mid = True
            lost_flags.append(t_lost)

            # Perspektif-temiz OSD: `scale_smooth` & hareketli medyan aspect trendinden anlık sapma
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
                    osd_asp_max = max(osd_asp_max, float(np.max(np.abs(np.log(np.maximum(1e-3, asp[win] / np.maximum(1e-3, asp_sm[win])))))))

        # Momentum kontrolü: hızlı/çarpan aracın kendisi durdu mu veya hızı >= %70 çöktü mü?
        fast_i = 0 if pre_vs[0] >= pre_vs[1] else 1
        fast_pre, fast_post = pre_vs[fast_i], post_vs[fast_i]
        fast_collapsed = (
            lost_flags[fast_i]
            or (fast_post >= 0.0 and (fast_post <= 0.40 or (fast_pre >= 0.60 and fast_post / fast_pre <= 0.30)))
        )

        c.update(
            {
                "min_accel": round(min_acc, 2),
                "max_drop": round(max_drop, 2),
                "max_lat": round(max_lat, 2),
                "max_turn_deg": round(max_turn, 1),
                "pre_v": pre_vs,
                "post_v": post_vs,
                "post_stopped": post_stopped,
                "fast_collapsed": fast_collapsed,
                "lost_mid": lost_mid,
                "osd_sc": round(osd_sc_max, 3),
                "osd_asp": round(osd_asp_max, 3),
            }
        )


def mine_midroad_stopped_clusters(roi_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Video ortasında aktif yol (`in_roi`) içinde yeni belirip duran araç/enkaz kümelerini bulur."""
    if roi_df.empty:
        return []
    t_video_start = float(roi_df["timestamp_sec"].min())
    stopped_tracks: list[dict[str, Any]] = []

    for tid, grp in roi_df.groupby("track_id", sort=True):
        g = grp.sort_values("frame_idx")
        dur = float(g["timestamp_sec"].iloc[-1] - g["timestamp_sec"].iloc[0])
        t_first = float(g["timestamp_sec"].iloc[0])
        # Başlangıçta zaten park olanları (t < 2.0s) ve çok kısa gürültüyü (< 1.2s) atla
        if (t_first - t_video_start) < 2.0 or dur < 1.2:
            continue
        if bool(g["is_border_clipped"].mean() > 0.3) or float(g["in_roi"].mean()) < 0.60:
            continue

        # Ya tüm ömrünce yavaş/durağan (kaza sonrası tespit) ya da son yarısında tamamen durmuş
        tail = g.iloc[len(g) // 2 :]
        med_v = float(g["speed_norm"].median())
        tail_v = float(tail["speed_norm"].median())
        gx = tail["gx_smooth"].to_numpy(dtype=float)
        gy = tail["gy_smooth"].to_numpy(dtype=float)
        med_sc = max(1.0, float(np.median(g["scale_smooth"].to_numpy(dtype=float))))
        tail_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0])) / med_sc
        if tail_v <= 0.20 and tail_disp <= 0.60 and (med_v <= 0.25 or float(g["speed_norm"].quantile(0.90)) >= 0.50):
            stopped_tracks.append(
                {
                    "tid": int(tid),
                    "t_first": round(t_first, 2),
                    "t_last": round(float(g["timestamp_sec"].iloc[-1]), 2),
                    "dur": round(dur, 2),
                    "med_v": round(med_v, 2),
                    "tail_v": round(tail_v, 2),
                    "cx": float(np.median(gx)),
                    "cy": float(np.median(gy)),
                    "scale": med_sc,
                    "box": [
                        float(g["x1"].median()),
                        float(g["y1"].median()),
                        float(g["x2"].median()),
                        float(g["y2"].median()),
                    ],
                }
            )

    # Mekansal ve zamansal olarak yakın yeni-duran izleri tek enkaz/olay kümesinde birleştir
    stopped_tracks.sort(key=lambda r: r["t_first"])
    clusters: list[dict[str, Any]] = []
    for tr in stopped_tracks:
        placed = False
        for cl in clusters:
            dist = float(np.hypot(tr["cx"] - cl["cx"], tr["cy"] - cl["cy"]))
            ref_s = max(20.0, 0.5 * (tr["scale"] + cl["scale"]))
            if dist <= 3.5 * ref_s and (tr["t_first"] - cl["t_last"]) <= 4.0:
                cl["tids"].append(tr["tid"])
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
                    "t_appear": tr["t_first"],
                    "t_last": tr["t_last"],
                    "cx": tr["cx"],
                    "cy": tr["cy"],
                    "scale": tr["scale"],
                    "box": list(tr["box"]),
                }
            )
    return clusters


def run_local_dip_batch(
    video_path: Path,
    specs: list[dict[str, Any]],
    prep_cfg: dict[str, Any],
) -> None:
    """Tek bir temiz-kare geçişinde tüm aday pencerelerin lokal Farnebäck OF + Sobel sinyallerini hesaplar."""
    if not specs:
        return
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
                max_side = max(ch, cw)
                if max_side > 160:
                    sc = 160.0 / float(max_side)
                    crop = cv2.resize(crop, (max(12, int(cw * sc)), max(12, int(ch * sc))), interpolation=cv2.INTER_AREA)
                s["crops"].append((ts, crop))

    for s in specs:
        crops = s["crops"]
        out = s["target"]
        if len(crops) < 4:
            continue
        prev_flow: np.ndarray | None = None
        prev_grad: np.ndarray | None = None
        base_fd, imp_fd, imp_t = [], [], []
        base_gd, imp_gd = [], []
        base_mag, imp_mag = [], []
        imp_chaos = []

        for k in range(1, len(crops)):
            t_cur, g_cur = crops[k]
            _, g_prev = crops[k - 1]
            flow = cv2.calcOpticalFlowFarneback(g_prev, g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            gx_s = cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3)
            gy_s = cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3)
            grad = cv2.magnitude(gx_s, gy_s)

            if prev_flow is not None and prev_grad is not None:
                fd = float(np.mean(np.hypot(flow[..., 0] - prev_flow[..., 0], flow[..., 1] - prev_flow[..., 1])))
                gd = float(np.mean(np.abs(grad - prev_grad)))
                m90 = float(np.percentile(mag, 90))
                if s["imp_lo"] <= t_cur <= s["imp_hi"]:
                    imp_fd.append(fd)
                    imp_gd.append(gd)
                    imp_mag.append(m90)
                    imp_t.append(t_cur)
                    act = mag >= max(0.5, float(np.percentile(mag, 75)))
                    if int(act.sum()) >= 10:
                        u_sum, v_sum = float(flow[..., 0][act].sum()), float(flow[..., 1][act].sum())
                        r_flow = float(np.hypot(u_sum, v_sum) / max(1e-6, float(mag[act].sum())))
                        imp_chaos.append(1.0 - r_flow)
                elif s["t_lo"] <= t_cur < s["imp_lo"]:
                    base_fd.append(fd)
                    base_gd.append(gd)
                    base_mag.append(m90)

            prev_flow, prev_grad = flow, grad

        if imp_fd and len(base_fd) >= 3:
            b_fd = max(0.15, float(np.median(base_fd)))
            b_gd = max(1.0, float(np.median(base_gd)))
            b_mg = max(0.20, float(np.median(base_mag)))
            pk_i = int(np.argmax(imp_fd))
            out["of_delta"] = round(imp_fd[pk_i] / b_fd, 2)
            out["of_mag"] = round(max(imp_mag) / b_mg, 2)
            out["of_chaos"] = round(max(imp_chaos), 3) if imp_chaos else 0.0
            out["grad_delta"] = round(max(imp_gd) / b_gd, 2)
            out["dip_peak_sec"] = round(float(imp_t[pk_i]), 2)


def preview_pair_label(c: dict[str, Any]) -> str:
    """Kalibrasyon testi için ön kural etiketi (`COLLISION` / `NEAR_MISS` / `-`)."""
    min_pre = min(c["pre_v"]) if c.get("pre_v") else 0.0
    max_pre = max(c["pre_v"]) if c.get("pre_v") else 0.0
    braked = (c["min_accel"] <= -1.10 and c["max_drop"] >= 0.35) or (c["max_drop"] >= 0.55)
    swerved = c["max_lat"] >= 1.80 and c["max_turn_deg"] >= 25.0
    evasive = braked or swerved

    # Çift-bazlı collision: fiziksel temas + pozitif yaklaşma + hızlı aracın momentum çöküşü + DIP/OSD darbesi
    contact = (c["min_d_bl"] <= 0.65) or (c["max_iou"] >= 0.15) or (c["max_iomin"] >= 0.40)
    of_d = float(c.get("of_delta") or 0.0)
    of_c = float(c.get("of_chaos") or 0.0)
    gr_d = float(c.get("grad_delta") or 0.0)
    dip_hit = (of_d >= 2.5 and gr_d >= 2.0) or (of_d >= 3.5 and of_c >= 0.35)
    osd_hit = (c["osd_sc"] >= 0.18 or c["osd_asp"] >= 0.25) and (c["max_turn_deg"] >= 25.0 or c["min_accel"] <= -2.0)
    if (
        contact
        and c["max_v_close"] >= 0.60
        and c["max_rel_v"] >= 0.70
        and max_pre >= 0.60
        and c["fast_collapsed"]
        and (dip_hit or osd_hit)
    ):
        return "COLLISION"

    # near_miss: iki taraf da hareketli + yüksek yaklaşma + dar TTC/CPA + kaçınma (yan açıda IoU<=0.40 izinli)
    if (
        not c["any_parked"]
        and min_pre >= 0.35
        and max_pre >= 0.80
        and c["max_v_close"] >= 1.00
        and c["min_ttc"] <= 1.50
        and c["min_cpa_bl"] <= 0.60
        and c["max_iou"] <= 0.40
        and evasive
    ):
        return "NEAR_MISS"
    return "-"


def preview_blind_collision(cl: dict[str, Any], t_video_end: float) -> str:
    """Blind-Impact DIP kurtarma ön kuralı: kalıcı yol-içi enkaz + şiddetli lokal akış/kenar darbesi."""
    dur = float(cl["t_last"]) - float(cl["t_appear"])
    persists = (len(cl["tids"]) >= 2 and dur >= 4.0) or (dur >= 6.0 and (t_video_end - float(cl["t_last"])) <= 1.5)
    dip_ok = (
        (cl.get("dip_peak_sec") or 0.0) >= 1.5
        and (cl.get("of_delta") or 0.0) >= 6.0
        and (cl.get("of_mag") or 0.0) >= 15.0
        and (cl.get("grad_delta") or 0.0) >= 6.0
        and (cl.get("of_chaos") or 0.0) >= 0.50
    )
    return "COLLISION(DIP)" if (persists and dip_ok) else "-"


def analyze_clip(video_name: str, config_path: Path, run_dip: bool, top_k: int) -> dict[str, Any]:
    """Tek bir dev klibinde hem çift adaylarını hem yol-içi ani-duran DIP adaylarını inceler."""
    video_path = PROJECT_ROOT / "data" / "dev" / video_name
    if not video_path.is_file():
        print(f"[UYARI] Video bulunamadı: {video_path}")
        return {"video": video_name, "error": "missing"}

    meta = inspect_video(video_path, check_duplicates=False)
    frame_size = (int(meta["width"]), int(meta["height"]))
    prep_cfg = load_preprocess_config(config_path)

    print(f"\n=== {video_name} ({frame_size[0]}x{frame_size[1]} @ {meta['fps']:.1f}fps, {meta['duration_sec']:.1f}s) ===")
    tracks_df = _find_or_create_tracks(video_path, config_path)
    kin_df = compute_kinematics(tracks_df, config_path=config_path, frame_size=frame_size)
    roi_df, _ = compute_roi_and_flow(kin_df, config_path=config_path, frame_size=frame_size)

    candidates = mine_pair_candidates(roi_df)
    enrich_kinematics_post_osd(roi_df, candidates, frame_size)
    stopped_clusters = mine_midroad_stopped_clusters(roi_df)
    t_video_end = float(roi_df["timestamp_sec"].max()) if not roi_df.empty else 0.0

    if run_dip:
        specs: list[dict[str, Any]] = []
        for c in candidates[: max(10, top_k)]:
            uboxes = c.get("_seg_uboxes") or [c["peak_ubox"]]
            ub = [min(b[0] for b in uboxes), min(b[1] for b in uboxes), max(b[2] for b in uboxes), max(b[3] for b in uboxes)]
            roi = _expand_clamp_roi(ub, 0.20, frame_size[0], frame_size[1])
            if roi[2] - roi[0] >= 12 and roi[3] - roi[1] >= 12:
                t_pk = float(c["peak_sec"])
                specs.append({"roi": roi, "t_lo": max(0.0, t_pk - 1.2), "t_hi": t_pk + 0.8, "imp_lo": t_pk - 0.35, "imp_hi": t_pk + 0.60, "crops": [], "target": c})

        for cl in stopped_clusters:
            roi = _expand_clamp_roi(cl["box"], 0.65, frame_size[0], frame_size[1], min_pad=40.0)
            if roi[2] - roi[0] >= 16 and roi[3] - roi[1] >= 16:
                ta = float(cl["t_appear"])
                specs.append({"roi": roi, "t_lo": max(0.0, ta - 6.0), "t_hi": ta + 0.6, "imp_lo": max(0.0, ta - 3.5), "imp_hi": ta + 0.5, "crops": [], "target": cl})

        run_local_dip_batch(video_path, specs, prep_cfg)

    for c in candidates:
        c.pop("_seg_uboxes", None)
        c["preview"] = preview_pair_label(c)

    print(f"Çift adayları: {len(candidates)} (ilk {min(top_k, len(candidates))})")
    if candidates:
        hdr = (
            f"{'Pair':<10} {'Prev':<9} {'t_pk':>5} {'d_bl':>5} {'TTC':>4} {'CPA':>4} {'vCls':>4} "
            f"{'IoU':>4} | {'aMin':>5} {'drop':>4} {'trn°':>4} | {'preV':<11} {'stp':>3} {'lst':>3} | "
            f"{'osdS':>5} {'osdR':>5} | {'ofD':>5} {'ofCh':>5} {'grD':>5}"
        )
        print(hdr)
        print("-" * len(hdr))
        for c in candidates[:top_k]:
            p_str = f"{c['pair'][0]}-{c['pair'][1]}"
            pv = f"{c['pre_v'][0]:.1f},{c['pre_v'][1]:.1f}"
            of_d = f"{c['of_delta']:>5.2f}" if c.get("of_delta") is not None else "    -"
            of_c = f"{c['of_chaos']:>5.3f}" if c.get("of_chaos") is not None else "    -"
            gr_d = f"{c['grad_delta']:>5.2f}" if c.get("grad_delta") is not None else "    -"
            print(
                f"{p_str:<10} {c['preview']:<9} {c['peak_sec']:>5.2f} {c['min_d_bl']:>5.2f} "
                f"{min(c['min_ttc'], 9.9):>4.2f} {c['min_cpa_bl']:>4.2f} {c['max_v_close']:>4.2f} "
                f"{c['max_iou']:>4.2f} | {c['min_accel']:>5.2f} {c['max_drop']:>4.2f} {c['max_turn_deg']:>4.0f} | "
                f"{pv:<11} {'Y' if c['post_stopped'] else '.':>3} {'Y' if c['lost_mid'] else '.':>3} | "
                f"{c['osd_sc']:>5.3f} {c['osd_asp']:>5.3f} | {of_d} {of_c} {gr_d}"
            )

    print(f"Yol-içi yeni-duran enkaz/araç kümeleri (Blind-Impact DIP): {len(stopped_clusters)}")
    for cl in stopped_clusters:
        cl["preview"] = preview_blind_collision(cl, t_video_end)
        print(
            f"   -> [{cl['preview']:<14}] IDs={cl['tids']} | t_appear={cl['t_appear']:.2f}–{cl['t_last']:.2f}s | "
            f"dip_peak={cl.get('dip_peak_sec')}s | ofD={cl.get('of_delta')} ofMag={cl.get('of_mag')} "
            f"ofCh={cl.get('of_chaos')} grD={cl.get('grad_delta')}"
        )

    hit_pairs = [c for c in candidates if c["preview"] != "-"]
    hit_dip = [cl for cl in stopped_clusters if cl["preview"] != "-"]
    print(f"=> ÖZET ({video_name}): çift_olay={len(hit_pairs)} | dip_çarpışma={len(hit_dip)}")
    for h in hit_pairs:
        print(f"   * {h['preview']:<10} pair={h['pair']} t={h['start_sec']}–{h['end_sec']}s (pk={h['peak_sec']}s)")
    for h in hit_dip:
        print(f"   * {h['preview']:<14} IDs={h['tids']} dip_pk={h.get('dip_peak_sec')}s (durma={h['t_appear']}–{h['t_last']}s)")

    return {"video": video_name, "pair_candidates": len(candidates), "top_pairs": candidates[:top_k], "stopped_clusters": stopped_clusters}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Faz 6 Çift-Bazlı & DIP Röntgen v2 (data/dev)")
    parser.add_argument("--clips", nargs="*", default=None, help="Özel dev klip adları")
    parser.add_argument("--all-dev", action="store_true", help="Tüm 6 data/dev/ klibini tara")
    parser.add_argument("--top-k", type=int, default=8, help="Klip başına gösterilecek çift sayısı")
    parser.add_argument("--no-dip", action="store_true", help="Lokal Farnebäck/Sobel adımını atla")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    args = parser.parse_args(argv)

    clips = tuple(args.clips) if args.clips else (ALL_DEV_CLIPS if args.all_dev else DEFAULT_CLIPS)
    cfg_path = PROJECT_ROOT / args.config
    summary = [analyze_clip(v, cfg_path, run_dip=not args.no_dip, top_k=args.top_k) for v in clips]

    out_json = PROJECT_ROOT / "outputs" / "phase6_diag_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[JSON] Özet kaydedildi: {out_json.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
