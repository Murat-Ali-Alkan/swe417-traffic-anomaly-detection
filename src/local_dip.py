"""Katman 5-DIP — Lokal Farnebäck Optical Flow, Sobel Kenar Enerjisi ve Enkaz Kurtarma (`src/local_dip.py`).

Yalnızca çarpışma şüphesi olan küçük olay bölgelerinde klasik görüntü işleme uygular:
1. Ardışık gri kırpmalarda `cv2.calcOpticalFlowFarneback` ile akış kırılması ve yön kaosu ölçer.
2. `cv2.Sobel` ile çarpışma anındaki kenar/parça enerjisi sıçramasını ölçer.
3. Gece/parlama yüzünden YOLO'nun çarpma anını kaçırdığı durumlarda yol ortasında kalıcı
   duran araç/enkaz kümelerini bulup geriye dönük darbe odağını (hotspot) çıkarır.
"""

from pathlib import Path
import cv2
import numpy as np

from src.preprocess import iter_clean_frames


def expand_roi(box, pad_ratio, frame_w, frame_h, min_pad=16.0):
    """Olay kutusunu `pad_ratio` oranında genişletip görüntü sınırlarına kırpar."""
    bw, bh = max(16.0, box[2] - box[0]), max(16.0, box[3] - box[1])
    px, py = max(min_pad, pad_ratio * bw), max(min_pad, pad_ratio * bh)
    return (
        max(0, int(np.floor(box[0] - px))), max(0, int(np.floor(box[1] - py))),
        min(frame_w, int(np.ceil(box[2] + px))), min(frame_h, int(np.ceil(box[3] + py))),
    )


# [GECE ENKAZ KURTARMA] Aktif yol ortasında aniden belirip kalıcı duran araç kümelerini bulur
def find_stopped_debris_clusters(roi_df, bc_cfg):
    """Aktif yol içinde video ortasında belirip kalıcı duran araç/enkaz kümelerini bulur."""
    if roi_df.empty:
        return []
    t0 = float(roi_df["timestamp_sec"].min())
    stopped = []
    for tid, grp in roi_df.groupby("track_id", sort=True):
        g = grp.sort_values("frame_idx")
        t_first, t_last = float(g["timestamp_sec"].iloc[0]), float(g["timestamp_sec"].iloc[-1])
        if (t_first - t0) < bc_cfg["min_appear_sec"] or (t_last - t_first) < bc_cfg["min_track_dur_sec"]:
            continue
        if float(g["is_border_clipped"].mean()) > 0.30 or float(g["in_roi"].mean()) < bc_cfg["min_in_roi_ratio"]:
            continue

        tail = g.iloc[len(g) // 2 :]
        gx, gy = tail["gx_smooth"].to_numpy(float), tail["gy_smooth"].to_numpy(float)
        med_sc = max(1.0, float(np.median(g["scale_smooth"].to_numpy(float))))
        tail_disp = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0])) / med_sc
        if float(tail["speed_norm"].median()) <= bc_cfg["max_tail_speed"] and tail_disp <= 0.60 and (
            float(g["speed_norm"].median()) <= 0.25 or float(g["speed_norm"].quantile(0.90)) >= 0.50
        ):
            stopped.append({
                "tid": int(tid), "cls": str(g["dominant_class"].iloc[0]),
                "t_first": round(t_first, 2), "t_last": round(t_last, 2),
                "cx": float(np.median(gx)), "cy": float(np.median(gy)), "scale": med_sc,
                "box": [float(g["x1"].median()), float(g["y1"].median()), float(g["x2"].median()), float(g["y2"].median())],
            })

    clusters = []
    for tr in sorted(stopped, key=lambda r: r["t_first"]):
        for cl in clusters:
            dist = float(np.hypot(tr["cx"] - cl["cx"], tr["cy"] - cl["cy"]))
            if dist <= 3.5 * max(20.0, 0.5 * (tr["scale"] + cl["scale"])) and (tr["t_first"] - cl["t_last"]) <= 4.0:
                cl["tids"].append(tr["tid"]); cl["classes"].append(tr["cls"])
                cl["t_last"] = max(cl["t_last"], tr["t_last"])
                cl["box"] = [min(cl["box"][0], tr["box"][0]), min(cl["box"][1], tr["box"][1]), max(cl["box"][2], tr["box"][2]), max(cl["box"][3], tr["box"][3])]
                break
        else:
            clusters.append({"tids": [tr["tid"]], "classes": [tr["cls"]], "t_appear": tr["t_first"], "t_last": tr["t_last"], "cx": tr["cx"], "cy": tr["cy"], "scale": tr["scale"], "box": list(tr["box"])})
    return clusters


def run_local_dip_checks(video_path, candidates, debris_clusters, frame_size, t_video_end, col_cfg, bc_cfg, dip_cfg, prep_cfg, single_candidates=None):
    """Aday çarpışma, tek-araç darbe ve enkaz pencereleri için tek geçişte Farnebäck + Sobel hesaplar."""
    if video_path is None or not Path(video_path).is_file():
        return

    specs = []
    for c in candidates:
        contact = (c["min_d_bl"] <= col_cfg["contact_dist_bl"]) or (c["max_iou"] >= col_cfg["contact_iou"]) or (c["max_iomin"] >= col_cfg["contact_iomin"] and c["max_iou"] >= float(col_cfg.get("contact_iomin_min_iou", 0.12)))
        if not (contact and (c["end_sec"] - c["start_sec"]) >= float(col_cfg.get("min_duration_sec", 0.0)) and c["fast_collapsed"] and max(c["pre_v"]) >= col_cfg["min_pre_speed_fast"]):
            continue
        uboxes = c.get("_seg_uboxes") or [c["peak_ubox"]]
        ub = [min(b[0] for b in uboxes), min(b[1] for b in uboxes), max(b[2] for b in uboxes), max(b[3] for b in uboxes)]
        roi = expand_roi(ub, dip_cfg["union_pad_ratio"], frame_size[0], frame_size[1])
        if roi[2] - roi[0] >= 12 and roi[3] - roi[1] >= 12:
            t_pk = float(c["peak_sec"])
            specs.append({"roi": roi, "t_lo": max(0.0, t_pk - 1.2), "t_hi": t_pk + 0.8, "imp_lo": t_pk - 0.35, "imp_hi": t_pk + 0.60, "crops": [], "target": c})

    # [TEK ARACLI CARPISMA DIP] Tek-araç darbe adaylarını aynı tek-geçişli specs listesine ekle
    for sc in (single_candidates or []):
        roi = expand_roi(sc["bbox"], dip_cfg["union_pad_ratio"], frame_size[0], frame_size[1])
        if roi[2] - roi[0] >= 12 and roi[3] - roi[1] >= 12:
            t_pk = float(sc["peak_sec"])
            specs.append({"roi": roi, "t_lo": max(0.0, t_pk - 1.2), "t_hi": t_pk + 0.8, "imp_lo": t_pk - 0.35, "imp_hi": t_pk + 0.60, "crops": [], "target": sc})

    for cl in debris_clusters:
        dur = float(cl["t_last"] - cl["t_appear"])
        persists = (len(cl["tids"]) >= 2 and dur >= bc_cfg["min_cluster_dur_sec"]) or (dur >= bc_cfg["single_track_dur_sec"] and (t_video_end - float(cl["t_last"])) <= 1.5)
        if not persists:
            continue
        roi = expand_roi(cl["box"], dip_cfg["blind_pad_ratio"], frame_size[0], frame_size[1], min_pad=65.0)
        if roi[2] - roi[0] >= 16 and roi[3] - roi[1] >= 16:
            ta = float(cl["t_appear"])
            specs.append({"roi": roi, "t_lo": max(0.0, ta - 6.0), "t_hi": ta + 0.6, "imp_lo": max(0.0, ta - 3.5), "imp_hi": ta + 0.5, "crops": [], "target": cl})

    if not specs:
        return

    # 1) Videoyu yalnızca en son pencereye kadar tek kez oku ve aday ROI'leri kırp
    max_side, min_base = int(dip_cfg["max_crop_side_px"]), int(dip_cfg["min_baseline_frames"])
    global_t_hi = max(s["t_hi"] for s in specs)
    for _f_idx, ts, _dt, frame in iter_clean_frames(video_path, prep_cfg["duplicate_diff_thresh"], prep_cfg["diff_resize_width"]):
        if ts > global_t_hi + 0.1:
            break
        gray = None
        for s in specs:
            if s["t_lo"] <= ts <= s["t_hi"]:
                if gray is None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rx1, ry1, rx2, ry2 = s["roi"]
                crop = gray[ry1:ry2, rx1:rx2]
                ch, cw = crop.shape[:2]
                if max(ch, cw) > max_side:
                    sc = max_side / float(max(ch, cw))
                    crop = cv2.resize(crop, (max(12, int(cw * sc)), max(12, int(ch * sc))), interpolation=cv2.INTER_AREA)
                s["crops"].append((ts, crop))

    # 2) Her aday kırpma dizisinde Farnebäck Optical Flow + Sobel kenar enerjisi hesapla
    for s in specs:
        crops, target = s["crops"], s["target"]
        if len(crops) < 4:
            continue
        prev_flow = prev_grad = None
        base_of, imp_of, imp_t, imp_maps = [], [], [], []
        base_gd, imp_gd, base_mag, imp_mag, imp_chaos = [], [], [], [], []

        for k in range(1, len(crops)):
            t_cur, g_cur = crops[k]
            # [OPTICAL FLOW & SOBEL] Lokal Farnebäck piksel akışı + Sobel kenar enerjisi
            flow = cv2.calcOpticalFlowFarneback(crops[k - 1][1], g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            grad = cv2.magnitude(cv2.Sobel(g_cur, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g_cur, cv2.CV_32F, 0, 1, ksize=3))
            if prev_flow is not None:
                fd_map = np.hypot(flow[..., 0] - prev_flow[..., 0], flow[..., 1] - prev_flow[..., 1])
                fd, gd, m90 = float(fd_map.mean()), float(np.abs(grad - prev_grad).mean()), float(np.percentile(mag, 90))
                if s["imp_lo"] <= t_cur <= s["imp_hi"]:
                    imp_of.append(fd); imp_gd.append(gd); imp_mag.append(m90); imp_t.append(t_cur); imp_maps.append(fd_map)
                    act = mag >= max(0.5, float(np.percentile(mag, 75)))
                    if int(act.sum()) >= 10:
                        r_flow = float(np.hypot(flow[..., 0][act].sum(), flow[..., 1][act].sum()) / max(1e-6, float(mag[act].sum())))
                        imp_chaos.append(1.0 - r_flow)
                elif s["t_lo"] <= t_cur < s["imp_lo"]:
                    base_of.append(fd); base_gd.append(gd); base_mag.append(m90)
            prev_flow, prev_grad = flow, grad

        if imp_of and len(base_of) >= min_base:
            pk = int(np.argmax(imp_of))
            target["of_delta"] = round(imp_of[pk] / max(0.15, float(np.median(base_of))), 2)
            target["of_mag"] = round(max(imp_mag) / max(0.20, float(np.median(base_mag))), 2)
            target["of_chaos"] = round(max(imp_chaos), 3) if imp_chaos else 0.0
            target["grad_delta"] = round(max(imp_gd) / max(1.0, float(np.median(base_gd))), 2)
            target["dip_peak_sec"] = round(float(imp_t[pk]), 2)

            ys, xs = np.where(imp_maps[pk] >= max(0.5, float(np.percentile(imp_maps[pk], 92))))
            if len(xs) >= 8:
                rx1, ry1, rx2, ry2 = s["roi"]
                ch, cw = imp_maps[pk].shape[:2]
                sx_r, sy_r = (rx2 - rx1) / float(cw), (ry2 - ry1) / float(ch)
                target["dip_hotspot_bbox"] = [
                    round(rx1 + float(np.percentile(xs, 5)) * sx_r, 1), round(ry1 + float(np.percentile(ys, 5)) * sy_r, 1),
                    round(rx1 + float(np.percentile(xs, 95)) * sx_r, 1), round(ry1 + float(np.percentile(ys, 95)) * sy_r, 1),
                ]
