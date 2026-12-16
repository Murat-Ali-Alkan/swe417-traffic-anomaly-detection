"""Katman 5 — Birleşik 4-Sınıf Anomali Motoru (`src/anomalies.py`).

1. `wrong_way`    — LOTO akış yönüne uzun süre ters giden araçlar
2. `sudden_decel` — Yüksek negatif ivme + bağıl hız düşüşü (bileşik sert fren)
3. `near_miss`    — Dar TTC/CPA ile yaklaşan ve kaçınma freni/savrulması yapan araç çiftleri
4. `collision`    — Temas + hız çöküşü + `src/local_dip.py` (Farnebäck/Sobel) veya OSD kanıtı
"""

import json
import numpy as np
import pandas as pd

from src.local_dip import find_stopped_debris_clusters, run_local_dip_checks
from src.preprocess import load_config


# =============================================================================
# 0. ORTAK YARDIMCILAR
# =============================================================================

def _group_intervals(timestamps, max_gap):
    if len(timestamps) == 0:
        return []
    spans, start = [], 0
    for i in range(1, len(timestamps)):
        if float(timestamps[i] - timestamps[i - 1]) > max_gap:
            spans.append((start, i - 1)); start = i
    spans.append((start, len(timestamps) - 1))
    return spans


def _bbox_overlap(a, b):
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    aa, ab = max(1.0, (a[2] - a[0]) * (a[3] - a[1])), max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, aa + ab - inter), inter / min(aa, ab)


def _max_turn_deg(angles):
    valid = angles[np.isfinite(angles)]
    if len(valid) < 2:
        return 0.0
    return float(np.degrees(np.max(np.abs(np.arctan2(np.sin(valid - valid[0]), np.cos(valid - valid[0]))))))


def _make_event(vid, etype, s, pk, e, tids, clss, bbox, score, details):
    return {
        "video_id": vid, "event_type": etype,
        "start_sec": round(float(s), 2), "peak_sec": round(float(pk), 2), "end_sec": round(float(e), 2),
        "track_ids": list(tids), "dominant_classes": list(clss),
        "bbox": [round(float(v), 1) for v in bbox], "score": round(float(score), 4), "details": dict(details),
    }


# =============================================================================
# 1. TERS YÖN (wrong_way) & ANİ YAVAŞLAMA (sudden_decel)
# =============================================================================

# [TERS YON KURALI] Akış kosinüsü <= -0.50 (~120°+) ve süreklilik / yer değiştirme kontrolü
def detect_wrong_way_events(roi_df, video_id, cfg):
    """LOTO akış yönüne uzun süre ters giden araçları yakalar ve parçalı ID'leri birleştirir."""
    if roi_df.empty or "flow_cos_sim" not in roi_df.columns:
        return []
    raw = []
    for tid, grp in roi_df.groupby("track_id", sort=True):
        if bool(grp["is_parked"].iloc[0]) or bool(grp["is_short_track"].iloc[0]):
            continue
        trk = grp.sort_values("frame_idx").reset_index(drop=True)
        vf = trk[(~trk["is_border_clipped"]) & trk["flow_cos_sim"].notna()]
        if vf.empty:
            continue
        ww = vf[vf["in_roi"] & (vf["flow_cos_sim"] <= cfg["cos_thresh"])].reset_index(drop=True)
        ratio = len(ww) / len(vf)
        if ww.empty or ratio < cfg["min_majority_ratio"] or float(vf["flow_cos_sim"].median()) > cfg["cos_thresh"]:
            continue

        for lo, hi in _group_intervals(ww["timestamp_sec"].to_numpy(float), cfg["max_gap_sec"]):
            seg = ww.iloc[lo : hi + 1]
            dur = float(seg["timestamp_sec"].iloc[-1] - seg["timestamp_sec"].iloc[0])
            gx, gy = seg["gx_smooth"].to_numpy(float), seg["gy_smooth"].to_numpy(float)
            med_sc = max(1.0, float(np.median(seg["scale_smooth"].to_numpy(float))))
            disp_bl = float(np.hypot(gx[-1] - gx[0], gy[-1] - gy[0]) / med_sc)
            if dur < cfg["min_duration_sec"] or disp_bl < cfg["min_disp_scale"]:
                continue

            pk_r = seg.iloc[int(np.argmax((-seg["flow_cos_sim"].to_numpy(float)) * seg["flow_confidence"].to_numpy(float)))]
            med_cos, med_r = float(seg["flow_cos_sim"].median()), float(seg["flow_confidence"].median())
            score = float(np.clip((-med_cos) * med_r * (0.6 + 0.4 * min(1.0, dur / 2.0)), 0.0, 1.0))
            ev = _make_event(
                video_id, "wrong_way", seg["timestamp_sec"].iloc[0], pk_r["timestamp_sec"], seg["timestamp_sec"].iloc[-1],
                [int(tid)], [str(seg["dominant_class"].iloc[0])], [pk_r["x1"], pk_r["y1"], pk_r["x2"], pk_r["y2"]], score,
                {"frames": len(seg), "med_cos": round(med_cos, 3), "ww_ratio": round(ratio, 3), "disp_bl": round(disp_bl, 2)},
            )
            ev["_pts"] = ((gx[0], gy[0]), (gx[-1], gy[-1]), med_sc)
            raw.append(ev)

    if len(raw) > 1:
        ordered = sorted(raw, key=lambda e: (e["start_sec"], e["end_sec"]))
        merged = [ordered[0]]
        for ev in ordered[1:]:
            prev = merged[-1]
            dist = float(np.hypot(ev["_pts"][0][0] - prev["_pts"][1][0], ev["_pts"][0][1] - prev["_pts"][1][1]))
            if (ev["start_sec"] - prev["end_sec"]) <= cfg["merge_gap_sec"] and dist <= cfg["merge_dist_scale"] * max(10.0, 0.5 * (prev["_pts"][2] + ev["_pts"][2])):
                prev["end_sec"] = round(max(prev["end_sec"], ev["end_sec"]), 2)
                for t, cn in zip(ev["track_ids"], ev["dominant_classes"]):
                    if t not in prev["track_ids"]:
                        prev["track_ids"].append(t); prev["dominant_classes"].append(cn)
                if ev["score"] > prev["score"]:
                    prev["peak_sec"], prev["bbox"], prev["score"] = ev["peak_sec"], ev["bbox"], ev["score"]
                prev["_pts"] = (prev["_pts"][0], ev["_pts"][1], prev["_pts"][2])
            else:
                merged.append(ev)
        raw = merged
    for ev in raw:
        ev.pop("_pts", None)
    return raw


# [ANI YAVASLAMA & KIRMIZI ISIK FILTRESI] Bileşik sert fren + in_roi + toplu kuyruk yavaşlama elemesi
def detect_sudden_decel_events(df, video_id, cfg):
    """Bileşik sert fren kuralı: yüksek negatif ivme + bağıl hız düşüşü + kırmızı ışık/kuyruk filtresi."""
    if df.empty:
        return []
    req_roi = bool(cfg.get("require_in_roi", True)) and ("in_roi" in df.columns)
    grp_min = int(cfg.get("group_decel_min_count", 0))
    grp_win = float(cfg.get("group_decel_window_sec", 1.0))
    grp_acc = float(cfg.get("group_decel_accel_thresh", -0.60))
    grp_cos = float(cfg.get("group_decel_cos_thresh", 0.30))

    # Kırmızı ışık / trafik kuyruğu kontrolü için eşzamanlı yavaşlayan diğer araç havuzu
    pool_mask = (~df["is_parked"].astype(bool)) & (~df["is_short_track"].astype(bool)) & df["accel_valid"].astype(bool) & (df["accel_long_norm"] <= grp_acc)
    if req_roi:
        pool_mask = pool_mask & df["in_roi"].astype(bool)
    decel_pool = df[pool_mask][["track_id", "timestamp_sec", "heading_rad"]] if grp_min > 0 else None

    events = []
    for tid, grp in df.groupby("track_id", sort=True):
        if bool(grp["is_parked"].iloc[0]) or bool(grp["is_short_track"].iloc[0]):
            continue
        trk = grp.sort_values("frame_idx").reset_index(drop=True)
        mask = trk["accel_valid"].astype(bool) & (trk["accel_long_norm"] <= cfg["accel_thresh"]) & (trk["rel_speed_drop"] >= cfg["min_rel_speed_drop"]) & (trk["speed_prev_norm"] >= cfg["min_speed_prev"])
        if req_roi:
            mask = mask & trk["in_roi"].astype(bool)
        hard = trk[mask].reset_index(drop=True)
        for lo, hi in _group_intervals(hard["timestamp_sec"].to_numpy(float), cfg["max_gap_sec"]):
            seg = hard.iloc[lo : hi + 1]
            if float(seg["timestamp_sec"].iloc[-1] - seg["timestamp_sec"].iloc[0]) < cfg["min_duration_sec"]:
                continue
            pk_r = seg.iloc[int(np.argmin(seg["accel_long_norm"].to_numpy(float)))]
            if decel_pool is not None and not decel_pool.empty:
                pk_t, pk_h = float(pk_r["timestamp_sec"]), float(pk_r["heading_rad"])
                others = decel_pool[(decel_pool["track_id"] != tid) & (np.abs(decel_pool["timestamp_sec"] - pk_t) <= grp_win)]
                if np.isfinite(pk_h) and not others.empty:
                    oh = others["heading_rad"].to_numpy(float)
                    others = others[(~np.isfinite(oh)) | (np.cos(oh - pk_h) >= grp_cos)]
                if int(others["track_id"].nunique()) >= grp_min:
                    continue
            min_a, max_d = float(seg["accel_long_norm"].min()), float(seg["rel_speed_drop"].max())
            score = float(np.clip(0.55 * min(1.0, abs(min_a) / 3.5) + 0.45 * min(1.0, max_d / 0.85), 0.0, 1.0))
            events.append(_make_event(
                video_id, "sudden_decel", seg["timestamp_sec"].iloc[0], pk_r["timestamp_sec"], seg["timestamp_sec"].iloc[-1],
                [int(tid)], [str(seg["dominant_class"].iloc[0])], [pk_r["x1"], pk_r["y1"], pk_r["x2"], pk_r["y2"]], score,
                {"frames": len(seg), "min_accel": round(min_a, 3), "max_rel_drop": round(max_d, 3)},
            ))
    return events


# =============================================================================
# 2. ÇİFT ETKİLEŞİMİ (near_miss & collision)
# =============================================================================

def _find_approaching_pairs(roi_df, nm_cfg):
    """TTC/CPA ile tehlikeli biçimde yaklaşan veya temas eden araç çiftlerini gruplar."""
    valid = roi_df[~roi_df["is_short_track"].astype(bool)]
    pair_recs = {}
    for _f, grp in valid.groupby("frame_idx", sort=True):
        if len(grp) < 2:
            continue
        tids, ts = grp["track_id"].to_numpy(int), float(grp["timestamp_sec"].iloc[0])
        gx, gy = grp["gx_smooth"].to_numpy(float), grp["gy_smooth"].to_numpy(float)
        vx, vy = grp["vx_px"].to_numpy(float), grp["vy_px"].to_numpy(float)
        sc, spd = np.maximum(1.0, grp["scale_smooth"].to_numpy(float)), grp["speed_norm"].to_numpy(float)
        parked, border, in_roi = grp["is_parked"].to_numpy(bool), grp["is_border_clipped"].to_numpy(bool), grp["in_roi"].to_numpy(bool)
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(float)

        for i in range(len(grp)):
            if border[i] or sc[i] < nm_cfg["min_scale_px"]:
                continue
            for j in range(i + 1, len(grp)):
                if border[j] or sc[j] < nm_cfg["min_scale_px"] or (parked[i] and parked[j]) or not (in_roi[i] or in_roi[j]):
                    continue
                s_ij = 0.5 * (sc[i] + sc[j])
                dx, dy = gx[j] - gx[i], gy[j] - gy[i]
                dist_px = float(np.hypot(dx, dy))
                d_bl = dist_px / s_ij
                if d_bl > nm_cfg["max_pair_dist_bl"]:
                    continue

                dvx, dvy = vx[j] - vx[i], vy[j] - vy[i]
                rel_v = float(np.hypot(dvx, dvy)) / s_ij
                dot_pv, dv2 = dx * dvx + dy * dvy, dvx * dvx + dvy * dvy
                v_close = (-dot_pv / max(dist_px, 1e-6)) / s_ij
                # [TTC & CPA HESABI] Çarpışmaya kalan tahmini süre (t_cpa) ve en yakın geçiş mesafesi (d_cpa)
                t_cpa, d_cpa = (-dot_pv / dv2, float(np.hypot(dx - (dot_pv / dv2) * dvx, dy - (dot_pv / dv2) * dvy)) / s_ij) if (dot_pv < 0 and dv2 > 1e-6) else (99.0, d_bl)

                iou, iomin = _bbox_overlap(boxes[i], boxes[j])
                converging = (0.0 < t_cpa <= 1.8) and (d_cpa <= 0.85) and (v_close >= 0.65)
                contact = ((d_bl <= 1.0) or (iou >= 0.12) or (iomin >= 0.30)) and (v_close >= 0.35) and (rel_v >= 0.65) and (max(spd[i], spd[j]) >= 0.50)
                if not (converging or contact):
                    continue

                key = (min(int(tids[i]), int(tids[j])), max(int(tids[i]), int(tids[j])))
                ubox = [min(boxes[i][0], boxes[j][0]), min(boxes[i][1], boxes[j][1]), max(boxes[i][2], boxes[j][2]), max(boxes[i][3], boxes[j][3])]
                pair_recs.setdefault(key, []).append({"t": ts, "d_bl": d_bl, "v_close": v_close, "rel_v": rel_v, "t_cpa": t_cpa, "d_cpa": d_cpa, "iou": iou, "iomin": iomin, "ubox": ubox})

    cands = []
    for (ta, tb), recs in pair_recs.items():
        for lo, hi in _group_intervals(np.array([r["t"] for r in recs], float), nm_cfg["max_gap_sec"]):
            seg = recs[lo : hi + 1]
            if len(seg) < 2:
                continue
            pk = min(seg, key=lambda r: (r["d_bl"], -r["iou"]))
            cands.append({
                "pair": [ta, tb], "start_sec": round(seg[0]["t"], 2), "peak_sec": round(pk["t"], 2), "end_sec": round(seg[-1]["t"], 2),
                "min_d_bl": round(min(r["d_bl"] for r in seg), 3), "min_ttc": round(min(r["t_cpa"] for r in seg), 2),
                "min_cpa_bl": round(min(r["d_cpa"] for r in seg), 3), "max_v_close": round(max(r["v_close"] for r in seg), 2),
                "max_rel_v": round(max(r["rel_v"] for r in seg), 2), "max_iou": round(max(r["iou"] for r in seg), 3),
                "max_iomin": round(max(r["iomin"] for r in seg), 3), "peak_ubox": [round(float(v), 1) for v in pk["ubox"]],
                "_seg_uboxes": [r["ubox"] for r in seg if abs(r["t"] - pk["t"]) <= 0.45],
            })
    return cands


def _measure_pair_behavior_and_osd(roi_df, candidates, frame_size, nm_cfg, col_cfg):
    """Kaçınma freni/savrulması, olay sonrası hız çöküşü ve trend-artığı OSD ölçer."""
    if not candidates:
        return
    fw, fh, edge_m = float(frame_size[0]), float(frame_size[1]), float(col_cfg["edge_loss_margin_px"])
    t_end = float(roi_df["timestamp_sec"].max())
    by_id = {int(tid): g.sort_values("frame_idx") for tid, g in roi_df.groupby("track_id", sort=False)}

    for c in candidates:
        ga, gb = by_id.get(c["pair"][0]), by_id.get(c["pair"][1])
        if ga is None or gb is None:
            continue
        t_pk = float(c["peak_sec"])
        c["classes"] = [str(ga["dominant_class"].iloc[0]), str(gb["dominant_class"].iloc[0])]
        c["any_parked"] = bool(ga["is_parked"].iloc[0]) or bool(gb["is_parked"].iloc[0])

        pre_vs, post_vs, lost_f, evasive_f = [], [], [], []
        min_acc = max_drop = max_turn = osd_sc = osd_asp = 0.0
        for g in (ga, gb):
            tc = g["timestamp_sec"].to_numpy(float)
            pre, post = g[(tc >= t_pk - 1.5) & (tc <= t_pk - 0.3)], g[(tc >= t_pk + 0.3) & (tc <= t_pk + 2.0)]
            pre_v = float(pre["speed_norm"].quantile(0.75)) if not pre.empty else float(g["speed_norm"].max())
            pre_vs.append(round(pre_v, 2))

            lost = False
            if not post.empty:
                post_vs.append(round(float(post["speed_norm"].median()), 2))
            else:
                post_vs.append(-1.0)
                lr = g.iloc[-1]
                near_edge = (lr["x1"] <= edge_m) or (lr["y1"] <= edge_m) or ((fw - lr["x2"]) <= edge_m) or ((fh - lr["y2"]) <= edge_m)
                lost = (float(tc[-1]) <= t_pk + 0.5) and (not near_edge) and (t_end - float(tc[-1]) > 1.0)
            lost_f.append(lost)

            shock = g[(tc >= t_pk - 0.8) & (tc <= t_pk + 0.6)]
            av = shock[shock["accel_valid"].astype(bool)]
            brake_ok = lat_ok = False
            if not av.empty:
                min_acc = min(min_acc, float(av["accel_long_norm"].min()))
                max_drop = max(max_drop, float(av["rel_speed_drop"].max()))
                brake_ok = bool(((av["accel_long_norm"] <= nm_cfg["evasive_accel_thresh"]) & (av["rel_speed_drop"] >= nm_cfg["evasive_rel_drop"]) & (av["speed_prev_norm"] >= nm_cfg["evasive_min_speed_prev"])).any())
                lat_ok = float(np.abs(av["accel_lat_norm"]).max()) >= nm_cfg["evasive_lat_thresh"]
            mv = shock[shock["speed_norm"] >= 0.30]
            trn = _max_turn_deg(mv["heading_rad"].to_numpy(float)) if len(mv) >= 3 else 0.0
            max_turn = max(max_turn, trn)
            evasive_f.append(bool(brake_ok or (pre_v >= nm_cfg["evasive_min_speed_prev"] and lat_ok and trn >= nm_cfg["evasive_turn_deg"])))

            # [LOKAL OSD] Kutu ölçeği ve en-boy oranında trendden ani sapma (darbe şekil bozulması)
            nb = g[~g["is_border_clipped"].astype(bool)]
            if len(nb) >= 5:
                sc_raw, sc_sm = nb["scale_px"].to_numpy(float), np.maximum(1.0, nb["scale_smooth"].to_numpy(float))
                asp = np.maximum(1.0, (nb["x2"] - nb["x1"]).to_numpy(float)) / np.maximum(1.0, (nb["y2"] - nb["y1"]).to_numpy(float))
                asp_sm = pd.Series(asp).rolling(9, center=True, min_periods=3).median().to_numpy(float)
                win = (nb["timestamp_sec"].to_numpy(float) >= t_pk - 0.45) & (nb["timestamp_sec"].to_numpy(float) <= t_pk + 0.60)
                if np.any(win):
                    osd_sc = max(osd_sc, float(np.max(np.abs(sc_raw[win] - sc_sm[win]) / sc_sm[win])))
                    osd_asp = max(osd_asp, float(np.max(np.abs(np.log(np.maximum(1e-3, asp[win] / np.maximum(1e-3, asp_sm[win])))))))

        fi = 0 if pre_vs[0] >= pre_vs[1] else 1
        stop_ok = post_vs[fi] <= col_cfg["post_stop_speed"]
        ratio_ok = pre_vs[fi] >= col_cfg["min_pre_speed_fast"] and (post_vs[fi] / pre_vs[fi]) <= col_cfg["post_collapse_ratio"]
        fast_collapsed = lost_f[fi] or (post_vs[fi] >= 0.0 and ((stop_ok and ratio_ok) if col_cfg.get("post_collapse_require_both", True) else (stop_ok or ratio_ok)))
        c.update({"pre_v": pre_vs, "fast_collapsed": fast_collapsed, "any_evasive": any(evasive_f), "fast_evasive": evasive_f[fi], "min_accel": round(min_acc, 2), "max_drop": round(max_drop, 2), "max_turn_deg": round(max_turn, 1), "osd_sc": round(osd_sc, 3), "osd_asp": round(osd_asp, 3)})


# [OLAY BIRLESTIRME NMS] Zaman-konum/ortak ID ile çakışan olayları birleştirir
def _merge_pairwise_events(events, gap_map):
    """Zaman-konum/ortak ID ile çakışan olayları NMS ile birleştirir (`collision`, `near_miss`'i bastırır)."""
    ordered = sorted(events, key=lambda e: (e["event_type"] != "collision", e["start_sec"], -e["score"]))
    kept = []
    for ev in ordered:
        ev_ids = set(ev["track_ids"])
        if ev["event_type"] == "near_miss" and any(
            k["event_type"] == "collision" and ev["start_sec"] <= k["end_sec"] + 1.5 and ev["end_sec"] >= k["start_sec"] - 1.5
            and (bool(ev_ids & set(k["track_ids"])) or _bbox_overlap(ev["bbox"], k["bbox"])[0] >= 0.15) for k in kept
        ):
            continue
        gap = float(gap_map.get(ev["event_type"], 2.0))
        for prev in kept:
            if prev["event_type"] == ev["event_type"] and ev["start_sec"] <= prev["end_sec"] + gap and ev["end_sec"] >= prev["start_sec"] - gap and (bool(ev_ids & set(prev["track_ids"])) or _bbox_overlap(ev["bbox"], prev["bbox"])[0] >= 0.15):
                prev["start_sec"], prev["end_sec"] = round(min(prev["start_sec"], ev["start_sec"]), 2), round(max(prev["end_sec"], ev["end_sec"]), 2)
                for t, cn in zip(ev["track_ids"], ev["dominant_classes"]):
                    if t not in prev["track_ids"]:
                        prev["track_ids"].append(t); prev["dominant_classes"].append(cn)
                if ev["score"] > prev["score"]:
                    prev["peak_sec"], prev["bbox"], prev["score"], prev["details"] = ev["peak_sec"], ev["bbox"], ev["score"], ev["details"]
                break
        else:
            kept.append(ev)
    kept.sort(key=lambda e: (e["start_sec"], e["event_type"], -e["score"]))
    return kept


# [TEK ARACLI CARPISMA ADAYLARI] Direk/bariyer/kaldırım çarpmasında yüksek ön hız -> ani duruş + OSD
def _find_single_vehicle_candidates(roi_df, frame_size, sv_cfg, col_cfg):
    """Başka araç olmadan in_roi içinde aniden duran tek araçlı çarpışma adaylarını bulur."""
    if not sv_cfg or not sv_cfg.get("enabled", True) or roi_df.empty:
        return []
    fw, fh, edge_m = float(frame_size[0]), float(frame_size[1]), float(col_cfg["edge_loss_margin_px"])
    t_end = float(roi_df["timestamp_sec"].max())
    cands = []
    for tid, grp in roi_df.groupby("track_id", sort=True):
        if bool(grp["is_parked"].iloc[0]) or bool(grp["is_short_track"].iloc[0]):
            continue
        g = grp.sort_values("frame_idx").reset_index(drop=True)
        if float(g["scale_smooth"].median()) < sv_cfg["min_scale_px"]:
            continue
        hits = g[g["in_roi"].astype(bool) & (~g["is_border_clipped"].astype(bool)) & g["accel_valid"].astype(bool) & (g["accel_long_norm"] <= sv_cfg["min_accel_thresh"]) & (g["speed_prev_norm"] >= sv_cfg["min_pre_speed"])]
        if hits.empty:
            continue
        tc = g["timestamp_sec"].to_numpy(float)
        for lo, hi in _group_intervals(hits["timestamp_sec"].to_numpy(float), 2.0):
            seg = hits.iloc[lo : hi + 1]
            if float(seg["timestamp_sec"].iloc[-1] - seg["timestamp_sec"].iloc[0]) < float(sv_cfg.get("min_duration_sec", 0.35)):
                continue
            pk_r = seg.iloc[int(np.argmin(seg["accel_long_norm"].to_numpy(float)))]
            t_pk = float(pk_r["timestamp_sec"])
            pre, post = g[(tc >= t_pk - 1.5) & (tc <= t_pk - 0.3)], g[(tc >= t_pk + 0.3) & (tc <= t_pk + 2.0)]
            pre_v = float(pre["speed_norm"].quantile(0.75)) if not pre.empty else float(pk_r["speed_prev_norm"])
            if pre_v < sv_cfg["min_pre_speed"]:
                continue
            if not post.empty:
                post_v = float(post["speed_norm"].median())
                collapsed = (post_v <= sv_cfg["post_stop_speed"]) and ((post_v / max(1e-6, pre_v)) <= sv_cfg["post_collapse_ratio"])
            else:
                lr = g.iloc[-1]
                near_edge = (lr["x1"] <= edge_m) or (lr["y1"] <= edge_m) or ((fw - lr["x2"]) <= edge_m) or ((fh - lr["y2"]) <= edge_m)
                post_v, collapsed = -1.0, (float(tc[-1]) <= t_pk + 0.5) and (not near_edge) and (t_end - float(tc[-1]) > 1.0)
            if not collapsed:
                continue
            shock = g[(tc >= t_pk - 0.8) & (tc <= t_pk + 0.6)]
            mv = shock[shock["speed_norm"] >= 0.30]
            max_turn = _max_turn_deg(mv["heading_rad"].to_numpy(float)) if len(mv) >= 3 else 0.0
            osd_sc = osd_asp = 0.0
            nb = g[~g["is_border_clipped"].astype(bool)]
            if len(nb) >= 5:
                sc_raw, sc_sm = nb["scale_px"].to_numpy(float), np.maximum(1.0, nb["scale_smooth"].to_numpy(float))
                asp = np.maximum(1.0, (nb["x2"] - nb["x1"]).to_numpy(float)) / np.maximum(1.0, (nb["y2"] - nb["y1"]).to_numpy(float))
                asp_sm = pd.Series(asp).rolling(9, center=True, min_periods=3).median().to_numpy(float)
                win = (nb["timestamp_sec"].to_numpy(float) >= t_pk - 0.45) & (nb["timestamp_sec"].to_numpy(float) <= t_pk + 0.60)
                if np.any(win):
                    osd_sc = float(np.max(np.abs(sc_raw[win] - sc_sm[win]) / sc_sm[win]))
                    osd_asp = float(np.max(np.abs(np.log(np.maximum(1e-3, asp[win] / np.maximum(1e-3, asp_sm[win]))))))
            cands.append({
                "tid": int(tid), "cls": str(g["dominant_class"].iloc[0]),
                "start_sec": round(float(seg["timestamp_sec"].iloc[0]), 2), "peak_sec": round(t_pk, 2), "end_sec": round(float(seg["timestamp_sec"].iloc[-1]), 2),
                "bbox": [round(float(pk_r[k]), 1) for k in ("x1", "y1", "x2", "y2")],
                "pre_v": round(pre_v, 2), "post_v": round(post_v, 2), "min_accel": round(float(seg["accel_long_norm"].min()), 2),
                "max_turn_deg": round(max_turn, 1), "osd_sc": round(osd_sc, 3), "osd_asp": round(osd_asp, 3),
            })
    return cands


# [CARPISMA & KIL PAYI KARAR MOTORU] Çift-bazlı collision, near_miss, tek-araç ve blind_dip kuralları
def detect_pairwise_anomalies(roi_df, video_id, cfg, video_path=None, frame_size=None, config_path=None):
    """`near_miss` ve `collision` (çiftli, tek-araç ve gece enkaz kurtarma dahil) olaylarını üretir."""
    if roi_df.empty:
        return []
    if frame_size is None:
        frame_size = (max(64, int(np.ceil(roi_df["x2"].max())) + 1), max(64, int(np.ceil(roi_df["y2"].max())) + 1))

    nm_cfg, col_cfg, bc_cfg, dip_cfg = cfg["near_miss"], cfg["collision"], cfg["blind_collision"], cfg["local_dip"]
    sv_cfg = cfg.get("single_vehicle_collision", {})
    candidates = _find_approaching_pairs(roi_df, nm_cfg)
    _measure_pair_behavior_and_osd(roi_df, candidates, frame_size, nm_cfg, col_cfg)
    single_cands = _find_single_vehicle_candidates(roi_df, frame_size, sv_cfg, col_cfg)
    debris = find_stopped_debris_clusters(roi_df, bc_cfg)
    run_local_dip_checks(video_path, candidates, debris, frame_size, float(roi_df["timestamp_sec"].max()), col_cfg, bc_cfg, dip_cfg, load_config("preprocess", config_path), single_candidates=single_cands)

    raw = []
    for c in candidates:
        min_pre, max_pre = min(c["pre_v"]), max(c["pre_v"])
        contact = (c["min_d_bl"] <= col_cfg["contact_dist_bl"]) or (c["max_iou"] >= col_cfg["contact_iou"]) or (c["max_iomin"] >= col_cfg["contact_iomin"] and c["max_iou"] >= float(col_cfg.get("contact_iomin_min_iou", 0.12)))
        of_d, of_c, gr_d = float(c.get("of_delta") or 0.0), float(c.get("of_chaos") or 0.0), float(c.get("grad_delta") or 0.0)
        dip_hit = (of_d >= col_cfg["dip_of_delta_thresh"] and gr_d >= col_cfg["dip_grad_delta_thresh"]) or (of_d >= col_cfg["dip_of_delta_thresh"] + 1.0 and of_c >= col_cfg["dip_chaos_thresh"])
        osd_hit = (c["osd_sc"] >= col_cfg["osd_scale_thresh"] or c["osd_asp"] >= col_cfg["osd_aspect_thresh"]) and (c["max_turn_deg"] >= 25.0 or c["min_accel"] <= -2.0)

        if contact and (c["end_sec"] - c["start_sec"]) >= float(col_cfg.get("min_duration_sec", 0.0)) and c["max_v_close"] >= col_cfg["min_closing_speed"] and c["max_rel_v"] >= col_cfg["min_rel_speed"] and max_pre >= col_cfg["min_pre_speed_fast"] and c["fast_collapsed"] and (dip_hit or osd_hit):
            score = float(np.clip(0.45 + 0.35 * max(min(1.0, max(of_d / 6.0, gr_d / 5.0)), min(1.0, max(c["osd_sc"] / 0.30, c["osd_asp"] / 0.40))) + 0.20 * min(1.0, c["max_iou"] / 0.30), 0.0, 1.0))
            raw.append(_make_event(video_id, "collision", c["start_sec"], c["peak_sec"], c["end_sec"], c["pair"], c["classes"], c["peak_ubox"], score, {"source": "pairwise", "min_d_bl": c["min_d_bl"], "max_iou": c["max_iou"], "of_delta": c.get("of_delta"), "grad_delta": c.get("grad_delta")}))
            continue

        evasive_ok = c["fast_evasive"] if c["max_iou"] >= 0.15 else c["any_evasive"]
        if (not c["any_parked"]) and (c["end_sec"] - c["start_sec"]) >= float(nm_cfg.get("min_duration_sec", 0.0)) and min_pre >= nm_cfg["min_pre_speed_both"] and max_pre >= nm_cfg["min_pre_speed_fast"] and c["min_d_bl"] <= nm_cfg["max_min_dist_bl"] and c["max_v_close"] >= nm_cfg["min_closing_speed"] and c["min_ttc"] <= nm_cfg["ttc_thresh"] and c["min_cpa_bl"] <= nm_cfg["cpa_dist_bl"] and c["max_iou"] <= nm_cfg["max_iou"] and evasive_ok:
            score = float(np.clip(0.35 * np.clip(1.0 - c["min_ttc"] / max(0.5, nm_cfg["ttc_thresh"]), 0.0, 1.0) + 0.30 * np.clip(1.0 - c["min_cpa_bl"] / max(0.2, nm_cfg["cpa_dist_bl"]), 0.0, 1.0) + 0.35 * min(1.0, max(c["max_drop"] / 0.80, abs(c["min_accel"]) / 3.0)), 0.0, 1.0))
            raw.append(_make_event(video_id, "near_miss", c["start_sec"], c["peak_sec"], c["end_sec"], c["pair"], c["classes"], c["peak_ubox"], score, {"min_ttc": c["min_ttc"], "min_cpa_bl": c["min_cpa_bl"], "min_accel": c["min_accel"], "max_drop": c["max_drop"]}))

    for sc in single_cands:
        of_d, of_c, gr_d = float(sc.get("of_delta") or 0.0), float(sc.get("of_chaos") or 0.0), float(sc.get("grad_delta") or 0.0)
        dip_hit = (of_d >= sv_cfg["dip_of_delta_thresh"] and gr_d >= sv_cfg["dip_grad_delta_thresh"] and of_c >= sv_cfg["dip_chaos_thresh"])
        osd_hit = (sc["osd_sc"] >= sv_cfg["osd_scale_thresh"] or sc["osd_asp"] >= sv_cfg["osd_aspect_thresh"]) and (sc["max_turn_deg"] >= 35.0 and sc["min_accel"] <= -3.0)
        if dip_hit or osd_hit:
            score = float(np.clip(0.50 + 0.50 * max(min(1.0, max(of_d / 7.0, gr_d / 6.0)), min(1.0, max(sc["osd_sc"] / 0.35, sc["osd_asp"] / 0.45))), 0.0, 1.0))
            raw.append(_make_event(video_id, "collision", sc["start_sec"], sc["peak_sec"], sc["end_sec"], [sc["tid"]], [sc["cls"]], sc["bbox"], score, {"source": "single_vehicle", "pre_v": sc["pre_v"], "post_v": sc["post_v"], "of_delta": sc.get("of_delta"), "grad_delta": sc.get("grad_delta"), "osd_sc": sc["osd_sc"]}))

    for cl in debris:
        of_d, of_m, of_c, gr_d = float(cl.get("of_delta") or 0.0), float(cl.get("of_mag") or 0.0), float(cl.get("of_chaos") or 0.0), float(cl.get("grad_delta") or 0.0)
        dip_pk = cl.get("dip_peak_sec")
        if dip_pk is not None and float(dip_pk) >= 1.5 and of_d >= bc_cfg["dip_of_delta_thresh"] and of_m >= bc_cfg["dip_of_mag_thresh"] and gr_d >= bc_cfg["dip_grad_delta_thresh"] and of_c >= bc_cfg["dip_chaos_thresh"]:
            score = float(np.clip(0.50 + 0.25 * min(1.0, of_d / 15.0) + 0.25 * min(1.0, gr_d / 15.0), 0.0, 1.0))
            ev_box = cl.get("dip_hotspot_bbox") or cl["box"]
            raw.append(_make_event(video_id, "collision", min(float(dip_pk), float(cl["t_appear"])), float(dip_pk), min(float(cl["t_last"]), max(float(dip_pk), float(cl["t_appear"])) + 4.0), cl["tids"], cl["classes"], ev_box, score, {"source": "blind_dip", "of_delta": of_d, "of_mag": of_m, "grad_delta": gr_d}))

    return _merge_pairwise_events(raw, {"collision": col_cfg["merge_gap_sec"], "near_miss": nm_cfg["merge_gap_sec"]})


# [CAPRAZ-SINIF BASKILAMA] Çarpışma/ramak kala anındaki aynı aracın ayrı sudden_decel alarmını bastırır
def _suppress_cross_class_decel(events, sup_cfg):
    """Aynı zaman penceresinde collision veya near_miss içinde yer alan aracın sudden_decel alarmını bastırır."""
    if not sup_cfg or not sup_cfg.get("enabled", True):
        return events
    win = float(sup_cfg.get("suppress_window_sec", 1.8))
    iou_th = float(sup_cfg.get("suppress_iou_thresh", 0.15))
    parent_types = set(sup_cfg.get("suppress_by_classes", ["collision", "near_miss"]))
    parents = [e for e in events if e["event_type"] in parent_types]
    if not parents:
        return events
    kept = []
    for ev in events:
        if ev["event_type"] == "sudden_decel":
            ev_ids = set(ev["track_ids"])
            if any(
                ev["start_sec"] <= p["end_sec"] + win and ev["end_sec"] >= p["start_sec"] - win
                and (bool(ev_ids & set(p["track_ids"])) or _bbox_overlap(ev["bbox"], p["bbox"])[0] >= iou_th)
                for p in parents
            ):
                continue
        kept.append(ev)
    return kept


def detect_all_anomalies(roi_df, video_id="", config=None, config_path=None, video_path=None, frame_size=None, mode="all"):
    """Tek bir video için tüm 4 anomali sınıfını ortak olay şemasında döndürür."""
    cfg = config if config is not None else load_config("anomalies", config_path)
    events = []
    if mode in ("all", "single"):
        events.extend(detect_wrong_way_events(roi_df, video_id, cfg["wrong_way"]))
        events.extend(detect_sudden_decel_events(roi_df, video_id, cfg["sudden_decel"]))
    if mode in ("all", "pairwise"):
        events.extend(detect_pairwise_anomalies(roi_df, video_id, cfg, video_path=video_path, frame_size=frame_size, config_path=config_path))
    if mode == "all":
        events = _suppress_cross_class_decel(events, cfg.get("cross_class_suppression"))
    events.sort(key=lambda e: (e["start_sec"], e["event_type"], -e["score"]))
    return events


def events_to_dataframe(events):
    """Olay listesini notebook tablosu için düz DataFrame'e çevirir."""
    cols = ["video_id", "event_type", "start_sec", "peak_sec", "end_sec", "track_ids", "dominant_classes", "bbox", "score", "details"]
    if not events:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([{**ev, "track_ids": json.dumps(ev["track_ids"]), "dominant_classes": json.dumps(ev["dominant_classes"]), "bbox": json.dumps(ev["bbox"]), "details": json.dumps(ev["details"], ensure_ascii=False)} for ev in events], columns=cols)
