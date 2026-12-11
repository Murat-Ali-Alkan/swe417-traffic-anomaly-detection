"""Faz 7 — Ground Truth vs. Sistem Değerlendirme ve Raporlama (`src/eval.py`).

`ground_truth.csv` ile birebir 6 sütunlu `system_truth.csv` üretir; video/olay
Precision-Recall-F1-FAR, sınıf karışıklık matrisi, MAE/FPS ve 2 sunum grafiği çıkarır.
"""

from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualizer import find_project_root, render_annotated_video, run_video_pipeline

ANOMALY_CLASSES = ("collision", "near_miss", "sudden_decel", "wrong_way")
TRUTH_COLUMNS = ["video_name", "video_labels", "event_type", "start_sec", "end_sec", "notes"]


def normalize_label(raw):
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "normal"
    k = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if k in ("", "normal", "none"): return "normal"
    if "collision" in k or "crash" in k or "accident" in k: return "collision"
    if "near_miss" in k or "nearmiss" in k: return "near_miss"
    if "decel" in k or "brak" in k: return "sudden_decel"
    if "wrong_way" in k or "wrongway" in k: return "wrong_way"
    return k


def _to_float(v):
    try:
        x = float(str(v).strip())
        return x if np.isfinite(x) else None
    except ValueError:
        return None


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def load_ground_truth_csv(gt_csv_path):
    """`ground_truth.csv` dosyasını okur ve `video_labels` ayırıcısını tespit eder."""
    df = pd.read_csv(gt_csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    for col in TRUTH_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    sep = next((c for val in df["video_labels"].dropna().astype(str) for c in (";", "|", "+", ",") if c in val), ";")
    out = df[TRUTH_COLUMNS].copy()
    out["video_name"] = out["video_name"].astype(str).str.strip()
    out["event_type"] = out["event_type"].apply(normalize_label)
    out["notes"] = out["notes"].fillna("").astype(str)
    return out, sep


def gt_events_by_video(gt_df):
    grouped = {}
    for r in gt_df.itertuples(index=False):
        v = str(r.video_name).strip()
        grouped.setdefault(v, [])
        et, st, en = normalize_label(r.event_type), _to_float(r.start_sec), _to_float(r.end_sec)
        if et in ANOMALY_CLASSES and (st is not None or en is not None):
            s, e = (st if st is not None else en), (en if en is not None else st)
            grouped[v].append({"event_type": et, "start_sec": round(min(s, e), 2), "end_sec": round(max(s, e), 2)})
    return grouped


def build_system_truth_df(video_names, events_by_video, label_sep=";"):
    """Sistem olaylarını `ground_truth.csv` ile birebir aynı 6 sütunlu tabloya dönüştürür."""
    rows = []
    for vname in video_names:
        evs = sorted(events_by_video.get(vname, []), key=lambda e: (float(e["start_sec"]), e["event_type"]))
        if not evs:
            rows.append({"video_name": vname, "video_labels": "normal", "event_type": "normal", "start_sec": "", "end_sec": "", "notes": "no anomaly detected"})
            continue
        uniq = list(dict.fromkeys(normalize_label(e["event_type"]) for e in evs if normalize_label(e["event_type"]) in ANOMALY_CLASSES))
        v_lbl = label_sep.join(uniq) or "normal"
        for ev in evs:
            src = f" | src={ev['details']['source']}" if ev.get("details", {}).get("source") else ""
            note = f"peak={ev['peak_sec']:.2f}s | score={ev['score']:.2f} | IDs={ev.get('track_ids', [])} {ev.get('dominant_classes', [])}{src}"
            rows.append({"video_name": vname, "video_labels": v_lbl, "event_type": normalize_label(ev["event_type"]), "start_sec": round(float(ev["start_sec"]), 2), "end_sec": round(float(ev["end_sec"]), 2), "notes": note})
    return pd.DataFrame(rows, columns=TRUTH_COLUMNS)


def _extract_maps(df):
    lbls, evs = {}, {}
    for r in df.itertuples(index=False):
        v = str(r.video_name).strip()
        if not v:
            continue
        parsed = {normalize_label(p) for p in re.split(r"[;,|+]+", str(r.video_labels or "")) if p.strip()} & set(ANOMALY_CLASSES)
        lbls.setdefault(v, set()).update(parsed)
        elist = evs.setdefault(v, [])
        et = normalize_label(r.event_type)
        if et in ANOMALY_CLASSES:
            lbls[v].add(et)
            st, en = _to_float(r.start_sec), _to_float(r.end_sec)
            s = 0.0 if (st is None and en is None) else min(st if st is not None else en, en if en is not None else st)
            e = 0.0 if (st is None and en is None) else max(st if st is not None else en, en if en is not None else st)
            m = re.search(r"peak=([0-9]+(?:\.[0-9]+)?)s", str(r.notes or ""))
            elist.append({"event_type": et, "start_sec": s, "end_sec": e, "peak_sec": float(m.group(1)) if m else 0.5 * (s + e)})
    return lbls, evs


def _match_events(gt_l, pr_l, tol_sec, same_class=True):
    cands = []
    for gi, g in enumerate(gt_l):
        for pi, p in enumerate(pr_l):
            if same_class and g["event_type"] != p["event_type"]:
                continue
            gap = max(0.0, max(g["start_sec"], p["start_sec"]) - min(g["end_sec"], p["end_sec"]))
            if gap <= tol_sec:
                cands.append((gap, abs(0.5 * (g["start_sec"] + g["end_sec"]) - 0.5 * (p["start_sec"] + p["end_sec"])), gi, pi))
    ug, up, out = set(), set(), []
    for gap, _md, gi, pi in sorted(cands):
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); out.append((gi, pi, gap))
    return out, ug, up


def _fmt_evs(evs):
    return "normal" if not evs else "; ".join(f"{e['event_type']}({e['start_sec']:.1f}-{e['end_sec']:.1f}s)" for e in evs)


# [GT vs SISTEM DEGERLENDIRME] Video DR/FAR, ±2.0s olay F1, Confusion Matrisi, MAE ve FPS
def evaluate_predictions(gt_df, sys_df, tol_sec=2.0, perf_rows=None):
    """GT ve Sistem CSV'lerini video + olay + zaman sapması (MAE) + FPS katmanlarında değerlendirir."""
    gt_lbls, gt_evs = _extract_maps(gt_df)
    sys_lbls, sys_evs = _extract_maps(sys_df)
    videos = list(dict.fromkeys(gt_df["video_name"].astype(str).str.strip().tolist()))
    perf_map = {str(r["video_name"]): r for r in (perf_rows or [])}

    v_tp = v_fp = v_fn = v_tn = exact_n = 0
    jaccards, onset_errs, int_errs, comp_rows = [], [], [], []
    vl_cnt = {c: [0, 0, 0] for c in ANOMALY_CLASSES}
    ev_cnt = {c: [0, 0, 0] for c in ANOMALY_CLASSES}
    conf_mat = pd.DataFrame(0, index=list(ANOMALY_CLASSES) + ["NO_GT (FP)"], columns=list(ANOMALY_CLASSES) + ["MISSED (FN)"], dtype=int)

    for vname in videos:
        g_set, p_set = gt_lbls.get(vname, set()), sys_lbls.get(vname, set())
        g_pos, p_pos = bool(g_set), bool(p_set)
        v_tp += int(g_pos and p_pos); v_fp += int((not g_pos) and p_pos)
        v_fn += int(g_pos and (not p_pos)); v_tn += int((not g_pos) and (not p_pos))
        exact_n += int(g_set == p_set)
        jaccards.append(1.0 if (not g_set and not p_set) else len(g_set & p_set) / len(g_set | p_set))
        for c in ANOMALY_CLASSES:
            vl_cnt[c][0] += int(c in g_set and c in p_set); vl_cnt[c][1] += int(c not in g_set and c in p_set); vl_cnt[c][2] += int(c in g_set and c not in p_set)

        g_list, p_list = gt_evs.get(vname, []), sys_evs.get(vname, [])
        matches, ug, up = _match_events(g_list, p_list, tol_sec, same_class=True)
        for gi, pi, _gap in matches:
            g, p = g_list[gi], p_list[pi]
            ev_cnt[g["event_type"]][0] += 1; conf_mat.loc[g["event_type"], g["event_type"]] += 1
            onset_errs.append(abs(p["start_sec"] - g["start_sec"]))
            pk = p["peak_sec"]
            int_errs.append(0.0 if g["start_sec"] <= pk <= g["end_sec"] else min(abs(pk - g["start_sec"]), abs(pk - g["end_sec"])))

        rem_g = [g_list[i] for i in range(len(g_list)) if i not in ug]
        rem_p = [p_list[i] for i in range(len(p_list)) if i not in up]
        for g in rem_g: ev_cnt[g["event_type"]][2] += 1
        for p in rem_p: ev_cnt[p["event_type"]][1] += 1

        cm_m, cm_ug, cm_up = _match_events(rem_g, rem_p, tol_sec, same_class=False)
        for gi, pi, _gap in cm_m: conf_mat.loc[rem_g[gi]["event_type"], rem_p[pi]["event_type"]] += 1
        for i, g in enumerate(rem_g):
            if i not in cm_ug: conf_mat.loc[g["event_type"], "MISSED (FN)"] += 1
        for i, p in enumerate(rem_p):
            if i not in cm_up: conf_mat.loc["NO_GT (FP)", p["event_type"]] += 1

        verdict = "TN (NORMAL OK)" if (not g_pos and not p_pos) else "FP_ON_NORMAL" if (not g_pos) else "MISSED" if (not p_pos) else "EXACT" if (not rem_g and not rem_p) else "PARTIAL" if matches else "CLASS_CONFUSED" if cm_m else "MISMATCH"
        pr = perf_map.get(vname, {})
        comp_rows.append({"video_name": vname, "gt_labels": ";".join(sorted(g_set)) or "normal", "sys_labels": ";".join(sorted(p_set)) or "normal", "gt_events": _fmt_evs(g_list), "sys_events": _fmt_evs(p_list), "verdict": verdict, "event_tp": len(matches), "event_fp": len(rem_p), "event_fn": len(rem_g), "fps_proc": pr.get("fps_proc", "")})

    v_prf = _prf(v_tp, v_fp, v_fn)
    ev_per = {c: _prf(*ev_cnt[c]) for c in ANOMALY_CLASSES}
    vl_per = {c: _prf(*vl_cnt[c]) for c in ANOMALY_CLASSES}
    tot_tp, tot_fp, tot_fn = sum(ev_cnt[c][0] for c in ANOMALY_CLASSES), sum(ev_cnt[c][1] for c in ANOMALY_CLASSES), sum(ev_cnt[c][2] for c in ANOMALY_CLASSES)
    ev_micro = _prf(tot_tp, tot_fp, tot_fn)
    act_ev = [c for c in ANOMALY_CLASSES if ev_cnt[c][0] + ev_cnt[c][2] > 0]
    act_vl = [c for c in ANOMALY_CLASSES if vl_cnt[c][0] + vl_cnt[c][2] > 0]

    class_rows = [{"event_type": c, "gt_count": ev_per[c]["tp"] + ev_per[c]["fn"], "pred_count": ev_per[c]["tp"] + ev_per[c]["fp"], **ev_per[c]} for c in ANOMALY_CLASSES]
    class_rows.append({"event_type": "OVERALL (Micro)", "gt_count": tot_tp + tot_fn, "pred_count": tot_tp + tot_fp, **ev_micro})
    class_rows.append({"event_type": "OVERALL (Macro)", "gt_count": tot_tp + tot_fn, "pred_count": tot_tp + tot_fp, "tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "precision": round(float(np.mean([ev_per[c]["precision"] for c in act_ev])), 4) if act_ev else 0.0, "recall": round(float(np.mean([ev_per[c]["recall"] for c in act_ev])), 4) if act_ev else 0.0, "f1": round(float(np.mean([ev_per[c]["f1"] for c in act_ev])), 4) if act_ev else 0.0})

    fps_vals = [float(r["fps_proc"]) for r in (perf_rows or []) if r.get("fps_proc")]
    summary = {
        "total_videos": len(videos), "positive_videos": v_tp + v_fn, "normal_videos": v_fp + v_tn, "tolerance_sec": float(tol_sec),
        "video_level": {**v_prf, "tn": v_tn, "detection_rate": v_prf["recall"], "far": round(v_fp / max(1, v_fp + v_tn), 4) if (v_fp + v_tn) else 0.0, "multilabel_exact_match": round(exact_n / max(1, len(videos)), 4), "multilabel_jaccard": round(float(np.mean(jaccards)) if jaccards else 0.0, 4), "multilabel_macro_f1": round(float(np.mean([vl_per[c]["f1"] for c in act_vl])), 4) if act_vl else 0.0},
        "event_level": {"micro": ev_micro, "macro": {k: class_rows[-1][k] for k in ("precision", "recall", "f1")}},
        "temporal": {"onset_mae_sec": round(float(np.mean(onset_errs)), 3) if onset_errs else None, "interval_mae_sec": round(float(np.mean(int_errs)), 3) if int_errs else None},
        "runtime": {"avg_fps": round(float(np.mean(fps_vals)), 2) if fps_vals else None},
    }
    return {"summary": summary, "class_metrics_df": pd.DataFrame(class_rows), "confusion_df": conf_mat, "comparison_df": pd.DataFrame(comp_rows)}


def generate_eval_charts(eval_result, out_dir):
    out_p = Path(out_dir); out_p.mkdir(parents=True, exist_ok=True)
    s, cls_df, conf_df = eval_result["summary"], eval_result["class_metrics_df"], eval_result["confusion_df"]

    sub = cls_df[cls_df["event_type"].isin(list(ANOMALY_CLASSES) + ["OVERALL (Micro)"])]
    x, w = np.arange(len(sub)), 0.25
    fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=160)
    for off, col_n, lbl, clr in ((-w, "precision", "Precision", "#2563EB"), (0, "recall", "Recall", "#10B981"), (w, "f1", "F1-Score", "#F59E0B")):
        for b in ax.bar(x + off, sub[col_n], w, label=lbl, color=clr):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    vl, mae = s["video_level"], s["temporal"]["onset_mae_sec"]
    ax.set_ylim(0, 1.15); ax.set_xticks(x); ax.set_xticklabels([t.replace("OVERALL (Micro)", "GENEL\n(Micro)") for t in sub["event_type"]], fontweight="bold")
    ax.set_ylabel("Skor (0 - 1)"); ax.grid(axis="y", linestyle="--", alpha=0.35); ax.legend(loc="upper right")
    ax.set_title(f"Olay Bazlı Performans (±{s['tolerance_sec']:.1f}s) | DR={vl['detection_rate']:.2f}, FAR={vl['far']:.2f}, MAE={f'{mae:.2f}s' if mae is not None else '-'}", fontweight="bold")
    fig.tight_layout(); bar_png = out_p / "class_metrics_bar.png"; fig.savefig(bar_png); plt.close(fig)

    mat = conf_df.to_numpy(int)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=160)
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(conf_df.columns))); ax.set_yticks(np.arange(len(conf_df.index)))
    ax.set_xticklabels(conf_df.columns, rotation=22, ha="right", fontweight="bold"); ax.set_yticklabels(conf_df.index, fontweight="bold")
    ax.set_xlabel("Sistem Tahmini", fontweight="bold"); ax.set_ylabel("Ground Truth", fontweight="bold")
    ax.set_title(f"Zaman-Eşleşmeli Olay Karışıklık Matrisi (±{s['tolerance_sec']:.1f}s)", fontweight="bold")
    vmax = max(1, int(mat.max()))
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            ax.text(c, r, str(mat[r, c]), ha="center", va="center", color="white" if mat[r, c] > 0.55 * vmax else "#111827", fontsize=11, fontweight="bold" if mat[r, c] else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); fig.tight_layout()
    cm_png = out_p / "event_confusion_matrix.png"; fig.savefig(cm_png); plt.close(fig)
    return {"class_metrics_bar": bar_png, "event_confusion_matrix": cm_png}


def format_metrics_markdown(eval_result):
    s = eval_result["summary"]
    vl, ev_m, ev_M, tm, rt = s["video_level"], s["event_level"]["micro"], s["event_level"]["macro"], s["temporal"], s["runtime"]
    lines = [
        "# Test Seti Değerlendirme Raporu (`ground_truth.csv` vs `system_truth.csv`)", "",
        f"- **Toplam Video:** `{s['total_videos']}` (`{s['positive_videos']}` anomalili, `{s['normal_videos']}` normal) | **Tolerans:** `±{s['tolerance_sec']:.1f}s`",
        f"- **Video Seviyesi:** DR=`{vl['detection_rate']:.4f}` | Precision=`{vl['precision']:.4f}` | F1=`{vl['f1']:.4f}` | **False Alarm Rate (FAR)=`{vl['far']:.4f}`**",
        f"- **Çoklu Etiket (`video_labels`):** Exact=`{vl['multilabel_exact_match']:.4f}` | Jaccard=`{vl['multilabel_jaccard']:.4f}` | Macro-F1=`{vl['multilabel_macro_f1']:.4f}`",
        f"- **Olay Seviyesi (Micro / Macro F1):** `{ev_m['f1']:.4f}` / `{ev_M['f1']:.4f}` (`TP={ev_m['tp']}, FP={ev_m['fp']}, FN={ev_m['fn']}`)",
        f"- **Zaman Sapması (MAE) & Hız:** Başlangıç MAE=`{tm['onset_mae_sec']}s` | Aralık MAE=`{tm['interval_mae_sec']}s` | Ort. FPS=`{rt['avg_fps']}`", "",
        "| Sınıf | GT | Tahmin | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_result["class_metrics_df"].itertuples(index=False):
        lines.append(f"| `{r.event_type}` | {r.gt_count} | {r.pred_count} | {r.tp} | {r.fp} | {r.fn} | {r.precision:.4f} | {r.recall:.4f} | **{r.f1:.4f}** |")
    return "\n".join(lines) + "\n"


def run_dataset_evaluation(videos_dir, gt_csv_path, config_path=None, outputs_root=None, dataset_tag="test_25", tol_sec=2.0, render_videos=True, target_width=1280, verbose=True):
    """Tüm test videolarını çalıştırır, MP4'leri üretir ve GT karşılaştırmasını `outputs/evaluation/` altına kaydeder."""
    root = find_project_root()
    out_root, vdir = Path(outputs_root or (root / "outputs")), Path(videos_dir)
    gt_df, sep = load_ground_truth_csv(gt_csv_path)
    gt_map = gt_events_by_video(gt_df)
    video_names = list(dict.fromkeys(gt_df["video_name"].astype(str).str.strip().tolist()))

    events_by_vid, perf_rows, rendered = {}, [], []
    for idx, vname in enumerate(video_names, 1):
        vp = vdir / vname
        if not vp.is_file():
            if verbose: print(f"[UYARI] ({idx}/{len(video_names)}) Video bulunamadı: {vp}")
            events_by_vid[vname] = []
            continue
        if verbose: print(f"\n[{idx}/{len(video_names)}] {vname}")
        res = run_video_pipeline(vp, config_path=config_path, verbose=verbose)
        events_by_vid[vname] = res["events"]
        perf_rows.append({"video_name": vname, "fps_proc": res["fps_proc"]})
        if verbose: print(f"   -> Sistem: {_fmt_evs(res['events'])} | GT: {_fmt_evs(gt_map.get(vname, []))} ({res['fps_proc']:.1f} FPS)")
        if render_videos:
            rendered.append(render_annotated_video(res, out_root / "videos" / dataset_tag / f"{vp.stem}_demo.mp4", config_path=config_path, target_width=target_width, gt_events=gt_map.get(vname, []), verbose=verbose))

    sys_df = build_system_truth_df(video_names, events_by_vid, label_sep=sep)
    eval_res = evaluate_predictions(gt_df, sys_df, tol_sec=tol_sec, perf_rows=perf_rows)

    ev_dir = out_root / "evaluation"; ev_dir.mkdir(parents=True, exist_ok=True)
    if Path(gt_csv_path).is_file() and Path(gt_csv_path).resolve() != (ev_dir / "ground_truth.csv").resolve():
        shutil.copy2(gt_csv_path, ev_dir / "ground_truth.csv")
    sys_df.to_csv(ev_dir / "system_truth.csv", index=False, encoding="utf-8")
    eval_res["comparison_df"].to_csv(ev_dir / "comparison_table.csv", index=False, encoding="utf-8")
    eval_res["confusion_df"].to_csv(ev_dir / "confusion_matrix.csv", encoding="utf-8")
    (ev_dir / "metrics_report.md").write_text(format_metrics_markdown(eval_res), encoding="utf-8")
    charts = generate_eval_charts(eval_res, ev_dir)
    return {"gt_df": gt_df, "sys_df": sys_df, "eval_result": eval_res, "saved_paths": charts, "rendered_videos": rendered}
