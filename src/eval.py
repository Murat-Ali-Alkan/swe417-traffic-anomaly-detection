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


def load_ground_truth_csv(gt_csv_path, *, strict=False):
    """`ground_truth.csv` dosyasını okur ve `video_labels` ayırıcısını tespit eder."""
    df = pd.read_csv(gt_csv_path, keep_default_na=not strict)
    df.columns = [str(c).strip() for c in df.columns]
    for col in TRUTH_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    sep = next((c for val in df["video_labels"].dropna().astype(str) for c in (";", "|", "+", ",") if c in val), ";")
    out = _validate_baseline_gt(df) if strict else df[TRUTH_COLUMNS].copy()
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
        uniq = list(dict.fromkeys(normalize_label(e["event_type"]) for e in evs if normalize_label(e["event_type"]) in ANOMALY_CLASSES + ("anomaly",)))
        v_lbl = label_sep.join(uniq) or "normal"
        for ev in evs:
            src = f" | src={ev['details']['source']}" if ev.get("details", {}).get("source") else ""
            note = _event_note(ev, src)
            rows.append({"video_name": vname, "video_labels": v_lbl, "event_type": normalize_label(ev["event_type"]), "start_sec": round(float(ev["start_sec"]), 2), "end_sec": round(float(ev["end_sec"]), 2), "notes": note})
    return pd.DataFrame(rows, columns=TRUTH_COLUMNS)


def _extract_maps(df, classes=ANOMALY_CLASSES + ("anomaly",)):
    lbls, evs = {}, {}
    for r in df.itertuples(index=False):
        v = str(r.video_name).strip()
        if not v:
            continue
        parsed = {normalize_label(p) for p in re.split(r"[;,|+]+", str(r.video_labels or "")) if p.strip()} & set(classes)
        lbls.setdefault(v, set()).update(parsed)
        elist = evs.setdefault(v, [])
        et = normalize_label(r.event_type)
        if et in classes:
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
    gt_lbls, gt_evs = _extract_maps(gt_df, ANOMALY_CLASSES)
    sys_lbls, sys_evs = _extract_maps(sys_df, ANOMALY_CLASSES)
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


def _validate_baseline_gt(df):
    """Check raw labels before permissive normalization or event matching."""
    if df.empty:
        raise ValueError("Ground Truth boş.")
    allowed = set(ANOMALY_CLASSES) | {"normal", "none", "anomaly", "crash", "accident",
                                      "nearmiss", "decel", "braking", "wrongway"}
    errors = []
    for line, row in enumerate(df.itertuples(index=False), 2):
        name = str(row.video_name).strip()
        location = f"Satır {line} ({name})"
        if name.lower() in ("", "nan"):
            errors.append(f"{location}: video_name eksik")
        labels = [x.strip() for x in re.split(r"[;,|+]+", str(row.video_labels)) if x.strip()]
        event = str(row.event_type).strip()
        if not labels and not event:
            errors.append(f"{location}: etiket eksik")
        for label in labels + ([event] if event else []):
            if label.lower().replace("-", "_").replace(" ", "_") not in allowed:
                errors.append(f"{location}: tanınmayan etiket {label!r}")
        if normalize_label(event) == "normal":
            if any(normalize_label(label) != "normal" for label in labels):
                errors.append(f"{location}: anomali için event_type eksik veya normal")
            continue
        start, end = str(row.start_sec).strip(), str(row.end_sec).strip()
        if not start and not end:
            errors.append(f"{location}: start_sec ve end_sec eksik")
            continue
        # As in gt_events_by_video, a single timestamp marks a point event.
        st, en = _to_float(start or end), _to_float(end or start)
        if st is None or en is None or not 0 <= st <= en:
            errors.append(f"{location}: geçersiz start_sec={start!r}, end_sec={end!r}")
    if errors:
        raise ValueError("Geçersiz Ground Truth:\n" + "\n".join(errors))
    return df[TRUTH_COLUMNS].copy()


def run_dataset_evaluation(videos_dir, gt_csv_path, config_path=None, outputs_root=None, dataset_tag="test_25", tol_sec=2.0, render_videos=True, target_width=1280, verbose=True, include_baselines=False):
    """Tüm test videolarını çalıştırır, MP4'leri üretir ve GT karşılaştırmasını `outputs/evaluation/` altına kaydeder."""
    root = find_project_root()
    out_root, vdir = Path(outputs_root or (root / "outputs")), Path(videos_dir)
    if include_baselines and (not gt_csv_path or not Path(gt_csv_path).is_file()):
        raise FileNotFoundError(f"Ground Truth bulunamadı: {gt_csv_path}")
    gt_df, sep = load_ground_truth_csv(gt_csv_path, strict=include_baselines)
    gt_map = gt_events_by_video(gt_df)
    video_names = list(dict.fromkeys(gt_df["video_name"].astype(str).str.strip().tolist()))

    v1_yaml, v2_yaml = root / "src" / "v1.yaml", root / "src" / "default.yaml"
    cfg_resolved = Path(config_path).resolve() if config_path else v2_yaml.resolve()
    active_is_v1 = v1_yaml.is_file() and cfg_resolved == v1_yaml.resolve()
    alt_cfg = (v2_yaml if active_is_v1 else v1_yaml) if (include_baselines and v1_yaml.is_file()) else None

    if include_baselines:
        missing = [name for name in video_names if not (vdir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Eksik videolar: {', '.join(missing)}")
    events_by_vid, perf_rows, rendered = {}, [], []
    runs = {}
    for idx, vname in enumerate(video_names, 1):
        vp = vdir / vname
        if not include_baselines and not vp.is_file():
            if verbose: print(f"[UYARI] ({idx}/{len(video_names)}) Video bulunamadı: {vp}")
            events_by_vid[vname] = []
            continue
        if verbose: print(f"\n[{idx}/{len(video_names)}] {vname}")
        if include_baselines:
            from src.baselines import evaluate_all_baselines
            res, runs[vname] = evaluate_all_baselines(vp, config_path, alt_config_path=alt_cfg)
        else:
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
    result = {"gt_df": gt_df, "sys_df": sys_df, "eval_result": eval_res, "saved_paths": charts, "rendered_videos": rendered}
    if include_baselines:
        result["baselines"] = _compare_methods(gt_df, sys_df, eval_res, runs, sep, tol_sec, ev_dir, active_is_v1=active_is_v1)
        charts.update(result["baselines"]["paths"])
    return result


def evaluate_track_baselines(video_path, config_path=None, summarize=None):
    """Run B2 and B3 on one raw tracking pass, with no GT or disk cache."""
    from time import perf_counter
    from src.detect_track import detect_and_track_video
    from src.baselines import run_isolation_forest_baseline, run_simple_yolo_iou_baseline

    start = perf_counter()
    tracks_df = detect_and_track_video(video_path, config_path=config_path)
    result = {"tracking_sec": perf_counter() - start}
    for name, method in (("b2", run_isolation_forest_baseline),
                         ("b3", run_simple_yolo_iou_baseline)):
        start = perf_counter()
        events = method(tracks_df)
        result[name] = {"events": events, "elapsed_sec": perf_counter() - start}

    # Compute optional diagnostics before releasing this video's raw tracks.
    if summarize is not None:
        result["summary"] = summarize(tracks_df)
    return result


def _event_note(event, source):
    note = f"peak={event['peak_sec']:.2f}s"
    if "score" in event:
        note += f" | score={event['score']:.2f} | IDs={event.get('track_ids', [])} {event.get('dominant_classes', [])}"
    return note + source


def _common_metrics(gt_df, predictions, tol_sec):
    """Count all anomaly classes together, with one-to-one event matching."""
    labels, actual = _extract_maps(gt_df)
    predicted, events = _extract_maps(predictions)
    tp = fp = fn = tn = matched = missed = extra = 0
    for video, truth in labels.items():
        positive = bool(predicted.get(video, set()))
        tp += bool(truth) and positive
        fp += not truth and positive
        fn += bool(truth) and not positive
        tn += not truth and not positive
        truth_events = actual.get(video, [])
        pred_events = events.get(video, [])
        pairs, _, _ = _match_events(truth_events, pred_events, tol_sec, same_class=False)
        matched += len(pairs)
        missed += len(truth_events) - len(pairs)
        extra += len(pred_events) - len(pairs)
    scores = _prf(tp, fp, fn)
    return dict(video_dr=scores["recall"], video_precision=scores["precision"],
                video_f1=scores["f1"], video_far=round(fp / (fp + tn), 4) if fp + tn else None,
                event_f1_any_class=_prf(matched, extra, missed)["f1"],
                gt_total=int(matched + missed), detected_total=int(matched + extra),
                tp_matched=int(matched), fp_extra=int(extra), fn_missed=int(missed))


# [SUNUM SAYIM TABLOSU & GRAFIGI] Her yöntem için GT vs Tespit (TP + FP / FN) özeti ve grafiği
def _build_count_outputs(gt_df, pred_by_method, count_rows, folder, tol_sec):
    """Toplam ve video-bazlı anomali sayım CSV'leri ile GT çizgili yığılı çubuk grafiğini üretir."""
    labels, actual = _extract_maps(gt_df)
    videos = list(dict.fromkeys(gt_df["video_name"].astype(str).str.strip().tolist()))
    ev_maps = {short: _extract_maps(df)[1] for short, df in pred_by_method}

    per_video = []
    for v in videos:
        row = {
            "video_name": v,
            "gt_labels": ";".join(sorted(labels.get(v, set()))) or "normal",
            "gt_count": len(actual.get(v, [])),
        }
        for short, _df in pred_by_method:
            row[short] = len(ev_maps[short].get(v, []))
        per_video.append(row)

    summary_df = pd.DataFrame(count_rows)
    per_video_df = pd.DataFrame(per_video)
    p_sum = folder / "anomaly_counts_summary.csv"
    p_vid = folder / "anomaly_counts_per_video.csv"
    p_png = folder / "anomaly_counts_chart.png"
    summary_df.to_csv(p_sum, index=False, encoding="utf-8")
    per_video_df.to_csv(p_vid, index=False, encoding="utf-8")

    gt_total = int(summary_df["gt_total"].iloc[0]) if not summary_df.empty else 0
    x = np.arange(len(summary_df))
    tp_vals = summary_df["tp_matched"].to_numpy(int)
    fp_vals = summary_df["fp_extra"].to_numpy(int)
    tot_vals = summary_df["detected_total"].to_numpy(int)

    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=220)
    ax.bar(x, tp_vals, 0.52, label="Doğru Eşleşen (TP)", color="#047857")
    ax.bar(x, fp_vals, 0.52, bottom=tp_vals, label="Fazla Alarm (FP)", color="#EA580C")
    ax.axhline(gt_total, color="#2563EB", linestyle="--", linewidth=2.2, label=f"Gerçek Anomali Sayısı (GT = {gt_total})")
    ymax = max(1, gt_total, int(tot_vals.max()) if len(tot_vals) else 1)
    for xi, tot, tp_v, fp_v in zip(x, tot_vals, tp_vals, fp_vals):
        ax.text(xi, tot + ymax * 0.02, f"{tot}\n(TP:{tp_v} / FP:{fp_v})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, [m.split(" (")[0] for m in summary_df["method"]], fontweight="bold")
    ax.set_ylim(0, ymax * 1.26)
    ax.set_ylabel("Anomali Olay Sayısı", fontweight="bold")
    ax.set_title(f"Anomali Sayısı Karşılaştırması: Tespit Edilen vs Gerçek (GT = {gt_total}, ±{tol_sec:g} sn)", fontweight="bold", pad=28)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    fig.savefig(p_png)
    plt.close(fig)
    return summary_df, per_video_df, {"counts_summary": p_sum, "counts_per_video": p_vid, "counts_chart": p_png}


def _compare_methods(gt_df, sys_df, eval_res, runs, sep, tol_sec, folder, active_is_v1=False):
    has_alt = bool(runs) and all("alt" in run for run in runs.values())
    specs = [
        ("b1", "MOG2 + Blob (Zivkovic 2004)", "MOG2 + Blob", "Classical DIP", False),
        ("b2", "Isolation Forest (Liu 2008)", "Isolation Forest", "Unsupervised ML", False),
        ("b3", "Simple YOLO+IoU (Ijjina 2019)", "Simple YOLO+IoU", "Detection + rules", True),
    ]
    if has_alt:
        v1_key, v2_key = ("ours", "alt") if active_is_v1 else ("alt", "ours")
        specs.append((v1_key, "Proposed System v1 (6-clip dev)", "Proposed v1", "Hybrid (v1)", True))
        specs.append((v2_key, "Proposed System v2 (25-clip dev)", "Proposed v2", "Hybrid (v2)", True))
    else:
        lbl = "Proposed System v1" if active_is_v1 else "Proposed System (Ours)"
        specs.append(("ours", lbl, "Proposed", "Hybrid", True))

    common, multiclass, count_rows, pred_by_method, paths = [], [], [], [], {}
    for key, name, short, paradigm, is_multiclass in specs:
        if key == "ours":
            predictions = sys_df
            fps = eval_res["summary"]["runtime"]["avg_fps"]
        else:
            events = {v: run[key]["events"] for v, run in runs.items()}
            predictions = build_system_truth_df(list(runs), events, label_sep=sep)
            file_tag = ("v2" if active_is_v1 else "v1") if key == "alt" else key
            paths[file_tag] = folder / f"system_truth_{file_tag}.csv"
            predictions.to_csv(paths[file_tag], index=False, encoding="utf-8")
            fps = round(float(np.mean([run[key]["fps_proc"] for run in runs.values()])), 2)

        metrics = _common_metrics(gt_df, predictions, tol_sec)
        common.append(dict(
            method=name, paradigm=paradigm,
            video_dr=metrics["video_dr"], video_precision=metrics["video_precision"],
            video_f1=metrics["video_f1"], video_far=metrics["video_far"],
            event_f1_any_class=metrics["event_f1_any_class"], avg_fps=fps,
        ))
        count_rows.append(dict(
            method=name, gt_total=metrics["gt_total"], detected_total=metrics["detected_total"],
            tp_matched=metrics["tp_matched"], fp_extra=metrics["fp_extra"], fn_missed=metrics["fn_missed"],
        ))
        pred_by_method.append((short, predictions))

        if is_multiclass:
            # evaluate_predictions uses same_class=True for the per-class counts.
            result = eval_res if key == "ours" else evaluate_predictions(gt_df, predictions, tol_sec)
            f1 = result["class_metrics_df"].set_index("event_type")["f1"]
            row = {"method": name, **{c: f1[c] for c in ANOMALY_CLASSES}}
            row["Micro F1"] = f1["OVERALL (Micro)"]
            row["Macro F1"] = f1["OVERALL (Macro)"]
            multiclass.append(row)

    table1, table2 = pd.DataFrame(common), pd.DataFrame(multiclass)
    counts_sum, counts_vid, count_paths = _build_count_outputs(gt_df, pred_by_method, count_rows, folder, tol_sec)
    paths.update(table1=folder / "baseline_table1_common.csv",
                 table2=folder / "baseline_table2_multiclass.csv",
                 report=folder / "baseline_comparison.md",
                 chart=folder / "baseline_comparison_chart.png",
                 **count_paths)
    table1.to_csv(paths["table1"], index=False)
    table2.to_csv(paths["table2"], index=False)
    _write_comparison(table1, table2, counts_sum, paths, tol_sec)
    return {"table1": table1, "table2": table2, "counts_summary": counts_sum, "counts_per_video": counts_vid, "paths": paths}


def _write_comparison(table1, table2, counts_sum, paths, tol_sec):
    lines = ["# Literatür ve Sürüm Karşılaştırması (3 Baseline + v1 + v2)", "",
             f"Olay eşleştirme toleransı ±{tol_sec:g} sn. FPS video başına hızların ortalamasıdır.",
             "Takip kullanan her yönteme ortak tespit ve takip süresi dahildir. Render ve raporlama hariçtir."]
    for title, table in [("Tablo 1 — Sınıftan bağımsız sonuçlar", table1),
                         ("Tablo 2 — Sınıf bazında olay F1", table2),
                         ("Tablo 3 — Anomali Sayısı Özeti (Gerçek GT vs Tespit Edilen)", counts_sum)]:
        lines.extend(["", "## " + title, "", "| " + " | ".join(table.columns) + " |",
                      "|" + "---|" * len(table.columns)])
        for row in table.itertuples(index=False, name=None):
            lines.append("| " + " | ".join("—" if pd.isna(x) else str(x) for x in row) + " |")
    lines.extend(["", "Macro F1 yalnızca gerçek olay bulunan sınıfları kapsar.",
                  "", "**Yöntem notu** — Isolation Forest araç seviyesinde tahmin yapar ve "
                  "olay aralığı olarak aracın tüm iz süresini kullanır. Bu geniş aralık, "
                  "gerçek olayla zaman çakışması olasılığını artırarak zaman eşleşmeli F1 "
                  "skorunu avantajlı etkileyebilir.",
                  "", "![Yöntem karşılaştırması](baseline_comparison_chart.png)",
                  "", "![Anomali sayısı karşılaştırması](anomaly_counts_chart.png)"])
    paths["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=220)
    x = np.arange(len(table1))
    for offset, col, label, color in [(-.24, "video_dr", "Video DR", "#2563EB"),
                                      (0, "video_far", "Video FAR (düşük daha iyi)", "#D97706"),
                                      (.24, "event_f1_any_class", "Zaman eşleşmeli anomali F1", "#047857")]:
        values = pd.to_numeric(table1[col], errors="coerce")
        bars = ax.bar(x + offset, values, .24, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set_xticks(x, [name.split(" (")[0] for name in table1.method])
    ax.set_ylim(0, 1.18)
    ax.set_title(f"Video ve olay düzeyinde karşılaştırma (±{tol_sec:g} sn)")
    ax.legend(ncol=3, loc="upper center", frameon=False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(paths["chart"])
    plt.close(fig)
