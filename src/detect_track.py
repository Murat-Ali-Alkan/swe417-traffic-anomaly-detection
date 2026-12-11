"""Katman 1–2 — Araç Tespiti (YOLO26m) ve Çoklu Nesne Takibi (ByteTrack)."""

from pathlib import Path
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.trackers.basetrack import BaseTrack

from src.preprocess import iter_clean_frames, load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
TRACK_COLUMNS = [
    "frame_idx", "timestamp_sec", "dt", "track_id",
    "x1", "y1", "x2", "y2", "conf", "raw_class", "entity_group", "dominant_class",
]


def resolve_device(requested="auto", config_half=True):
    """GPU (CUDA/MPS) varsa seçer, yoksa otomatik CPU'ya düşer."""
    req = str(requested).strip().lower()
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    if req == "auto":
        dev = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
    else:
        dev = req if (req == "cuda" and cuda_ok) or (req == "mps" and mps_ok) else "cpu"
    return dev, bool(config_half and dev == "cuda")


def _assign_dominant_classes(df):
    """Her takip ID'sine tüm karelerdeki çoğunluk oylamasıyla tek baskın sınıf atar."""
    if df.empty:
        return df
    votes = (
        df.groupby(["track_id", "raw_class"], as_index=False)
        .agg(count=("conf", "size"), conf_sum=("conf", "sum"))
        .sort_values(["track_id", "count", "conf_sum"], ascending=[True, False, False])
        .drop_duplicates("track_id")
    )
    df["dominant_class"] = df["track_id"].map(dict(zip(votes["track_id"], votes["raw_class"])))
    return df


def detect_and_track_video(video_path, config_path=None, device=None, model=None):
    """Videoyu YOLO26m + ByteTrack ile işleyip araç takip tablosunu (DataFrame) döndürür."""
    full_cfg = load_config(config_path=config_path)
    det, cls_cfg, trk, prep = full_cfg["detector"], full_cfg["classes"], full_cfg["tracker"], full_cfg["preprocess"]
    dev, use_half = resolve_device(device or det["device"], det["half"])

    if model is None:
        m_path = Path(det["model"])
        if not m_path.is_file() and (PROJECT_ROOT / det["model"]).is_file():
            m_path = PROJECT_ROOT / det["model"]
        model = YOLO(str(m_path))

    # Her yeni video başında tracker durumunu ve ID sayacını sıfırla
    model.predictor = None
    BaseTrack.reset_id()
    prec_kw = {"quantize": 16 if use_half else None} if "quantize" in DEFAULT_CFG_DICT else {"half": use_half}

    rows = []
    for f_idx, t_sec, dt, frame in iter_clean_frames(video_path, prep["duplicate_diff_thresh"], prep["diff_resize_width"]):
        # [NESNE TESPITI & TAKIP] YOLO26m (imgsz=960, agnostic_nms) + ByteTrack
        res = model.track(
            source=frame, imgsz=det["imgsz"], conf=det["conf"], iou=det["iou"],
            agnostic_nms=det["agnostic_nms"], classes=cls_cfg["vehicle_ids"],
            tracker=trk["candidate"], persist=True, device=dev, verbose=False, **prec_kw,
        )
        boxes = res[0].boxes if res else None
        if boxes is None or boxes.id is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        ids = boxes.id.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), conf_v, cid, tid in zip(xyxy, confs, clss, ids):
            cname = COCO_VEHICLES.get(int(cid), str(cid))
            rows.append({
                "frame_idx": int(f_idx), "timestamp_sec": round(float(t_sec), 6), "dt": round(float(dt), 6),
                "track_id": int(tid), "x1": round(float(x1), 2), "y1": round(float(y1), 2),
                "x2": round(float(x2), 2), "y2": round(float(y2), 2),
                "conf": round(float(conf_v), 4), "raw_class": cname,
                "entity_group": "vehicle", "dominant_class": cname,
            })

    return _assign_dominant_classes(pd.DataFrame(rows, columns=TRACK_COLUMNS))
