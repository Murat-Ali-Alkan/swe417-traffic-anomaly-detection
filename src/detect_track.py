"""Katman 1–2 — Araç Tespiti (YOLO26m) ve Çoklu Nesne Takibi (ByteTrack).

Katman 0 (`src/preprocess.py`) üzerinden temizlenen kareleri alır, `configs/default.yaml`
ayarlarıyla araçları tespit edip takip eder ve Faz 3 (`src/kinematics.py`) için
standart 12 sütunlu zaman-serisi DataFrame'i döndürür.

Kullanım:
    python -m src.detect_track --video data/dev/dev_01_normal.mp4
    python -m src.detect_track --video data/dev/dev_02_collision.mp4 --save-csv outputs/dev_02_tracks.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.trackers.basetrack import BaseTrack
import yaml

from src.preprocess import iter_clean_frames, load_preprocess_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent

COCO_VEHICLE_NAMES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

TRACK_COLUMNS: list[str] = [
    "frame_idx",
    "timestamp_sec",
    "dt",
    "track_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "conf",
    "raw_class",
    "entity_group",
    "dominant_class",
]


def load_detect_track_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """`configs/default.yaml` içinden dedektör, sınıf, tracker ve preprocess ayarlarını okur."""
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.is_file() else {}
    det = raw.get("detector") or {}
    cls = raw.get("classes") or {}
    trk = raw.get("tracker") or {}

    return {
        "model": str(det.get("model", "yolo26m.pt")),
        "imgsz": int(det.get("imgsz", 960)),
        "conf": float(det.get("conf", 0.20)),
        "iou": float(det.get("iou", 0.70)),
        "agnostic_nms": bool(det.get("agnostic_nms", True)),
        "half": bool(det.get("half", True)),
        "device": str(det.get("device", "auto")).strip().lower(),
        "vehicle_ids": [int(c) for c in cls.get("vehicle_ids", [2, 3, 5, 7])],
        "tracker": str(trk.get("candidate", "bytetrack.yaml")),
        "preprocess": load_preprocess_config(path),
    }


def resolve_device(requested: str = "auto", config_half: bool = True) -> tuple[str, bool]:
    """Donanıma göre cihaz (`cuda -> mps -> cpu`) ve FP16 (`half`) kararını döndürür."""
    req = requested.strip().lower()
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    if req == "auto":
        device = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
    elif req == "cuda" and cuda_ok:
        device = "cuda"
    elif req == "mps" and mps_ok:
        device = "mps"
    else:
        device = "cpu"

    return device, bool(config_half and device == "cuda")


def assign_dominant_classes(df: pd.DataFrame) -> pd.DataFrame:
    """Her `track_id` için çoğunluk oylamasıyla (eşitlikte toplam `conf`) `dominant_class` atar."""
    if df.empty:
        return df

    stats = (
        df.groupby(["track_id", "raw_class"], as_index=False)
        .agg(count=("conf", "size"), conf_sum=("conf", "sum"))
        .sort_values(["track_id", "count", "conf_sum"], ascending=[True, False, False])
        .drop_duplicates("track_id")
    )
    dominant_map = dict(zip(stats["track_id"], stats["raw_class"]))
    df["dominant_class"] = df["track_id"].map(dominant_map)
    return df


def detect_and_track_video(
    video_path: str | Path,
    config: dict[str, Any] | None = None,
    config_path: str | Path = "configs/default.yaml",
    device: str | None = None,
    model: YOLO | None = None,
) -> pd.DataFrame:
    """Tek bir videoyu Katman 0 + YOLO26m + ByteTrack ile işleyip 12 sütunlu DataFrame döndürür."""
    cfg = dict(config) if config is not None else load_detect_track_config(config_path)
    prep = cfg["preprocess"]
    resolved_device, use_half = resolve_device(device or cfg["device"], cfg["half"])

    if model is None:
        model_file = Path(cfg["model"])
        if not model_file.is_file() and (PROJECT_ROOT / cfg["model"]).is_file():
            model_file = PROJECT_ROOT / cfg["model"]
        model = YOLO(str(model_file))

    # Video bazlı tracker durum ve ID sıfırlaması (sızıntıyı önler)
    model.predictor = None
    BaseTrack.reset_id()
    precision_kw = (
        {"quantize": 16 if use_half else None}
        if "quantize" in DEFAULT_CFG_DICT
        else {"half": use_half}
    )

    rows: list[dict[str, Any]] = []
    for frame_idx, timestamp_sec, dt, frame in iter_clean_frames(
        video_path,
        duplicate_diff_thresh=float(prep["duplicate_diff_thresh"]),
        diff_resize_width=int(prep["diff_resize_width"]),
    ):
        results = model.track(
            source=frame,
            imgsz=cfg["imgsz"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            agnostic_nms=cfg["agnostic_nms"],
            classes=cfg["vehicle_ids"],
            tracker=cfg["tracker"],
            persist=True,
            device=resolved_device,
            verbose=False,
            **precision_kw,
        )
        boxes = results[0].boxes if results else None
        if boxes is None or boxes.id is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        ids = boxes.id.detach().cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf_val, cls_id, tid in zip(xyxy, confs, clss, ids):
            raw_cls = COCO_VEHICLE_NAMES.get(int(cls_id), str(cls_id))
            rows.append(
                {
                    "frame_idx": int(frame_idx),
                    "timestamp_sec": round(float(timestamp_sec), 6),
                    "dt": round(float(dt), 6),
                    "track_id": int(tid),
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                    "conf": round(float(conf_val), 4),
                    "raw_class": raw_cls,
                    "entity_group": "vehicle",
                    "dominant_class": raw_cls,
                }
            )

    df = pd.DataFrame(rows, columns=TRACK_COLUMNS)
    return assign_dominant_classes(df)


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası (`python -m src.detect_track`)."""
    parser = argparse.ArgumentParser(description="Katman 1–2: Araç Tespiti ve Takibi")
    parser.add_argument("--video", type=str, required=True, help="İşlenecek video dosyası")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML ayar dosyası")
    parser.add_argument("--device", type=str, default=None, choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--save-csv", type=str, default=None, help="Opsiyonel çıktı CSV yolu")
    args = parser.parse_args(argv)

    df = detect_and_track_video(args.video, config_path=args.config, device=args.device)
    n_ids = int(df["track_id"].nunique()) if not df.empty else 0
    dom_counts = df.drop_duplicates("track_id")["dominant_class"].value_counts().to_dict() if not df.empty else {}
    print(f"[OK] {Path(args.video).name} | satır={len(df)} | benzersiz ID={n_ids} | sınıflar={dom_counts}")

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"[CSV] Kaydedildi: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
