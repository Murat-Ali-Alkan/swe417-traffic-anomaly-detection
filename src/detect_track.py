"""Katman 1 & Katman 2 — Nesne Tespiti (YOLO26) ve Çoklu Nesne Takibi (ByteTrack).

Bu modül, SWE 417 Project-9 kapsamında Katman 0 (`src/preprocess.py`) çıktısını
tüketerek sabit CCTV kavşak videolarından temiz araç yörüngeleri üretir:
1. Videoları doğrudan `iter_clean_frames` üzerinden okur (donmuş kareleri atlar,
   gerçek `timestamp_sec` ve `dt` değerlerini korur).
2. Donanım bağımsız (`device: "auto"` → `cuda` FP16 / `mps` FP32 / `cpu` FP32)
   olarak `YOLO26` + `ByteTrack` çalıştırır ve her video başlangıcında tracker
   durumunu (`model.predictor` + `BaseTrack.reset_id`) sıfırlar.
3. İki katmanlı motorlu araç sınıf tasarımını uygular:
   - `entity_group = "vehicle"` (sınıf titremesinde ID/kural kopmasını önler)
   - `dominant_class`: her `track_id` için yaşam boyu çoğunluk oylamasıyla
     (eşitlikte toplam güven skoru `sum(conf)` yüksek olan) sabitlenen araç sınıfı.
4. Faz 3 (`src/kinematics.py`) için standart 12 sütunlu zaman-serisi `DataFrame`
   ve isteğe bağlı CSV çıktısı üretir.

Referans:
    docs/phases/phase2-detect-track/design.md
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT
import yaml

from src.preprocess import (
    DEFAULT_PREPROCESS_CONFIG,
    iter_clean_frames,
    load_preprocess_config,
)

COCO_VEHICLE_NAMES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

ENTITY_GROUP_VEHICLE: str = "vehicle"

TRACK_COLUMNS: tuple[str, ...] = (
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
)

DEFAULT_DETECT_TRACK_CONFIG: dict[str, Any] = {
    "detector": {
        "model": "yolo26m.pt",
        "imgsz": 960,
        "conf": 0.20,
        "iou": 0.70,
        "agnostic_nms": True,
        "half": True,
        "device": "auto",
    },
    "classes": {
        "vehicle_ids": [2, 3, 5, 7],
    },
    "tracker": {
        "candidate": "bytetrack.yaml",
    },
    "preprocess": dict(DEFAULT_PREPROCESS_CONFIG),
}


def load_detect_track_config(
    config_path: str | Path = "configs/default.yaml",
) -> dict[str, Any]:
    """YAML konfigürasyon dosyasından `detector`, `classes`, `tracker` ve `preprocess` bloklarını okur.

    Dosya veya bazı alanlar eksikse güvenli Faz 2C varsayılanlarına düşer.

    Args:
        config_path: Merkezi YAML ayar dosyasının yolu.

    Returns:
        Dedektör, sınıf, tracker ve preprocess ayarlarını içeren sözlük.
    """
    cfg: dict[str, Any] = {
        "detector": dict(DEFAULT_DETECT_TRACK_CONFIG["detector"]),
        "classes": {
            "vehicle_ids": list(DEFAULT_DETECT_TRACK_CONFIG["classes"]["vehicle_ids"]),
        },
        "tracker": dict(DEFAULT_DETECT_TRACK_CONFIG["tracker"]),
        "preprocess": load_preprocess_config(config_path),
    }

    path = Path(config_path)
    if not path.is_file():
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    det = raw.get("detector")
    if isinstance(det, dict):
        if det.get("model"):
            cfg["detector"]["model"] = str(det["model"])
        if det.get("imgsz") is not None:
            cfg["detector"]["imgsz"] = int(det["imgsz"])
        if det.get("conf") is not None:
            cfg["detector"]["conf"] = float(det["conf"])
        if det.get("iou") is not None:
            cfg["detector"]["iou"] = float(det["iou"])
        if det.get("agnostic_nms") is not None:
            cfg["detector"]["agnostic_nms"] = bool(det["agnostic_nms"])
        if det.get("half") is not None:
            cfg["detector"]["half"] = bool(det["half"])
        if det.get("device"):
            cfg["detector"]["device"] = str(det["device"])

    cls_block = raw.get("classes")
    if isinstance(cls_block, dict) and cls_block.get("vehicle_ids"):
        cfg["classes"]["vehicle_ids"] = [int(c) for c in cls_block["vehicle_ids"]]

    trk = raw.get("tracker")
    if isinstance(trk, dict) and trk.get("candidate"):
        cfg["tracker"]["candidate"] = str(trk["candidate"])

    return cfg


def resolve_device(
    requested: str = "auto",
    prefer_half: bool = True,
) -> tuple[str, bool]:
    """Donanım bağımsız cihaz (`cuda -> mps -> cpu`) ve güvenli FP16 (`half`) ayarını belirler.

    CPU ve MPS ortamlarında `half` her zaman `False` döndürülür.
    """
    req = requested.strip().lower()
    cuda_ok = torch.cuda.is_available()
    mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())

    if req == "auto":
        if cuda_ok:
            device = "cuda"
        elif mps_ok:
            device = "mps"
        else:
            device = "cpu"
    elif req == "cuda" and cuda_ok:
        device = "cuda"
    elif req == "mps" and mps_ok:
        device = "mps"
    else:
        device = "cpu"

    use_half = bool(prefer_half and device == "cuda")
    return device, use_half


def _build_precision_kwargs(use_half: bool) -> dict[str, Any]:
    """Ultralytics FP16 ayarını deprecation uyarısı üretmeden oluşturur."""
    kwargs: dict[str, Any] = {"half": use_half}
    if "quantize" in DEFAULT_CFG_DICT:
        kwargs["quantize"] = 16 if use_half else None
    return kwargs


def reset_tracker_state(model: YOLO) -> None:
    """Video başlangıcında tracker iç durumunu ve global `BaseTrack` ID sayacını sıfırlar."""
    model.predictor = None
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        if hasattr(BaseTrack, "reset_id"):
            BaseTrack.reset_id()
        elif hasattr(BaseTrack, "_count"):
            BaseTrack._count = 0
    except Exception:
        pass


def compute_dominant_classes(df: pd.DataFrame) -> dict[int, str]:
    """Her `track_id` için yaşam boyu çoğunluk oylamasıyla sabit `dominant_class` belirler.

    Eşitlik durumunda ilgili sınıfa ait toplam güven skoru (`sum(conf)`) yüksek olan kazanır.
    """
    if df.empty:
        return {}

    counts_by_id: dict[int, Counter[str]] = defaultdict(Counter)
    conf_sum_by_id: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for tid, raw_cls, conf_val in zip(df["track_id"], df["raw_class"], df["conf"]):
        tid_int = int(tid)
        cls_str = str(raw_cls)
        counts_by_id[tid_int][cls_str] += 1
        conf_sum_by_id[tid_int][cls_str] += float(conf_val)

    dominant: dict[int, str] = {}
    for tid_int, cls_counts in counts_by_id.items():
        best_cls = max(
            cls_counts.keys(),
            key=lambda c: (cls_counts[c], conf_sum_by_id[tid_int][c]),
        )
        dominant[tid_int] = best_cls
    return dominant


def detect_and_track_video(
    video_path: str | Path,
    config_path: str | Path = "configs/default.yaml",
    model: YOLO | None = None,
    *,
    model_name: str | None = None,
    imgsz: int | None = None,
    conf: float | None = None,
    iou: float | None = None,
    agnostic_nms: bool | None = None,
    tracker: str | None = None,
    device: str | None = None,
    max_frames: int | None = None,
) -> pd.DataFrame:
    """Tek bir CCTV videosu üzerinde Katman 0 + YOLO26 + Tracker çalıştırıp zaman-serisi döner.

    Args:
        video_path: İşlenecek video dosyasının yolu.
        config_path: Merkezi YAML konfigürasyon dosyası (`configs/default.yaml`).
        model: Önceden yüklenmiş `YOLO` örneği (toplu işlerde tekrar yüklememek için).
        model_name: Config'deki `detector.model` değerini geçersiz kılmak için opsiyonel ad/yol.
        imgsz: Config'deki `detector.imgsz` değerini geçersiz kılmak için opsiyonel çözünürlük.
        conf: Opsiyonel güven eşiği.
        iou: Opsiyonel NMS IoU eşiği.
        agnostic_nms: Opsiyonel sınıf-bağımsız NMS bayrağı.
        tracker: Opsiyonel tracker YAML adı (varsayılan `bytetrack.yaml`).
        device: Opsiyonel cihaz (`auto`, `cuda`, `mps`, `cpu`).
        max_frames: Hızlı test için işlenecek azami temiz kare sayısı (`None` = tüm video).

    Returns:
        `TRACK_COLUMNS` şemasına sahip, `dominant_class` sütunu doldurulmuş `pd.DataFrame`.
    """
    vpath = Path(video_path)
    if not vpath.is_file():
        raise FileNotFoundError(f"Video dosyası bulunamadı: {vpath}")

    cfg = load_detect_track_config(config_path)
    det_cfg = cfg["detector"]
    prep_cfg = cfg["preprocess"]

    active_model_name = model_name or det_cfg["model"]
    active_imgsz = int(imgsz if imgsz is not None else det_cfg["imgsz"])
    active_conf = float(conf if conf is not None else det_cfg["conf"])
    active_iou = float(iou if iou is not None else det_cfg["iou"])
    active_agnostic = bool(
        agnostic_nms if agnostic_nms is not None else det_cfg["agnostic_nms"]
    )
    active_tracker = tracker or cfg["tracker"]["candidate"]
    active_classes: list[int] = list(cfg["classes"]["vehicle_ids"])

    resolved_device, use_half = resolve_device(
        requested=device or det_cfg["device"],
        prefer_half=bool(det_cfg["half"]),
    )

    yolo_model = model if model is not None else YOLO(active_model_name)
    reset_tracker_state(yolo_model)

    track_kwargs: dict[str, Any] = {
        "imgsz": active_imgsz,
        "conf": active_conf,
        "iou": active_iou,
        "agnostic_nms": active_agnostic,
        "classes": active_classes,
        "tracker": active_tracker,
        "persist": True,
        "device": resolved_device,
        "verbose": False,
        **_build_precision_kwargs(use_half),
    }

    dup_thresh = float(prep_cfg["duplicate_diff_thresh"])
    diff_resize_w = int(prep_cfg["diff_resize_width"])

    rows: list[dict[str, Any]] = []

    for clean_count, (frame_idx, timestamp_sec, dt, frame) in enumerate(
        iter_clean_frames(
            vpath,
            duplicate_diff_thresh=dup_thresh,
            diff_resize_width=diff_resize_w,
        ),
        start=1,
    ):
        results = yolo_model.track(source=frame, **track_kwargs)
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            if boxes.id is not None:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                clss = boxes.cls.detach().cpu().numpy().astype(int)
                ids = boxes.id.detach().cpu().numpy().astype(int)

                for tid, bbox, c_val, c_id in zip(ids, xyxy, confs, clss):
                    raw_cls = COCO_VEHICLE_NAMES.get(int(c_id), str(int(c_id)))
                    rows.append(
                        {
                            "frame_idx": int(frame_idx),
                            "timestamp_sec": round(float(timestamp_sec), 6),
                            "dt": round(float(dt), 6),
                            "track_id": int(tid),
                            "x1": round(float(bbox[0]), 2),
                            "y1": round(float(bbox[1]), 2),
                            "x2": round(float(bbox[2]), 2),
                            "y2": round(float(bbox[3]), 2),
                            "conf": round(float(c_val), 4),
                            "raw_class": raw_cls,
                            "entity_group": ENTITY_GROUP_VEHICLE,
                        }
                    )

        if max_frames is not None and clean_count >= max_frames:
            break

    if not rows:
        return pd.DataFrame(columns=list(TRACK_COLUMNS))

    df = pd.DataFrame(rows)
    dom_map = compute_dominant_classes(df)
    df["dominant_class"] = df["track_id"].map(dom_map)
    return df[list(TRACK_COLUMNS)]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SWE 417 Project-9 — Katman 1-2 Nesne Tespiti ve Takip (YOLO26 + ByteTrack)"
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="İşlenecek sabit CCTV video dosyası (geliştirme için data/dev/ kullanın)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Merkezi YAML ayar dosyası (varsayılan: configs/default.yaml)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="İsteğe bağlı CSV çıktı yolu (ör. outputs/tracks_dev_02.csv)",
    )
    parser.add_argument("--model", type=str, default=None, help="Config modelini geçersiz kıl")
    parser.add_argument("--imgsz", type=int, default=None, help="Config imgsz değerini geçersiz kıl")
    parser.add_argument("--device", type=str, default=None, help="auto / cuda / mps / cpu")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Hızlı doğrulama için işlenecek azami temiz kare sayısı",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    df = detect_and_track_video(
        video_path=args.video,
        config_path=args.config,
        model_name=args.model,
        imgsz=args.imgsz,
        device=args.device,
        max_frames=args.max_frames,
    )
    elapsed = time.perf_counter() - t0

    unique_tracks = int(df["track_id"].nunique()) if not df.empty else 0
    processed_frames = int(df["frame_idx"].nunique()) if not df.empty else 0
    dom_summary = (
        df.drop_duplicates("track_id")["dominant_class"].value_counts().to_dict()
        if not df.empty
        else {}
    )

    print(
        f"[detect_track] Video: {args.video.name} | Satır: {len(df)} | "
        f"Tespitli Kare: {processed_frames} | Benzersiz Track ID: {unique_tracks} | "
        f"Süre: {elapsed:.2f}s | Dominant Sınıflar: {dom_summary}"
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False, encoding="utf-8")
        print(f"[detect_track] CSV kaydedildi: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
