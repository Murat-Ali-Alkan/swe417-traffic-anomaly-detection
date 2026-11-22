"""SWE 417 Project-9 — Faz 2 / Aşama 2A: Dedektör Kıyaslaması (YOLO26s vs YOLO26m, 640 vs 960).

Bu deney betiği yalnızca `data/dev/` (6 video) üzerinde çalışır (`data/test_25/` klasörüne
kesinlikle dokunmaz) ve tüm videoları Katman 0 (`src.preprocess.iter_clean_frames`)
üzerinden okuyarak aşağıdaki iki deneyi yürütür:

1. Bölüm A — 4 Ana Dedektör Konfigürasyonu (`yolo26s.pt` & `yolo26m.pt` @ `imgsz=640` & `960`):
   - Sabit ayarlar: `tracker="bytetrack.yaml"`, `conf=0.20`, `iou=0.70`,
     `classes=[2, 3, 5, 7]`, `persist=True`, `verbose=False`, `device="auto"`,
     CUDA'da `half=True` (FP16).
   - Her `(model, imgsz)` için 1 kısa warm-up çıkarımı yapılır; her video başında
     tracker state (`model.predictor = None`) sıfırlanır ve CUDA peak VRAM
     (`allocated` & `reserved`) ölçülür.
   - Ölçülen metrikler: `infer_fps`, `e2e_fps`, `peak_vram_alloc_mb`,
     `peak_vram_reserved_mb`, `total_clean_frames`, `det_per_frame`, `mean_conf`,
     `unique_track_ids`, `class_flicker_pct` (ardışık geçiş bazlı) &
     `flicker_tracks_pct` (en az 1 kez sınıfı değişen iz oranı),
     `overlap_pairs_iou15` (`IoU >= 0.15`) ve `overlap_pairs_iou30` (`IoU >= 0.30`).

2. Bölüm B — YOLO26 End-to-End / NMS Örtüşme Kontrolü (`dev_02_collision.mp4` & `dev_03_nearmiss.mp4`):
   - Kurulu `ultralytics` sürümünde `YOLO26` modelinin `end2end` (NMS-free)
     özelliğini (`getattr(model.model, "end2end", None)`, `Detect.one2one_cv2`,
     `AutoBackend(end2end=args.nms is False)`) inceler ve loglar.
   - `dev_02_collision.mp4` ve `dev_03_nearmiss.mp4` üzerinde varsayılan mod
     (`nms=None` -> `end2end=False`, `one2many` + harici NMS) ile alternatif
     `iou` (`0.50`, `0.70`, `0.85`), `agnostic_nms=True` ve gerçek End-to-End
     NMS-free (`nms=False` -> `end2end=True`, `one2one` head) modlarını
     `det_per_frame`, `overlap_pairs_iou15` ve `overlap_pairs_iou30` metrikleriyle
     karşılaştırır.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG_DICT

# Doğrudan `python experiments/phase2a_detector_benchmark.py` çalıştırıldığında
# `from src.preprocess import ...` importunun hatasız çalışması için proje kökünü ekle.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import VIDEO_EXTENSIONS, iter_clean_frames, load_preprocess_config  # noqa: E402

VEHICLE_CLASSES: list[int] = [2, 3, 5, 7]
COCO_VEHICLE_NAMES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

MAIN_CONFIGS: list[tuple[str, int]] = [
    ("yolo26s.pt", 640),
    ("yolo26s.pt", 960),
    ("yolo26m.pt", 640),
    ("yolo26m.pt", 960),
]

OVERLAP_TARGET_VIDEOS: tuple[str, ...] = (
    "dev_02_collision.mp4",
    "dev_03_nearmiss.mp4",
)


def resolve_device(requested: str = "auto") -> tuple[str, bool, dict[str, Any]]:
    """Cihaz politikasını (`auto`: `cuda -> mps -> cpu`) ve FP16 (`half`) durumunu belirler."""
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

    use_half = device == "cuda"
    hw_info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": str(torch.version.cuda),
        "ultralytics_version": ultralytics.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "requested_device": requested,
        "resolved_device": device,
        "half": use_half,
        "gpu_name": "N/A",
        "total_vram_mb": 0.0,
        "total_vram_gb": 0.0,
    }

    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        hw_info["gpu_name"] = torch.cuda.get_device_name(0)
        hw_info["total_vram_mb"] = round(props.total_memory / (1024**2), 2)
        hw_info["total_vram_gb"] = round(props.total_memory / (1024**3), 2)

    return device, use_half, hw_info


def _build_precision_kwargs(use_half: bool) -> dict[str, Any]:
    """Ultralytics FP16 ayarını deprecation uyarısı üretmeden güvenli şekilde oluşturur."""
    kwargs: dict[str, Any] = {"half": use_half}
    if "quantize" in DEFAULT_CFG_DICT:
        kwargs["quantize"] = 16 if use_half else None
    return kwargs


def reset_tracker_state(model: YOLO) -> None:
    """Video başlangıcında tracker iç durumunu ve global ID sayacını sıfırlar."""
    model.predictor = None
    try:
        from ultralytics.trackers.basetrack import BaseTrack

        if hasattr(BaseTrack, "reset_id"):
            BaseTrack.reset_id()
        elif hasattr(BaseTrack, "_count"):
            BaseTrack._count = 0
    except Exception:
        pass


def reset_cuda_memory(device: str) -> None:
    """CUDA önbelleğini temizler ve peak VRAM istatistiklerini sıfırlar."""
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)


def compute_pairwise_overlap_counts(
    xyxy: np.ndarray,
    clss: np.ndarray | None = None,
) -> dict[str, int]:
    """Aynı karedeki kutu çiftleri arasında IoU >= 0.15 ve IoU >= 0.30 olan çift sayısını hesaplar."""
    n = int(xyxy.shape[0])
    if n < 2:
        return {
            "pairs_iou15": 0,
            "pairs_iou30": 0,
            "same_cls_iou15": 0,
            "same_cls_iou30": 0,
            "diff_cls_iou15": 0,
            "diff_cls_iou30": 0,
        }

    x1 = xyxy[:, 0]
    y1 = xyxy[:, 1]
    x2 = xyxy[:, 2]
    y2 = xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    pairs_15 = 0
    pairs_30 = 0
    same_15 = 0
    same_30 = 0
    diff_15 = 0
    diff_30 = 0

    for i in range(n - 1):
        xx1 = np.maximum(x1[i], x1[i + 1 :])
        yy1 = np.maximum(y1[i], y1[i + 1 :])
        xx2 = np.minimum(x2[i], x2[i + 1 :])
        yy2 = np.minimum(y2[i], y2[i + 1 :])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[i + 1 :] - inter
        ious = np.where(union > 0.0, inter / union, 0.0)

        m15 = ious >= 0.15
        m30 = ious >= 0.30
        c15 = int(np.sum(m15))
        c30 = int(np.sum(m30))
        pairs_15 += c15
        pairs_30 += c30

        if clss is not None:
            same_mask = clss[i + 1 :] == clss[i]
            s15 = int(np.sum(m15 & same_mask))
            s30 = int(np.sum(m30 & same_mask))
            same_15 += s15
            same_30 += s30
            diff_15 += c15 - s15
            diff_30 += c30 - s30

    return {
        "pairs_iou15": pairs_15,
        "pairs_iou30": pairs_30,
        "same_cls_iou15": same_15,
        "same_cls_iou30": same_30,
        "diff_cls_iou15": diff_15,
        "diff_cls_iou30": diff_30,
    }


def compute_flicker_stats(track_class_history: dict[int, list[int]]) -> dict[str, Any]:
    """En az 2 karesi olan track_id'ler için ardışık sınıf geçişi ve iz bazlı titreme oranlarını hesaplar."""
    multi_frame_tracks = 0
    flickering_tracks = 0
    total_transitions = 0
    class_switches = 0

    for classes in track_class_history.values():
        if len(classes) < 2:
            continue
        multi_frame_tracks += 1
        switches_in_track = sum(
            1 for idx in range(1, len(classes)) if classes[idx] != classes[idx - 1]
        )
        total_transitions += len(classes) - 1
        class_switches += switches_in_track
        if switches_in_track > 0:
            flickering_tracks += 1

    transition_flicker_pct = (
        (class_switches / total_transitions) * 100.0 if total_transitions > 0 else 0.0
    )
    track_flicker_pct = (
        (flickering_tracks / multi_frame_tracks) * 100.0 if multi_frame_tracks > 0 else 0.0
    )

    return {
        "multi_frame_tracks": multi_frame_tracks,
        "flickering_tracks": flickering_tracks,
        "total_transitions": total_transitions,
        "class_switches": class_switches,
        "class_flicker_pct": round(transition_flicker_pct, 2),
        "flicker_tracks_pct": round(track_flicker_pct, 2),
    }


def warmup_model(
    model: YOLO,
    imgsz: int,
    device: str,
    use_half: bool,
    tracker: str = "bytetrack.yaml",
    conf: float = 0.20,
    iou: float = 0.70,
    extra_track_kwargs: dict[str, Any] | None = None,
) -> float:
    """CUDA derleme gecikmesinin FPS'i bozmaması için 1 kısa warm-up çıkarımı yapar."""
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    kwargs: dict[str, Any] = {
        "source": dummy,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "classes": VEHICLE_CLASSES,
        "tracker": tracker,
        "persist": True,
        "device": device,
        "verbose": False,
        **_build_precision_kwargs(use_half),
    }
    if extra_track_kwargs:
        kwargs.update(extra_track_kwargs)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.track(**kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t0) * 1000.0
    return round(warmup_ms, 2)


def run_single_video_benchmark(
    model: YOLO,
    video_path: Path,
    preprocess_cfg: dict[str, Any],
    imgsz: int,
    device: str,
    use_half: bool,
    tracker: str = "bytetrack.yaml",
    conf: float = 0.20,
    iou: float = 0.70,
    extra_track_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tek bir video üzerinde Katman 0 + model.track çalıştırır ve tüm metrikleri toplar."""
    reset_tracker_state(model)
    reset_cuda_memory(device)

    dup_thresh = float(preprocess_cfg["duplicate_diff_thresh"])
    diff_resize_w = int(preprocess_cfg["diff_resize_width"])

    total_clean_frames = 0
    total_detections = 0
    conf_sum = 0.0
    overlap_pairs_iou15 = 0
    overlap_pairs_iou30 = 0
    same_cls_pairs_iou15 = 0
    same_cls_pairs_iou30 = 0
    diff_cls_pairs_iou15 = 0
    diff_cls_pairs_iou30 = 0
    overlap_frames_iou15 = 0
    overlap_frames_iou30 = 0
    track_class_history: dict[int, list[int]] = {}
    class_counts: dict[str, int] = {name: 0 for name in COCO_VEHICLE_NAMES.values()}
    active_end2end_state: bool | None = None

    infer_time_sec = 0.0
    track_kwargs: dict[str, Any] = {
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "classes": VEHICLE_CLASSES,
        "tracker": tracker,
        "persist": True,
        "device": device,
        "verbose": False,
        **_build_precision_kwargs(use_half),
    }
    if extra_track_kwargs:
        track_kwargs.update(extra_track_kwargs)

    if device == "cuda":
        torch.cuda.synchronize()
    t_e2e_start = time.perf_counter()

    for idx_in_clean, (_frame_idx, _timestamp_sec, _dt, frame) in enumerate(
        iter_clean_frames(
            video_path,
            duplicate_diff_thresh=dup_thresh,
            diff_resize_width=diff_resize_w,
        )
    ):
        total_clean_frames += 1

        if device == "cuda":
            torch.cuda.synchronize()
        t_infer_0 = time.perf_counter()

        results = model.track(source=frame, **track_kwargs)

        if device == "cuda":
            torch.cuda.synchronize()
        infer_time_sec += time.perf_counter() - t_infer_0

        if idx_in_clean == 0 and getattr(model, "predictor", None) is not None:
            active_end2end_state = bool(getattr(model.predictor.model, "end2end", False))

        if not results:
            continue
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            continue

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        ids = (
            boxes.id.detach().cpu().numpy().astype(int)
            if boxes.id is not None
            else None
        )

        n_det = int(len(confs))
        total_detections += n_det
        conf_sum += float(np.sum(confs))

        for c_id in clss:
            c_name = COCO_VEHICLE_NAMES.get(int(c_id), str(c_id))
            class_counts[c_name] = class_counts.get(c_name, 0) + 1

        if ids is not None:
            for tid, c_id in zip(ids, clss):
                track_class_history.setdefault(int(tid), []).append(int(c_id))

        ov = compute_pairwise_overlap_counts(xyxy, clss)
        p15 = ov["pairs_iou15"]
        p30 = ov["pairs_iou30"]
        overlap_pairs_iou15 += p15
        overlap_pairs_iou30 += p30
        same_cls_pairs_iou15 += ov["same_cls_iou15"]
        same_cls_pairs_iou30 += ov["same_cls_iou30"]
        diff_cls_pairs_iou15 += ov["diff_cls_iou15"]
        diff_cls_pairs_iou30 += ov["diff_cls_iou30"]
        if p15 > 0:
            overlap_frames_iou15 += 1
        if p30 > 0:
            overlap_frames_iou30 += 1

    if device == "cuda":
        torch.cuda.synchronize()
    e2e_time_sec = time.perf_counter() - t_e2e_start

    peak_vram_alloc_mb = (
        torch.cuda.max_memory_allocated(0) / (1024**2) if device == "cuda" else 0.0
    )
    peak_vram_reserved_mb = (
        torch.cuda.max_memory_reserved(0) / (1024**2) if device == "cuda" else 0.0
    )

    infer_fps = total_clean_frames / infer_time_sec if infer_time_sec > 0 else 0.0
    e2e_fps = total_clean_frames / e2e_time_sec if e2e_time_sec > 0 else 0.0
    det_per_frame = total_detections / total_clean_frames if total_clean_frames > 0 else 0.0
    mean_conf = conf_sum / total_detections if total_detections > 0 else 0.0
    unique_track_ids = len(track_class_history)
    flicker = compute_flicker_stats(track_class_history)

    return {
        "video": video_path.name,
        "active_end2end": active_end2end_state,
        "total_clean_frames": total_clean_frames,
        "infer_time_sec": round(infer_time_sec, 3),
        "e2e_time_sec": round(e2e_time_sec, 3),
        "infer_fps": round(infer_fps, 2),
        "e2e_fps": round(e2e_fps, 2),
        "peak_vram_alloc_mb": round(peak_vram_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
        "total_detections": total_detections,
        "conf_sum": conf_sum,
        "det_per_frame": round(det_per_frame, 3),
        "mean_conf": round(mean_conf, 4),
        "unique_track_ids": unique_track_ids,
        "multi_frame_tracks": flicker["multi_frame_tracks"],
        "flickering_tracks": flicker["flickering_tracks"],
        "total_transitions": flicker["total_transitions"],
        "class_switches": flicker["class_switches"],
        "class_flicker_pct": flicker["class_flicker_pct"],
        "flicker_tracks_pct": flicker["flicker_tracks_pct"],
        "overlap_pairs_iou15": overlap_pairs_iou15,
        "overlap_pairs_iou30": overlap_pairs_iou30,
        "same_cls_pairs_iou15": same_cls_pairs_iou15,
        "same_cls_pairs_iou30": same_cls_pairs_iou30,
        "diff_cls_pairs_iou15": diff_cls_pairs_iou15,
        "diff_cls_pairs_iou30": diff_cls_pairs_iou30,
        "overlap_frames_iou15": overlap_frames_iou15,
        "overlap_frames_iou30": overlap_frames_iou30,
        "class_counts": class_counts,
    }


def summarize_config_results(
    model_name: str,
    imgsz: int,
    warmup_ms: float,
    video_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """6 dev videosunun sonuçlarını tek bir konfigürasyon özeti halinde birleştirir."""
    total_clean_frames = sum(v["total_clean_frames"] for v in video_results)
    total_infer_sec = sum(v["infer_time_sec"] for v in video_results)
    total_e2e_sec = sum(v["e2e_time_sec"] for v in video_results)
    total_detections = sum(v["total_detections"] for v in video_results)
    total_conf_sum = sum(v["conf_sum"] for v in video_results)

    peak_vram_alloc_mb = max((v["peak_vram_alloc_mb"] for v in video_results), default=0.0)
    peak_vram_reserved_mb = max((v["peak_vram_reserved_mb"] for v in video_results), default=0.0)

    total_unique_track_ids = sum(v["unique_track_ids"] for v in video_results)
    total_multi_frame_tracks = sum(v["multi_frame_tracks"] for v in video_results)
    total_flickering_tracks = sum(v["flickering_tracks"] for v in video_results)
    total_transitions = sum(v["total_transitions"] for v in video_results)
    total_class_switches = sum(v["class_switches"] for v in video_results)

    class_flicker_pct = (
        (total_class_switches / total_transitions) * 100.0 if total_transitions > 0 else 0.0
    )
    flicker_tracks_pct = (
        (total_flickering_tracks / total_multi_frame_tracks) * 100.0
        if total_multi_frame_tracks > 0
        else 0.0
    )

    total_overlap_iou15 = sum(v["overlap_pairs_iou15"] for v in video_results)
    total_overlap_iou30 = sum(v["overlap_pairs_iou30"] for v in video_results)
    total_same_cls_iou15 = sum(v["same_cls_pairs_iou15"] for v in video_results)
    total_same_cls_iou30 = sum(v["same_cls_pairs_iou30"] for v in video_results)

    dev02_03_iou15 = sum(
        v["overlap_pairs_iou15"]
        for v in video_results
        if v["video"] in OVERLAP_TARGET_VIDEOS
    )
    dev02_03_iou30 = sum(
        v["overlap_pairs_iou30"]
        for v in video_results
        if v["video"] in OVERLAP_TARGET_VIDEOS
    )
    dev02_03_same_cls_iou15 = sum(
        v["same_cls_pairs_iou15"]
        for v in video_results
        if v["video"] in OVERLAP_TARGET_VIDEOS
    )
    dev02_03_same_cls_iou30 = sum(
        v["same_cls_pairs_iou30"]
        for v in video_results
        if v["video"] in OVERLAP_TARGET_VIDEOS
    )

    dev06_det_per_frame = next(
        (v["det_per_frame"] for v in video_results if v["video"] == "dev_06_dark.mp4"),
        0.0,
    )

    agg_class_counts: dict[str, int] = {name: 0 for name in COCO_VEHICLE_NAMES.values()}
    for v in video_results:
        for k, cnt in v["class_counts"].items():
            agg_class_counts[k] = agg_class_counts.get(k, 0) + cnt

    return {
        "config_id": f"{model_name} @ {imgsz}",
        "model_name": model_name,
        "imgsz": imgsz,
        "warmup_ms": warmup_ms,
        "total_clean_frames": total_clean_frames,
        "total_infer_sec": round(total_infer_sec, 3),
        "total_e2e_sec": round(total_e2e_sec, 3),
        "infer_fps": round(total_clean_frames / total_infer_sec, 2) if total_infer_sec > 0 else 0.0,
        "e2e_fps": round(total_clean_frames / total_e2e_sec, 2) if total_e2e_sec > 0 else 0.0,
        "peak_vram_alloc_mb": round(peak_vram_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
        "total_detections": total_detections,
        "det_per_frame": round(total_detections / total_clean_frames, 3)
        if total_clean_frames > 0
        else 0.0,
        "dev_06_dark_det_per_frame": dev06_det_per_frame,
        "mean_conf": round(total_conf_sum / total_detections, 4) if total_detections > 0 else 0.0,
        "unique_track_ids": total_unique_track_ids,
        "multi_frame_tracks": total_multi_frame_tracks,
        "flickering_tracks": total_flickering_tracks,
        "total_transitions": total_transitions,
        "class_switches": total_class_switches,
        "class_flicker_pct": round(class_flicker_pct, 2),
        "flicker_tracks_pct": round(flicker_tracks_pct, 2),
        "total_overlap_pairs_iou15": total_overlap_iou15,
        "total_overlap_pairs_iou30": total_overlap_iou30,
        "total_same_cls_pairs_iou15": total_same_cls_iou15,
        "total_same_cls_pairs_iou30": total_same_cls_iou30,
        "dev02_03_overlap_pairs_iou15": dev02_03_iou15,
        "dev02_03_overlap_pairs_iou30": dev02_03_iou30,
        "dev02_03_same_cls_pairs_iou15": dev02_03_same_cls_iou15,
        "dev02_03_same_cls_pairs_iou30": dev02_03_same_cls_iou30,
        "class_counts": agg_class_counts,
        "per_video": video_results,
    }


def inspect_yolo26_end2end_capabilities(model: YOLO) -> dict[str, Any]:
    """Kurulu Ultralytics sürümünde YOLO26'nın end2end (NMS-free) mimari özelliklerini tespit eder."""
    nn_model = getattr(model, "model", None)
    model_end2end = getattr(nn_model, "end2end", None)

    head_module = None
    head_type = None
    head_end2end = None
    has_one2many_cv2 = None
    has_one2one_cv2 = None
    if nn_model is not None and hasattr(nn_model, "model") and len(nn_model.model) > 0:
        head_module = nn_model.model[-1]
        head_type = type(head_module).__name__
        head_end2end = getattr(head_module, "end2end", None)
        has_one2many_cv2 = hasattr(head_module, "cv2") and getattr(head_module, "cv2") is not None
        has_one2one_cv2 = (
            hasattr(head_module, "one2one_cv2")
            and getattr(head_module, "one2one_cv2") is not None
        )

    end2end_in_default_cfg = "end2end" in DEFAULT_CFG_DICT
    nms_default_val = DEFAULT_CFG_DICT.get("nms", "MISSING")
    nms_keys_in_default_cfg = [
        k
        for k in ("iou", "conf", "agnostic_nms", "max_det", "end2end", "nms")
        if k in DEFAULT_CFG_DICT
    ]

    return {
        "ultralytics_version": ultralytics.__version__,
        "nn_model_class": type(nn_model).__name__ if nn_model is not None else None,
        "unfused_model_end2end_attr": model_end2end,
        "head_class": head_type,
        "unfused_head_end2end_attr": head_end2end,
        "head_has_one2many_branch": has_one2many_cv2,
        "head_has_one2one_branch": has_one2one_cv2,
        "end2end_in_default_cfg": end2end_in_default_cfg,
        "default_cfg_nms_value": nms_default_val,
        "predictor_setup_rule": (
            "BasePredictor.setup_model -> AutoBackend(..., end2end=self.args.nms is False). "
            "Varsayılan nms=None iken end2end=False (one2many + harici NMS) çalışır; "
            "nms=False (veya deprecated end2end=True) verildiğinde end2end=True (one2one NMS-free head) aktifleşir."
        ),
        "supported_cfg_keys": nms_keys_in_default_cfg,
    }


def run_part_b_overlap_analysis(
    dev_dir: Path,
    preprocess_cfg: dict[str, Any],
    device: str,
    use_half: bool,
    imgsz: int = 960,
) -> dict[str, Any]:
    """Bölüm B: dev_02_collision ve dev_03_nearmiss üzerinde YOLO26 end2end / NMS / IoU kontrolü."""
    print("\n" + "=" * 95)
    print("BÖLÜM B — YOLO26 END-TO-END / NMS ÖRTÜŞME KONTROLÜ (dev_02_collision & dev_03_nearmiss)")
    print("=" * 95)

    target_paths = [dev_dir / name for name in OVERLAP_TARGET_VIDEOS]
    probe_model = YOLO(str(PROJECT_ROOT / "yolo26s.pt"))
    cap_info = inspect_yolo26_end2end_capabilities(probe_model)
    print(f"[YOLO26 Mimari Tespiti] {json.dumps(cap_info, ensure_ascii=False, indent=2)}")
    del probe_model
    reset_cuda_memory(device)

    # Ultralytics 8.4.216 mimari davranışına göre 6 karşılaştırma modu:
    # 1) Varsayılan mod: nms=None -> end2end=False (one2many + harici NMS, iou=0.70)
    # 2) Gevşek NMS: nms=None -> end2end=False (one2many + harici NMS, iou=0.85)
    # 3) Sıkı NMS: nms=None -> end2end=False (one2many + harici NMS, iou=0.50)
    # 4) Agnostic NMS: nms=None -> end2end=False (one2many + harici NMS, iou=0.70, agnostic_nms=True)
    # 5) Gerçek End-to-End (NMS-Free): nms=False -> end2end=True (one2one head, iou=0.70)
    # 6) Gerçek End-to-End (NMS-Free, iou=0.85): nms=False -> end2end=True (iou'nun etkisizliğini doğrular)
    # 7) Gerçek End-to-End + Agnostic Top-K: nms=False -> end2end=True (one2one head, agnostic_nms=True)
    modes: list[dict[str, Any]] = [
        {
            "mode_id": "default_nms_None_e2e_False_iou_0.70",
            "label": "Varsayılan (nms=None -> end2end=False, iou=0.70)",
            "iou": 0.70,
            "extra_kwargs": {},
        },
        {
            "mode_id": "nms_None_e2e_False_iou_0.85",
            "label": "Harici Gevşek NMS (nms=None -> end2end=False, iou=0.85)",
            "iou": 0.85,
            "extra_kwargs": {},
        },
        {
            "mode_id": "nms_None_e2e_False_iou_0.50",
            "label": "Harici Sıkı NMS (nms=None -> end2end=False, iou=0.50)",
            "iou": 0.50,
            "extra_kwargs": {},
        },
        {
            "mode_id": "nms_None_e2e_False_iou_0.70_agnostic",
            "label": "Harici Agnostic NMS (nms=None -> end2end=False, iou=0.70, agnostic=True)",
            "iou": 0.70,
            "extra_kwargs": {"agnostic_nms": True},
        },
        {
            "mode_id": "nms_False_e2e_True_iou_0.70",
            "label": "End-to-End NMS-Free (nms=False -> end2end=True, iou=0.70)",
            "iou": 0.70,
            "extra_kwargs": {"nms": False},
        },
        {
            "mode_id": "nms_False_e2e_True_iou_0.85",
            "label": "End-to-End NMS-Free (nms=False -> end2end=True, iou=0.85)",
            "iou": 0.85,
            "extra_kwargs": {"nms": False},
        },
        {
            "mode_id": "nms_False_e2e_True_agnostic",
            "label": "End-to-End NMS-Free + Agnostic Top-K (nms=False, agnostic=True)",
            "iou": 0.70,
            "extra_kwargs": {"nms": False, "agnostic_nms": True},
        },
    ]

    comparisons: list[dict[str, Any]] = []

    for model_name in ("yolo26s.pt", "yolo26m.pt"):
        for mode in modes:
            print(
                f"\n[Bölüm B] Çalıştırılıyor: {model_name} @ imgsz={imgsz} | {mode['label']}"
            )
            model = YOLO(str(PROJECT_ROOT / model_name))
            try:
                warmup_model(
                    model=model,
                    imgsz=imgsz,
                    device=device,
                    use_half=use_half,
                    iou=mode["iou"],
                    extra_track_kwargs=mode["extra_kwargs"],
                )

                per_video_res: list[dict[str, Any]] = []
                for vp in target_paths:
                    vres = run_single_video_benchmark(
                        model=model,
                        video_path=vp,
                        preprocess_cfg=preprocess_cfg,
                        imgsz=imgsz,
                        device=device,
                        use_half=use_half,
                        iou=mode["iou"],
                        extra_track_kwargs=mode["extra_kwargs"],
                    )
                    per_video_res.append(vres)
                    print(
                        f"  -> {vp.name:<22} | e2e={str(vres['active_end2end']):<5} | "
                        f"det/frame={vres['det_per_frame']:.3f} | "
                        f"mean_conf={vres['mean_conf']:.4f} | "
                        f"iou15={vres['overlap_pairs_iou15']:>3d} (same={vres['same_cls_pairs_iou15']:>2d}) | "
                        f"iou30={vres['overlap_pairs_iou30']:>3d} (same={vres['same_cls_pairs_iou30']:>2d}) | "
                        f"tracks={vres['unique_track_ids']:>3d} | "
                        f"flicker={vres['class_flicker_pct']:.2f}%"
                    )

                tot_frames = sum(v["total_clean_frames"] for v in per_video_res)
                tot_dets = sum(v["total_detections"] for v in per_video_res)
                tot_conf = sum(v["conf_sum"] for v in per_video_res)
                tot_iou15 = sum(v["overlap_pairs_iou15"] for v in per_video_res)
                tot_iou30 = sum(v["overlap_pairs_iou30"] for v in per_video_res)
                tot_same15 = sum(v["same_cls_pairs_iou15"] for v in per_video_res)
                tot_same30 = sum(v["same_cls_pairs_iou30"] for v in per_video_res)

                comparisons.append(
                    {
                        "model_name": model_name,
                        "imgsz": imgsz,
                        "mode_id": mode["mode_id"],
                        "label": mode["label"],
                        "supported": True,
                        "active_end2end": per_video_res[0]["active_end2end"] if per_video_res else None,
                        "error": None,
                        "total_clean_frames": tot_frames,
                        "total_detections": tot_dets,
                        "det_per_frame": round(tot_dets / tot_frames, 3) if tot_frames > 0 else 0.0,
                        "mean_conf": round(tot_conf / tot_dets, 4) if tot_dets > 0 else 0.0,
                        "overlap_pairs_iou15": tot_iou15,
                        "overlap_pairs_iou30": tot_iou30,
                        "same_cls_pairs_iou15": tot_same15,
                        "same_cls_pairs_iou30": tot_same30,
                        "per_video": {v["video"]: v for v in per_video_res},
                    }
                )
            except Exception as exc:
                print(f"  [BİLGİ] {mode['label']} desteklenmiyor veya hata verdi: {exc}")
                comparisons.append(
                    {
                        "model_name": model_name,
                        "imgsz": imgsz,
                        "mode_id": mode["mode_id"],
                        "label": mode["label"],
                        "supported": False,
                        "error": str(exc),
                    }
                )
            finally:
                del model
                reset_cuda_memory(device)

    return {
        "capabilities": cap_info,
        "comparisons": comparisons,
    }


def print_summary_tables(
    hw_info: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    part_a_summaries: list[dict[str, Any]],
    part_b_results: dict[str, Any],
) -> None:
    """Bölüm A ve Bölüm B sonuçlarını konsola okunaklı özet tablolar olarak basar."""
    print("\n" + "=" * 120)
    print("ÖZET TABLO 1: AŞAMA 2A — 4 ANA DEDEKTÖR KONFİGÜRASYONU (data/dev/ — 6 Video)")
    print(
        f"Donanım: {hw_info['gpu_name']} ({hw_info['total_vram_mb']} MB) | "
        f"Cihaz: {hw_info['resolved_device']} (half={hw_info['half']}) | "
        f"Katman 0: duplicate_diff_thresh={preprocess_cfg['duplicate_diff_thresh']}"
    )
    print("=" * 120)
    header = (
        f"{'Konfigürasyon':<18} {'InferFPS':>8} {'E2E_FPS':>8} "
        f"{'Alloc(MB)':>10} {'Resrv(MB)':>10} {'Det/Frm':>8} {'DarkDet/F':>9} "
        f"{'MeanConf':>8} {'Tracks':>6} {'Flckr(%)':>9} {'TrkFlk(%)':>9} "
        f"{'d02+03_15':>9} {'d02+03_30':>9}"
    )
    print(header)
    print("-" * len(header))
    for s in part_a_summaries:
        print(
            f"{s['config_id']:<18} {s['infer_fps']:>8.2f} {s['e2e_fps']:>8.2f} "
            f"{s['peak_vram_alloc_mb']:>10.2f} {s['peak_vram_reserved_mb']:>10.2f} "
            f"{s['det_per_frame']:>8.3f} {s['dev_06_dark_det_per_frame']:>9.3f} "
            f"{s['mean_conf']:>8.4f} {s['unique_track_ids']:>6d} "
            f"{s['class_flicker_pct']:>8.2f}% {s['flicker_tracks_pct']:>8.2f}% "
            f"{s['dev02_03_overlap_pairs_iou15']:>9d} {s['dev02_03_overlap_pairs_iou30']:>9d}"
        )
    print("=" * 120)

    print("\nÖZET TABLO 2: BÖLÜM B — YOLO26 END-TO-END / NMS ÖRTÜŞME ANALİZİ (dev_02 & dev_03)")
    print("-" * 120)
    for comp in part_b_results["comparisons"]:
        if not comp.get("supported"):
            print(
                f"{comp['model_name']} | {comp['label']:<58} -> DESTEKLENMİYOR: {comp['error']}"
            )
            continue
        v02 = comp["per_video"]["dev_02_collision.mp4"]
        v03 = comp["per_video"]["dev_03_nearmiss.mp4"]
        print(
            f"{comp['model_name']} @ {comp['imgsz']} | {comp['label']:<58} | "
            f"e2e={str(comp['active_end2end']):<5} | "
            f"dev_02: det/f={v02['det_per_frame']:.3f}, iou15={v02['overlap_pairs_iou15']:>3d}(s:{v02['same_cls_pairs_iou15']:>2d}), iou30={v02['overlap_pairs_iou30']:>3d} | "
            f"dev_03: det/f={v03['det_per_frame']:.3f}, iou15={v03['overlap_pairs_iou15']:>3d}(s:{v03['same_cls_pairs_iou15']:>2d}), iou30={v03['overlap_pairs_iou30']:>3d} | "
            f"TOPLAM: iou15={comp['overlap_pairs_iou15']:>3d}(s:{comp['same_cls_pairs_iou15']:>2d}), iou30={comp['overlap_pairs_iou30']:>3d}"
        )
    print("=" * 120)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI argümanlarını ayrıştırır."""
    parser = argparse.ArgumentParser(
        description="SWE 417 Project-9 — Faz 2 / Aşama 2A Dedektör Kıyaslama Deneyi"
    )
    parser.add_argument(
        "--dev-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "dev"),
        help="Geliştirme videoları klasörü (YALNIZCA data/dev kullanılır)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Merkezi YAML konfigürasyon dosyası",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Çalıştırma cihazı politikası (varsayılan: auto)",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Sonuçların kaydedileceği opsiyonel JSON dosya yolu",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Aşama 2A deney akışını başlatır."""
    args = parse_args(argv)
    dev_dir = Path(args.dev_dir).resolve()

    # Data leakage güvenlik kilidi: test_25 dizinine erişimi kesin olarak reddet
    if "test_25" in str(dev_dir).lower():
        raise RuntimeError(
            "VERİ SIZINTISI (DATA LEAKAGE) İHLALİ: Faz 2 deneyleri test_25 üzerinde çalıştırılamaz!"
        )
    if not dev_dir.is_dir():
        raise RuntimeError(f"Geliştirme video klasörü bulunamadı: {dev_dir}")

    dev_videos = sorted(
        p for p in dev_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if len(dev_videos) != 6:
        print(
            f"[UYARI] data/dev altında 6 video bekleniyordu, {len(dev_videos)} adet bulundu.",
            file=sys.stderr,
        )

    preprocess_cfg = load_preprocess_config(args.config)
    device, use_half, hw_info = resolve_device(args.device)

    print("=" * 95)
    print("SWE 417 PROJECT-9 — FAZ 2 / AŞAMA 2A: DEDEKTÖR KIYASLAMASI (YOLO26s vs YOLO26m)")
    print("=" * 95)
    print(f"Proje Kök Dizini : {PROJECT_ROOT}")
    print(f"Veri Kümesi      : {dev_dir} ({len(dev_videos)} video)")
    print(
        f"Donanım / Cihaz  : {hw_info['gpu_name']} ({hw_info['total_vram_mb']} MB VRAM) -> "
        f"{device} (half={use_half})"
    )
    print(
        f"Sürümler         : Python {hw_info['python_version']} | PyTorch {hw_info['torch_version']} | "
        f"Ultralytics {hw_info['ultralytics_version']} | OpenCV {hw_info['opencv_version']}"
    )
    print(
        f"Katman 0 Ayarı   : duplicate_diff_thresh={preprocess_cfg['duplicate_diff_thresh']} | "
        f"diff_resize_width={preprocess_cfg['diff_resize_width']}"
    )
    print(
        f"Sabit Dedektör   : tracker='bytetrack.yaml' | conf=0.20 | iou=0.70 | "
        f"classes={VEHICLE_CLASSES} | persist=True"
    )

    part_a_summaries: list[dict[str, Any]] = []

    for model_name, imgsz in MAIN_CONFIGS:
        print("\n" + "-" * 95)
        print(f"[Bölüm A] Konfigürasyon Başlatılıyor: {model_name} @ imgsz={imgsz}")
        print("-" * 95)

        reset_cuda_memory(device)
        model_path = PROJECT_ROOT / model_name
        model = YOLO(str(model_path))

        warmup_ms = warmup_model(
            model=model,
            imgsz=imgsz,
            device=device,
            use_half=use_half,
        )
        print(f"  [Warm-up] 1 kare ({imgsz}x{imgsz}) tamamlandı: {warmup_ms:.2f} ms")

        video_results: list[dict[str, Any]] = []
        for vp in dev_videos:
            vres = run_single_video_benchmark(
                model=model,
                video_path=vp,
                preprocess_cfg=preprocess_cfg,
                imgsz=imgsz,
                device=device,
                use_half=use_half,
            )
            video_results.append(vres)
            print(
                f"  -> {vres['video']:<22} | frames={vres['total_clean_frames']:>4d} | "
                f"infer_fps={vres['infer_fps']:>6.2f} | e2e_fps={vres['e2e_fps']:>6.2f} | "
                f"alloc={vres['peak_vram_alloc_mb']:>6.1f}MB | resrv={vres['peak_vram_reserved_mb']:>6.1f}MB | "
                f"det/f={vres['det_per_frame']:>5.3f} | conf={vres['mean_conf']:>6.4f} | "
                f"tracks={vres['unique_track_ids']:>3d} | flckr={vres['class_flicker_pct']:>5.2f}% | "
                f"iou15={vres['overlap_pairs_iou15']:>3d}(s:{vres['same_cls_pairs_iou15']:>2d}) | "
                f"iou30={vres['overlap_pairs_iou30']:>3d}(s:{vres['same_cls_pairs_iou30']:>2d})"
            )

        summary = summarize_config_results(
            model_name=model_name,
            imgsz=imgsz,
            warmup_ms=warmup_ms,
            video_results=video_results,
        )
        part_a_summaries.append(summary)

        del model
        reset_cuda_memory(device)

    part_b_results = run_part_b_overlap_analysis(
        dev_dir=dev_dir,
        preprocess_cfg=preprocess_cfg,
        device=device,
        use_half=use_half,
        imgsz=960,
    )

    print_summary_tables(
        hw_info=hw_info,
        preprocess_cfg=preprocess_cfg,
        part_a_summaries=part_a_summaries,
        part_b_results=part_b_results,
    )

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware_and_env": hw_info,
            "preprocess_config": preprocess_cfg,
            "detector_fixed_params": {
                "tracker": "bytetrack.yaml",
                "conf": 0.20,
                "iou": 0.70,
                "classes": VEHICLE_CLASSES,
                "persist": True,
                "verbose": False,
            },
            "part_a_summaries": part_a_summaries,
            "part_b_results": part_b_results,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n[JSON Kaydedildi] {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
