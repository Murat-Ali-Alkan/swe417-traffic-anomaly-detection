"""SWE 417 Project-9 — Faz 2 / Aşama 2B: Ultralytics Tracker Kıyaslama Deneyi.

Bu deney betiği yalnızca `data/dev/` (6 video) üzerinde çalışır (`data/test_25/`
klasörüne kesinlikle dokunmaz), tüm YOLO ve Katman 0 ayarlarını doğrudan
`configs/default.yaml` dosyasından okur ve videoları Katman 0
(`src.preprocess.iter_clean_frames`) üzerinden işler.

Deney 3 bölümden oluşur:
1. Bölüm A — Geniş Tracker Taraması (Varsayılan YAML + agnostic_nms=False):
   - Kurulu Ultralytics paketinde desteklenen 6 yerleşik tracker adayını
     (`tracktrack.yaml`, `bytetrack.yaml`, `botsort.yaml`, `ocsort.yaml`,
     `deepocsort.yaml`, `fasttrack.yaml`) otomatik keşfeder, gerçek YAML
     parametrelerini loglar ve tüm `data/dev/` videolarında yarıştırır.
   - Ölçülen metrikler: iz parçalanması (benzersiz ID, <10 kare kısa iz %,
     medyan/ortalama iz süresi), süreklilik ve ID-switch vekili (<=8 ve >8 kare
     kopmalar, ardışık kare ışınlanması > 1.5*sqrt(w*h), sınıf titremesi),
     çarpışma/near-miss örtüşme koruması (0.15<=IoU<0.70 vs IoU>=0.70 ayrımı,
     en uzun kesintisiz çift örtüşmesi, örtüşme sonrası her iki ID'nin hayatta
     kalma oranı) ve FPS / Peak VRAM.

2. Bölüm B — Sabit CCTV & Örtüşme Ablasyonları:
   - Bölüm B1 (`agnostic_nms=True`): Bölüm A'da öne çıkan ilk K adayda
     (varsayılan K=3; `--ablation-all` ile hepsinde) cross-class ikiz kutu
     (`car+truck`) temizliğinin takipçi ID'leri ve çarpışma korumasına etkisi.
   - Bölüm B2 (`gmc_method: None`): Varsayılan YAML'ında aktif kamera hareketi
     telafisi (GMC) bulunan tracker'larda sabit CCTV için GMC kapatmanın FPS ve
     gece (`dev_06_dark`) kararlılığına etkisi.

3. Bölüm C — İki Geçişli Görsel Doğrulama (`outputs/tracker_test/`):
   - Ek YOLO çıkarımı yapmadan Bölüm A/B kayıtlarından gerçek çoğunluk oylamalı
     `dominant_class` hesaplar ve `dev_02_collision`, `dev_03_nearmiss`,
     `dev_06_dark` için 1x3 yan yana senkronize karşılaştırma videoları ile
     `dev_02_collision` için 1x2 (`agnostic_nms=False` vs `True`) klibi üretir.

Örnek Çalıştırma (repo kökünden `Proje/Codes/`):
    python experiments/phase2b_tracker_benchmark.py
    python experiments/phase2b_tracker_benchmark.py --trackers bytetrack.yaml tracktrack.yaml ocsort.yaml
    python experiments/phase2b_tracker_benchmark.py --ablation-all --save-tracks-csv
    python experiments/phase2b_tracker_benchmark.py --skip-videos
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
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
from ultralytics.utils.checks import check_yaml
import yaml

# Doğrudan `python experiments/phase2b_tracker_benchmark.py` çalıştırıldığında
# `from src.preprocess import ...` importunun hatasız çalışması için proje kökünü ekle.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    VIDEO_EXTENSIONS,
    inspect_video,
    iter_clean_frames,
    load_preprocess_config,
)

ALL_TRACKER_CANDIDATES: tuple[str, ...] = (
    "tracktrack.yaml",
    "bytetrack.yaml",
    "botsort.yaml",
    "ocsort.yaml",
    "deepocsort.yaml",
    "fasttrack.yaml",
)

COCO_CLASS_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

OVERLAP_TARGET_VIDEOS: tuple[str, ...] = (
    "dev_02_collision.mp4",
    "dev_03_nearmiss.mp4",
)

VISUAL_TARGET_VIDEOS: tuple[str, ...] = (
    "dev_02_collision.mp4",
    "dev_03_nearmiss.mp4",
    "dev_06_dark.mp4",
)

DEFAULT_DETECTOR_CONFIG: dict[str, Any] = {
    "model": "yolo26m.pt",
    "imgsz": 960,
    "conf": 0.20,
    "iou": 0.70,
    "half": True,
    "device": "auto",
    "vehicle_ids": [2, 3, 5, 7],
}

SHORT_TRACK_MIN_FRAMES: int = 10
RECOVERABLE_GAP_MAX_FRAMES: int = 8
JUMP_SCALE_MULTIPLIER: float = 1.5
POST_OVERLAP_SURVIVAL_HORIZON: int = 10
TRAIL_MAX_POINTS: int = 25


# ---------------------------------------------------------------------------
# Konfigürasyon, Donanım ve Tracker Keşif Yardımcıları
# ---------------------------------------------------------------------------


def load_detector_config(config_path: str | Path) -> dict[str, Any]:
    """`configs/default.yaml` içinden `detector:` ve `classes:` ayarlarını okur."""
    cfg = dict(DEFAULT_DETECTOR_CONFIG)
    path = Path(config_path)
    if not path.is_file():
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    det = raw.get("detector")
    if isinstance(det, dict):
        if det.get("model"):
            cfg["model"] = str(det["model"])
        if det.get("imgsz") is not None:
            cfg["imgsz"] = int(det["imgsz"])
        if det.get("conf") is not None:
            cfg["conf"] = float(det["conf"])
        if det.get("iou") is not None:
            cfg["iou"] = float(det["iou"])
        if det.get("half") is not None:
            cfg["half"] = bool(det["half"])
        if det.get("device"):
            cfg["device"] = str(det["device"]).strip().lower()

    cls_block = raw.get("classes")
    if isinstance(cls_block, dict) and cls_block.get("vehicle_ids"):
        cfg["vehicle_ids"] = [int(x) for x in cls_block["vehicle_ids"]]

    return cfg


def resolve_model_source(model_name: str) -> str:
    """Model dosyası proje kökünde varsa tam yolunu, yoksa model adını döndürür."""
    candidate = Path(model_name)
    if candidate.is_file():
        return str(candidate)
    in_root = PROJECT_ROOT / model_name
    if in_root.is_file():
        return str(in_root)
    return model_name


def resolve_device(
    requested: str = "auto",
    config_half: bool = True,
) -> tuple[str, bool, dict[str, Any]]:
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

    use_half = bool(config_half and device == "cuda")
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


def _get_ultralytics_tracker_map() -> dict[str, Any]:
    """Kurulu Ultralytics içindeki `TRACKER_MAP` sözlüğünü güvenli şekilde okur."""
    try:
        from ultralytics.trackers import track as track_mod

        tmap = getattr(track_mod, "TRACKER_MAP", None)
        if isinstance(tmap, dict):
            return tmap
    except Exception:
        pass
    return {}


def _is_active_gmc(gmc_value: Any) -> bool:
    """YAML içindeki `gmc_method` değerinin aktif bir kamera telafisi olup olmadığını belirler."""
    if gmc_value is None:
        return False
    val = str(gmc_value).strip().lower()
    return val not in ("", "none", "null", "false")


def _normalize_tracker_spec(name: str) -> str:
    """Kullanıcıdan gelen kısa tracker adını (`ocsort` -> `ocsort.yaml`) normalize eder."""
    cleaned = name.strip()
    if cleaned.endswith(".yaml") or cleaned.endswith(".yml"):
        return cleaned
    return f"{cleaned}.yaml"


def discover_trackers(
    requested_names: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Kurulu Ultralytics paketinde mevcut tracker YAML'larını ve parametrelerini keşfeder."""
    trackers_dir = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers"
    tracker_map = _get_ultralytics_tracker_map()
    supported_types = sorted(tracker_map.keys()) if tracker_map else []

    candidates = (
        [_normalize_tracker_spec(n) for n in requested_names]
        if requested_names
        else list(ALL_TRACKER_CANDIDATES)
    )

    available: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []

    for cfg_name in candidates:
        resolved_path: Path | None = None
        direct_path = Path(cfg_name)
        if direct_path.is_file():
            resolved_path = direct_path.resolve()
        elif (trackers_dir / cfg_name).is_file():
            resolved_path = (trackers_dir / cfg_name).resolve()
        else:
            try:
                checked = Path(check_yaml(cfg_name))
                if checked.is_file():
                    resolved_path = checked.resolve()
            except Exception:
                resolved_path = None

        if resolved_path is None:
            unavailable.append(
                {
                    "tracker_yaml": cfg_name,
                    "reason": "YAML dosyası kurulu Ultralytics paketinde bulunamadı",
                }
            )
            continue

        try:
            with resolved_path.open("r", encoding="utf-8") as f:
                yaml_cfg = yaml.safe_load(f) or {}
        except Exception as exc:
            unavailable.append(
                {
                    "tracker_yaml": cfg_name,
                    "reason": f"YAML okuma hatası: {exc}",
                }
            )
            continue

        tracker_type = str(yaml_cfg.get("tracker_type", "")).strip()
        if supported_types and tracker_type not in tracker_map:
            unavailable.append(
                {
                    "tracker_yaml": cfg_name,
                    "tracker_type": tracker_type,
                    "reason": (
                        f"tracker_type='{tracker_type}' kurulu TRACKER_MAP "
                        f"({supported_types}) içinde yok"
                    ),
                }
            )
            continue

        short_name = Path(cfg_name).stem
        gmc_method = yaml_cfg.get("gmc_method", None)
        with_reid = bool(yaml_cfg.get("with_reid", False))

        available.append(
            {
                "name": short_name,
                "tracker_yaml": cfg_name,
                "resolved_path": str(resolved_path),
                "tracker_type": tracker_type,
                "has_active_gmc": _is_active_gmc(gmc_method),
                "gmc_method": gmc_method,
                "with_reid": with_reid,
                "reid_model": yaml_cfg.get("model", None),
                "yaml_params": yaml_cfg,
            }
        )

    return available, unavailable, supported_types


def create_no_gmc_yaml(tracker_info: dict[str, Any], tmp_dir: Path) -> Path:
    """Sabit CCTV ablasyonu için `gmc_method: none` ayarlı geçici tracker YAML üretir."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    modified = dict(tracker_info["yaml_params"])
    modified["gmc_method"] = "none"
    out_path = tmp_dir / f"{tracker_info['name']}_nogmc.yaml"
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(modified, f, sort_keys=False, allow_unicode=True)
    return out_path


def create_fair_finalist_yamls(out_dir: Path) -> list[str]:
    """Adil finalist turu için eşikleri eşitlenmiş YAML dosyalarını üretir.

    ByteTrack (`bytetrack.yaml`) referans eşikleri (`high=0.25, low=0.10, new=0.25`,
    sabit CCTV `gmc_method=none`) ile uyumlu olarak:
    - `tracktrack_fair.yaml`: `track_high_thresh=0.25`, `track_low_thresh=0.10`,
      `new_track_thresh=0.25`, `gmc_method="none"`.
    - `ocsort_byte.yaml`: `use_byte=True`.
    """
    base_avail, _base_miss, _ = discover_trackers(
        ["bytetrack.yaml", "tracktrack.yaml", "ocsort.yaml"]
    )
    by_name = {t["name"]: t for t in base_avail}
    fair_dir = out_dir / "_fair_yamls"
    fair_dir.mkdir(parents=True, exist_ok=True)

    specs: list[str] = []
    if "bytetrack" in by_name:
        specs.append("bytetrack.yaml")

    if "tracktrack" in by_name:
        tt_cfg = dict(by_name["tracktrack"]["yaml_params"])
        tt_cfg["track_high_thresh"] = 0.25
        tt_cfg["track_low_thresh"] = 0.1
        tt_cfg["new_track_thresh"] = 0.25
        tt_cfg["gmc_method"] = "none"
        tt_path = fair_dir / "tracktrack_fair.yaml"
        with tt_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(tt_cfg, f, sort_keys=False, allow_unicode=True)
        specs.append(str(tt_path))

    if "ocsort" in by_name:
        oc_cfg = dict(by_name["ocsort"]["yaml_params"])
        oc_cfg["use_byte"] = True
        oc_path = fair_dir / "ocsort_byte.yaml"
        with oc_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(oc_cfg, f, sort_keys=False, allow_unicode=True)
        specs.append(str(oc_path))

    return specs


def reset_tracker_state(model: YOLO) -> None:
    """Video veya tracker geçişinde tüm tracker iç durumunu ve ID sayaçlarını sıfırlar."""
    model.predictor = None

    try:
        from ultralytics.trackers.basetrack import BaseTrack

        if hasattr(BaseTrack, "reset_id"):
            BaseTrack.reset_id()
        elif hasattr(BaseTrack, "_count"):
            BaseTrack._count = 0
    except Exception:
        pass

    # OC-SORT / DeepOCSORT / TrackTrack / FastTrack gibi sınıflar kendi sınıf-seviyesi
    # sayaçlarına (`count` veya `_count`) sahipse onları da güvenli şekilde sıfırla.
    try:
        import ultralytics.trackers as trackers_pkg

        for _attr_name, obj in inspect.getmembers(trackers_pkg):
            if inspect.isclass(obj):
                if hasattr(obj, "reset_id") and callable(obj.reset_id):
                    try:
                        obj.reset_id()
                    except Exception:
                        pass
                if hasattr(obj, "_count") and isinstance(getattr(obj, "_count"), int):
                    try:
                        setattr(obj, "_count", 0)
                    except Exception:
                        pass
                if hasattr(obj, "count") and isinstance(getattr(obj, "count"), int):
                    try:
                        setattr(obj, "count", 0)
                    except Exception:
                        pass
    except Exception:
        pass


def reset_cuda_memory(device: str) -> None:
    """CUDA önbelleğini temizler ve peak VRAM istatistiklerini sıfırlar."""
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)


# ---------------------------------------------------------------------------
# Metrik Hesaplama Fonksiyonları (İki Katmanlı Sınıf, Süreklilik & Örtüşme)
# ---------------------------------------------------------------------------


def compute_dominant_classes(
    track_observations: dict[int, list[dict[str, Any]]],
) -> dict[int, str]:
    """Her `track_id` için çoğunluk oylamasıyla (eşitlikte yüksek toplam `conf`) `dominant_class` belirler."""
    dominant_map: dict[int, str] = {}
    for tid, obs_list in track_observations.items():
        counts: dict[int, int] = {}
        conf_sums: dict[int, float] = {}
        for obs in obs_list:
            c_id = int(obs["raw_cls"])
            counts[c_id] = counts.get(c_id, 0) + 1
            conf_sums[c_id] = conf_sums.get(c_id, 0.0) + float(obs["conf"])

        best_cls_id = max(counts.keys(), key=lambda c: (counts[c], conf_sums[c]))
        dominant_map[tid] = COCO_CLASS_NAMES.get(best_cls_id, str(best_cls_id))
    return dominant_map


def compute_frame_pairwise_overlaps(
    xyxy: np.ndarray,
    clss: np.ndarray,
    ids: np.ndarray,
) -> dict[str, Any]:
    """Aynı karedeki takip edilen kutu çiftleri için bant bazlı IoU istatistikleri hesaplar."""
    n = int(xyxy.shape[0])
    empty: dict[str, Any] = {
        "pairs_iou15_total": 0,
        "pairs_iou15_to_70": 0,
        "pairs_iou70_plus": 0,
        "pairs_iou30_total": 0,
        "same_cls_iou15": 0,
        "diff_cls_iou15": 0,
        "same_cls_iou70_plus": 0,
        "diff_cls_iou70_plus": 0,
        "active_pairs_iou15": [],
        "active_pairs_iou30": [],
        "active_pairs_mid": [],
    }
    if n < 2:
        return empty

    x1 = xyxy[:, 0]
    y1 = xyxy[:, 1]
    x2 = xyxy[:, 2]
    y2 = xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    pairs_15_total = 0
    pairs_15_to_70 = 0
    pairs_70_plus = 0
    pairs_30_total = 0
    same_15 = 0
    diff_15 = 0
    same_70 = 0
    diff_70 = 0
    active_15: list[tuple[int, int]] = []
    active_30: list[tuple[int, int]] = []
    active_mid: list[tuple[int, int]] = []

    for i in range(n - 1):
        tid_i = int(ids[i])
        xx1 = np.maximum(x1[i], x1[i + 1 :])
        yy1 = np.maximum(y1[i], y1[i + 1 :])
        xx2 = np.minimum(x2[i], x2[i + 1 :])
        yy2 = np.minimum(y2[i], y2[i + 1 :])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[i + 1 :] - inter
        ious = np.where(union > 0.0, inter / union, 0.0)

        for offset, iou_val in enumerate(ious):
            if iou_val < 0.15:
                continue
            j = i + 1 + offset
            tid_j = int(ids[j])
            if tid_i == tid_j:
                continue

            pair_key = (tid_i, tid_j) if tid_i < tid_j else (tid_j, tid_i)
            same_cls = int(clss[i]) == int(clss[j])

            pairs_15_total += 1
            active_15.append(pair_key)
            if same_cls:
                same_15 += 1
            else:
                diff_15 += 1

            if iou_val >= 0.30:
                pairs_30_total += 1
                active_30.append(pair_key)

            if iou_val >= 0.70:
                pairs_70_plus += 1
                if same_cls:
                    same_70 += 1
                else:
                    diff_70 += 1
            else:
                pairs_15_to_70 += 1
                active_mid.append(pair_key)

    return {
        "pairs_iou15_total": pairs_15_total,
        "pairs_iou15_to_70": pairs_15_to_70,
        "pairs_iou70_plus": pairs_70_plus,
        "pairs_iou30_total": pairs_30_total,
        "same_cls_iou15": same_15,
        "diff_cls_iou15": diff_15,
        "same_cls_iou70_plus": same_70,
        "diff_cls_iou70_plus": diff_70,
        "active_pairs_iou15": active_15,
        "active_pairs_iou30": active_30,
        "active_pairs_mid": active_mid,
    }


def _longest_consecutive_streak(indices: list[int]) -> tuple[int, int, int]:
    """Sıralı temiz kare indekslerinden en uzun kesintisiz diziyi (uzunluk, baş, son) döndürür."""
    if not indices:
        return 0, -1, -1
    uniq = sorted(set(indices))
    best_len = 1
    best_start = uniq[0]
    best_end = uniq[0]

    curr_len = 1
    curr_start = uniq[0]
    for k in range(1, len(uniq)):
        if uniq[k] == uniq[k - 1] + 1:
            curr_len += 1
            if curr_len > best_len:
                best_len = curr_len
                best_start = curr_start
                best_end = uniq[k]
        else:
            curr_len = 1
            curr_start = uniq[k]
    return best_len, best_start, best_end


def compute_track_metrics(
    track_observations: dict[int, list[dict[str, Any]]],
    pair_frames_iou15: dict[tuple[int, int], list[int]],
    pair_frames_iou30: dict[tuple[int, int], list[int]],
    pair_frames_mid: dict[tuple[int, int], list[int]],
    clean_timestamps: list[float],
) -> dict[str, Any]:
    """Tek bir video için iz parçalanması, süreklilik, ID-switch vekili ve örtüşme metriklerini hesaplar."""
    total_clean_frames = len(clean_timestamps)
    unique_track_ids = len(track_observations)

    lengths: list[int] = []
    durations_sec: list[float] = []
    short_tracks_lt10 = 0
    multi_frame_tracks = 0
    flickering_tracks = 0
    total_transitions = 0
    class_switches = 0

    total_gaps = 0
    short_gaps_le8 = 0
    long_gaps_gt8 = 0
    tracks_with_gaps = 0

    total_consecutive_steps = 0
    consecutive_jump_anomalies = 0
    post_gap_jump_anomalies = 0

    track_last_clean_idx: dict[int, int] = {}

    for tid, obs_list in track_observations.items():
        n_obs = len(obs_list)
        lengths.append(n_obs)
        if n_obs < SHORT_TRACK_MIN_FRAMES:
            short_tracks_lt10 += 1

        dur_sec = float(obs_list[-1]["t"] - obs_list[0]["t"]) if n_obs >= 2 else 0.0
        durations_sec.append(dur_sec)
        track_last_clean_idx[tid] = int(obs_list[-1]["clean_idx"])

        if n_obs < 2:
            continue

        multi_frame_tracks += 1
        switches_in_track = 0
        gaps_in_track = 0

        for k in range(1, n_obs):
            prev = obs_list[k - 1]
            curr = obs_list[k]

            total_transitions += 1
            if curr["raw_cls"] != prev["raw_cls"]:
                switches_in_track += 1

            step_diff = int(curr["clean_idx"]) - int(prev["clean_idx"])
            prev_cx = 0.5 * (prev["x1"] + prev["x2"])
            prev_cy = 0.5 * (prev["y1"] + prev["y2"])
            curr_cx = 0.5 * (curr["x1"] + curr["x2"])
            curr_cy = 0.5 * (curr["y1"] + curr["y2"])

            prev_scale = math.sqrt(
                max(1.0, (prev["x2"] - prev["x1"]) * (prev["y2"] - prev["y1"]))
            )
            curr_scale = math.sqrt(
                max(1.0, (curr["x2"] - curr["x1"]) * (curr["y2"] - curr["y1"]))
            )
            mean_scale = 0.5 * (prev_scale + curr_scale)
            dist = math.hypot(curr_cx - prev_cx, curr_cy - prev_cy)
            is_jump = dist > (JUMP_SCALE_MULTIPLIER * mean_scale)

            if step_diff == 1:
                total_consecutive_steps += 1
                if is_jump:
                    consecutive_jump_anomalies += 1
            elif step_diff > 1:
                gap_len = step_diff - 1
                gaps_in_track += 1
                total_gaps += 1
                if gap_len <= RECOVERABLE_GAP_MAX_FRAMES:
                    short_gaps_le8 += 1
                else:
                    long_gaps_gt8 += 1
                if is_jump:
                    post_gap_jump_anomalies += 1

        class_switches += switches_in_track
        if switches_in_track > 0:
            flickering_tracks += 1
        if gaps_in_track > 0:
            tracks_with_gaps += 1

    # Örtüşme sürekliliği ve olay sonrası ID hayatta kalma (post-conflict survival)
    longest_ov15_frames = 0
    longest_ov15_sec = 0.0
    for _pair, idx_list in pair_frames_iou15.items():
        streak_len, s_start, s_end = _longest_consecutive_streak(idx_list)
        if streak_len > longest_ov15_frames:
            longest_ov15_frames = streak_len
            if 0 <= s_start < total_clean_frames and 0 <= s_end < total_clean_frames:
                longest_ov15_sec = float(clean_timestamps[s_end] - clean_timestamps[s_start])

    longest_ov30_frames = 0
    for _pair, idx_list in pair_frames_iou30.items():
        streak_len, _, _ = _longest_consecutive_streak(idx_list)
        if streak_len > longest_ov30_frames:
            longest_ov30_frames = streak_len

    # Gerçek fiziksel etkileşim bandındaki (0.15 <= IoU < 0.70, en az 2 kare) çiftlerin
    # örtüşme bittikten sonra her iki ID'yi de >= POST_OVERLAP_SURVIVAL_HORIZON kare koruması.
    post_overlap_eval_pairs = 0
    post_overlap_both_survive = 0
    for (id_a, id_b), idx_list in pair_frames_mid.items():
        if len(set(idx_list)) < 2:
            continue
        last_ov_idx = max(idx_list)
        if last_ov_idx + POST_OVERLAP_SURVIVAL_HORIZON >= total_clean_frames:
            continue
        post_overlap_eval_pairs += 1
        target_idx = last_ov_idx + POST_OVERLAP_SURVIVAL_HORIZON
        if (
            track_last_clean_idx.get(id_a, -1) >= target_idx
            and track_last_clean_idx.get(id_b, -1) >= target_idx
        ):
            post_overlap_both_survive += 1

    dominant_map = compute_dominant_classes(track_observations)
    dominant_class_counts: dict[str, int] = {}
    for cls_name in dominant_map.values():
        dominant_class_counts[cls_name] = dominant_class_counts.get(cls_name, 0) + 1

    short_ratio_pct = (
        (short_tracks_lt10 / unique_track_ids) * 100.0 if unique_track_ids > 0 else 0.0
    )
    median_len = float(np.median(lengths)) if lengths else 0.0
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    max_len = int(max(lengths)) if lengths else 0
    median_dur = float(np.median(durations_sec)) if durations_sec else 0.0
    mean_dur = float(np.mean(durations_sec)) if durations_sec else 0.0

    class_flicker_pct = (
        (class_switches / total_transitions) * 100.0 if total_transitions > 0 else 0.0
    )
    flicker_tracks_pct = (
        (flickering_tracks / multi_frame_tracks) * 100.0 if multi_frame_tracks > 0 else 0.0
    )
    tracks_with_gaps_pct = (
        (tracks_with_gaps / multi_frame_tracks) * 100.0 if multi_frame_tracks > 0 else 0.0
    )
    jump_rate_per_1k = (
        (consecutive_jump_anomalies / total_consecutive_steps) * 1000.0
        if total_consecutive_steps > 0
        else 0.0
    )
    post_overlap_survive_pct = (
        (post_overlap_both_survive / post_overlap_eval_pairs) * 100.0
        if post_overlap_eval_pairs > 0
        else None
    )

    return {
        "unique_track_ids": unique_track_ids,
        "short_tracks_lt10": short_tracks_lt10,
        "short_track_ratio_pct": round(short_ratio_pct, 2),
        "track_lengths_raw": lengths,
        "track_durations_raw": durations_sec,
        "median_track_len_frames": round(median_len, 1),
        "mean_track_len_frames": round(mean_len, 1),
        "max_track_len_frames": max_len,
        "median_track_dur_sec": round(median_dur, 2),
        "mean_track_dur_sec": round(mean_dur, 2),
        "multi_frame_tracks": multi_frame_tracks,
        "flickering_tracks": flickering_tracks,
        "total_transitions": total_transitions,
        "class_switches": class_switches,
        "class_flicker_pct": round(class_flicker_pct, 2),
        "flicker_tracks_pct": round(flicker_tracks_pct, 2),
        "total_gaps": total_gaps,
        "short_gaps_le8": short_gaps_le8,
        "long_gaps_gt8": long_gaps_gt8,
        "tracks_with_gaps": tracks_with_gaps,
        "tracks_with_gaps_pct": round(tracks_with_gaps_pct, 2),
        "total_consecutive_steps": total_consecutive_steps,
        "consecutive_jump_anomalies": consecutive_jump_anomalies,
        "post_gap_jump_anomalies": post_gap_jump_anomalies,
        "consecutive_jump_rate_per_1k": round(jump_rate_per_1k, 2),
        "unique_overlap_pairs_iou15": len(pair_frames_iou15),
        "unique_overlap_pairs_mid": len(pair_frames_mid),
        "longest_pair_overlap_frames_iou15": longest_ov15_frames,
        "longest_pair_overlap_sec_iou15": round(longest_ov15_sec, 2),
        "longest_pair_overlap_frames_iou30": longest_ov30_frames,
        "post_overlap_eval_pairs": post_overlap_eval_pairs,
        "post_overlap_both_survive": post_overlap_both_survive,
        "post_overlap_both_survive_pct": (
            round(post_overlap_survive_pct, 1)
            if post_overlap_survive_pct is not None
            else None
        ),
        "dominant_class_counts": dominant_class_counts,
        "dominant_class_map": dominant_map,
    }


# ---------------------------------------------------------------------------
# Çıkarım & Tek Video / Tam Konfigürasyon Benchmark Koşucuları
# ---------------------------------------------------------------------------


def warmup_tracker(
    model: YOLO,
    detector_cfg: dict[str, Any],
    tracker_arg: str,
    device: str,
    use_half: bool,
    agnostic_nms: bool = False,
) -> float:
    """CUDA derleme ve tracker ilk kurulum gecikmesini ayırmak için 1 kare warm-up yapar."""
    imgsz = int(detector_cfg["imgsz"])
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    reset_tracker_state(model)

    kwargs: dict[str, Any] = {
        "source": dummy,
        "imgsz": imgsz,
        "conf": float(detector_cfg["conf"]),
        "iou": float(detector_cfg["iou"]),
        "classes": list(detector_cfg["vehicle_ids"]),
        "tracker": tracker_arg,
        "persist": True,
        "agnostic_nms": agnostic_nms,
        "device": device,
        "verbose": False,
        **_build_precision_kwargs(use_half),
    }

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.track(**kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t0) * 1000.0
    reset_tracker_state(model)
    return round(warmup_ms, 2)


def run_single_video_tracker(
    model: YOLO,
    video_path: Path,
    video_meta: dict[str, Any],
    detector_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    tracker_arg: str,
    device: str,
    use_half: bool,
    agnostic_nms: bool = False,
    capture_frame_records: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Tek bir video üzerinde Katman 0 + YOLO + Tracker çalıştırır ve tüm metrikleri toplar."""
    reset_tracker_state(model)
    reset_cuda_memory(device)

    dup_thresh = float(preprocess_cfg["duplicate_diff_thresh"])
    diff_resize_w = int(preprocess_cfg["diff_resize_width"])

    track_kwargs: dict[str, Any] = {
        "imgsz": int(detector_cfg["imgsz"]),
        "conf": float(detector_cfg["conf"]),
        "iou": float(detector_cfg["iou"]),
        "classes": list(detector_cfg["vehicle_ids"]),
        "tracker": tracker_arg,
        "persist": True,
        "agnostic_nms": agnostic_nms,
        "device": device,
        "verbose": False,
        **_build_precision_kwargs(use_half),
    }

    total_clean_frames = 0
    total_detections = 0
    tracked_detections = 0
    untracked_detections = 0
    conf_sum = 0.0

    overlap_pairs_iou15_total = 0
    overlap_pairs_iou15_to_70 = 0
    overlap_pairs_iou70_plus = 0
    overlap_pairs_iou30_total = 0
    same_cls_iou15 = 0
    diff_cls_iou15 = 0
    same_cls_iou70_plus = 0
    diff_cls_iou70_plus = 0
    overlap_frames_iou15 = 0
    overlap_frames_iou30 = 0

    clean_timestamps: list[float] = []
    track_observations: dict[int, list[dict[str, Any]]] = {}
    pair_frames_iou15: dict[tuple[int, int], list[int]] = {}
    pair_frames_iou30: dict[tuple[int, int], list[int]] = {}
    pair_frames_mid: dict[tuple[int, int], list[int]] = {}

    captured_frames: dict[int, list[dict[str, Any]]] = {}
    captured_frame_meta: list[dict[str, Any]] = []

    infer_track_time_sec = 0.0
    active_end2end_state: bool | None = None
    first_emitted_track_id: int | None = None

    if device == "cuda":
        torch.cuda.synchronize()
    t_e2e_start = time.perf_counter()

    for clean_idx, (frame_idx, timestamp_sec, dt, frame) in enumerate(
        iter_clean_frames(
            video_path,
            duplicate_diff_thresh=dup_thresh,
            diff_resize_width=diff_resize_w,
        )
    ):
        total_clean_frames += 1
        clean_timestamps.append(float(timestamp_sec))

        if device == "cuda":
            torch.cuda.synchronize()
        t_infer_0 = time.perf_counter()

        results = model.track(source=frame, **track_kwargs)

        if device == "cuda":
            torch.cuda.synchronize()
        infer_track_time_sec += time.perf_counter() - t_infer_0

        if clean_idx == 0 and getattr(model, "predictor", None) is not None:
            active_end2end_state = bool(getattr(model.predictor.model, "end2end", False))

        frame_records: list[dict[str, Any]] = []
        frame_overlap_pairs: list[tuple[int, int]] = []

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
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

            if ids is None:
                untracked_detections += n_det
            else:
                tracked_detections += len(ids)
                if first_emitted_track_id is None and len(ids) > 0:
                    first_emitted_track_id = int(np.min(ids))

                for box_coords, conf_val, cls_val, tid_val in zip(xyxy, confs, clss, ids):
                    tid = int(tid_val)
                    x1, y1, x2, y2 = (float(c) for c in box_coords)
                    obs = {
                        "clean_idx": clean_idx,
                        "frame_idx": int(frame_idx),
                        "t": float(timestamp_sec),
                        "dt": float(dt),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "conf": float(conf_val),
                        "raw_cls": int(cls_val),
                    }
                    track_observations.setdefault(tid, []).append(obs)
                    if capture_frame_records:
                        frame_records.append(
                            {
                                "track_id": tid,
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                                "conf": float(conf_val),
                                "raw_cls": int(cls_val),
                            }
                        )

                ov = compute_frame_pairwise_overlaps(xyxy, clss, ids)
                overlap_pairs_iou15_total += ov["pairs_iou15_total"]
                overlap_pairs_iou15_to_70 += ov["pairs_iou15_to_70"]
                overlap_pairs_iou70_plus += ov["pairs_iou70_plus"]
                overlap_pairs_iou30_total += ov["pairs_iou30_total"]
                same_cls_iou15 += ov["same_cls_iou15"]
                diff_cls_iou15 += ov["diff_cls_iou15"]
                same_cls_iou70_plus += ov["same_cls_iou70_plus"]
                diff_cls_iou70_plus += ov["diff_cls_iou70_plus"]

                if ov["pairs_iou15_total"] > 0:
                    overlap_frames_iou15 += 1
                    frame_overlap_pairs = ov["active_pairs_iou15"]
                    for pair_key in ov["active_pairs_iou15"]:
                        pair_frames_iou15.setdefault(pair_key, []).append(clean_idx)
                if ov["pairs_iou30_total"] > 0:
                    overlap_frames_iou30 += 1
                    for pair_key in ov["active_pairs_iou30"]:
                        pair_frames_iou30.setdefault(pair_key, []).append(clean_idx)
                for pair_key in ov["active_pairs_mid"]:
                    pair_frames_mid.setdefault(pair_key, []).append(clean_idx)

        if capture_frame_records:
            captured_frames[int(frame_idx)] = frame_records
            captured_frame_meta.append(
                {
                    "clean_idx": clean_idx,
                    "frame_idx": int(frame_idx),
                    "timestamp_sec": float(timestamp_sec),
                    "dt": float(dt),
                    "overlap_pairs": frame_overlap_pairs,
                }
            )

    if device == "cuda":
        torch.cuda.synchronize()
    e2e_time_sec = time.perf_counter() - t_e2e_start

    peak_vram_alloc_mb = (
        torch.cuda.max_memory_allocated(0) / (1024**2) if device == "cuda" else 0.0
    )
    peak_vram_reserved_mb = (
        torch.cuda.max_memory_reserved(0) / (1024**2) if device == "cuda" else 0.0
    )

    t_metrics = compute_track_metrics(
        track_observations=track_observations,
        pair_frames_iou15=pair_frames_iou15,
        pair_frames_iou30=pair_frames_iou30,
        pair_frames_mid=pair_frames_mid,
        clean_timestamps=clean_timestamps,
    )

    dominant_map = t_metrics.pop("dominant_class_map")
    lengths_raw = t_metrics.pop("track_lengths_raw")
    durations_raw = t_metrics.pop("track_durations_raw")

    infer_track_fps = (
        total_clean_frames / infer_track_time_sec if infer_track_time_sec > 0 else 0.0
    )
    e2e_fps = total_clean_frames / e2e_time_sec if e2e_time_sec > 0 else 0.0
    det_per_frame = total_detections / total_clean_frames if total_clean_frames > 0 else 0.0
    mean_conf = conf_sum / total_detections if total_detections > 0 else 0.0

    video_summary: dict[str, Any] = {
        "video": video_path.name,
        "source_fps": video_meta.get("fps", 0.0),
        "source_resolution": f"{video_meta.get('width', 0)}x{video_meta.get('height', 0)}",
        "active_end2end": active_end2end_state,
        "first_emitted_track_id": first_emitted_track_id,
        "total_clean_frames": total_clean_frames,
        "infer_track_time_sec": round(infer_track_time_sec, 3),
        "e2e_time_sec": round(e2e_time_sec, 3),
        "infer_track_fps": round(infer_track_fps, 2),
        "e2e_fps": round(e2e_fps, 2),
        "peak_vram_alloc_mb": round(peak_vram_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
        "total_detections": total_detections,
        "tracked_detections": tracked_detections,
        "untracked_detections": untracked_detections,
        "conf_sum": conf_sum,
        "det_per_frame": round(det_per_frame, 3),
        "mean_conf": round(mean_conf, 4),
        "overlap_pairs_iou15_total": overlap_pairs_iou15_total,
        "overlap_pairs_iou15_to_70": overlap_pairs_iou15_to_70,
        "overlap_pairs_iou70_plus": overlap_pairs_iou70_plus,
        "overlap_pairs_iou30_total": overlap_pairs_iou30_total,
        "same_cls_iou15": same_cls_iou15,
        "diff_cls_iou15": diff_cls_iou15,
        "same_cls_iou70_plus": same_cls_iou70_plus,
        "diff_cls_iou70_plus": diff_cls_iou70_plus,
        "overlap_frames_iou15": overlap_frames_iou15,
        "overlap_frames_iou30": overlap_frames_iou30,
        "_lengths_raw": lengths_raw,
        "_durations_raw": durations_raw,
        **t_metrics,
    }

    capture_payload: dict[str, Any] | None = None
    if capture_frame_records:
        capture_payload = {
            "video": video_path.name,
            "frames": captured_frames,
            "frame_meta": captured_frame_meta,
            "dominant_class_map": dominant_map,
        }

    return video_summary, capture_payload


def aggregate_run_summary(
    run_id: str,
    part: str,
    tracker_info: dict[str, Any],
    tracker_arg: str,
    agnostic_nms: bool,
    gmc_override: str | None,
    warmup_ms: float,
    video_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Bir tracker konfigürasyonunun tüm `data/dev/` video sonuçlarını birleştirir."""
    total_clean_frames = sum(v["total_clean_frames"] for v in video_results)
    total_infer_sec = sum(v["infer_track_time_sec"] for v in video_results)
    total_e2e_sec = sum(v["e2e_time_sec"] for v in video_results)
    total_detections = sum(v["total_detections"] for v in video_results)
    tracked_detections = sum(v["tracked_detections"] for v in video_results)
    untracked_detections = sum(v["untracked_detections"] for v in video_results)
    total_conf_sum = sum(v["conf_sum"] for v in video_results)

    peak_vram_alloc_mb = max((v["peak_vram_alloc_mb"] for v in video_results), default=0.0)
    peak_vram_reserved_mb = max(
        (v["peak_vram_reserved_mb"] for v in video_results), default=0.0
    )

    all_lengths: list[int] = []
    all_durations: list[float] = []
    for v in video_results:
        all_lengths.extend(v.get("_lengths_raw", []))
        all_durations.extend(v.get("_durations_raw", []))

    unique_track_ids = sum(v["unique_track_ids"] for v in video_results)
    short_tracks_lt10 = sum(v["short_tracks_lt10"] for v in video_results)
    multi_frame_tracks = sum(v["multi_frame_tracks"] for v in video_results)
    flickering_tracks = sum(v["flickering_tracks"] for v in video_results)
    total_transitions = sum(v["total_transitions"] for v in video_results)
    class_switches = sum(v["class_switches"] for v in video_results)

    total_gaps = sum(v["total_gaps"] for v in video_results)
    short_gaps_le8 = sum(v["short_gaps_le8"] for v in video_results)
    long_gaps_gt8 = sum(v["long_gaps_gt8"] for v in video_results)
    tracks_with_gaps = sum(v["tracks_with_gaps"] for v in video_results)

    total_consec_steps = sum(v["total_consecutive_steps"] for v in video_results)
    consec_jumps = sum(v["consecutive_jump_anomalies"] for v in video_results)
    post_gap_jumps = sum(v["post_gap_jump_anomalies"] for v in video_results)

    ov15_total = sum(v["overlap_pairs_iou15_total"] for v in video_results)
    ov15_to_70 = sum(v["overlap_pairs_iou15_to_70"] for v in video_results)
    ov70_plus = sum(v["overlap_pairs_iou70_plus"] for v in video_results)
    ov30_total = sum(v["overlap_pairs_iou30_total"] for v in video_results)
    same_cls_15 = sum(v["same_cls_iou15"] for v in video_results)
    diff_cls_15 = sum(v["diff_cls_iou15"] for v in video_results)

    dev02_03_videos = [v for v in video_results if v["video"] in OVERLAP_TARGET_VIDEOS]
    dev02_03_ov15_total = sum(v["overlap_pairs_iou15_total"] for v in dev02_03_videos)
    dev02_03_ov15_to_70 = sum(v["overlap_pairs_iou15_to_70"] for v in dev02_03_videos)
    dev02_03_ov70_plus = sum(v["overlap_pairs_iou70_plus"] for v in dev02_03_videos)
    dev02_03_longest_ov15 = max(
        (v["longest_pair_overlap_frames_iou15"] for v in dev02_03_videos),
        default=0,
    )
    dev02_03_longest_ov30 = max(
        (v["longest_pair_overlap_frames_iou30"] for v in dev02_03_videos),
        default=0,
    )

    post_ov_eval = sum(v["post_overlap_eval_pairs"] for v in video_results)
    post_ov_survive = sum(v["post_overlap_both_survive"] for v in video_results)
    post_ov_survive_pct = (
        round((post_ov_survive / post_ov_eval) * 100.0, 1) if post_ov_eval > 0 else None
    )

    dev06_dark = next((v for v in video_results if v["video"] == "dev_06_dark.mp4"), None)

    # JSON'a yazmadan önce geçici ham listeleri temizle
    clean_per_video: list[dict[str, Any]] = []
    for v in video_results:
        vc = {k: val for k, val in v.items() if not k.startswith("_") and k != "conf_sum"}
        clean_per_video.append(vc)

    effective_gmc = gmc_override if gmc_override is not None else tracker_info["gmc_method"]

    return {
        "run_id": run_id,
        "part": part,
        "status": "ok",
        "error": None,
        "tracker_name": tracker_info["name"],
        "tracker_yaml": tracker_info["tracker_yaml"],
        "tracker_arg": tracker_arg,
        "tracker_type": tracker_info["tracker_type"],
        "agnostic_nms": agnostic_nms,
        "gmc_method_effective": effective_gmc,
        "with_reid": tracker_info["with_reid"],
        "warmup_ms": warmup_ms,
        "total_clean_frames": total_clean_frames,
        "total_infer_track_sec": round(total_infer_sec, 3),
        "total_e2e_sec": round(total_e2e_sec, 3),
        "infer_track_fps": (
            round(total_clean_frames / total_infer_sec, 2) if total_infer_sec > 0 else 0.0
        ),
        "e2e_fps": round(total_clean_frames / total_e2e_sec, 2) if total_e2e_sec > 0 else 0.0,
        "peak_vram_alloc_mb": round(peak_vram_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
        "total_detections": total_detections,
        "tracked_detections": tracked_detections,
        "untracked_detections": untracked_detections,
        "det_per_frame": (
            round(total_detections / total_clean_frames, 3) if total_clean_frames > 0 else 0.0
        ),
        "mean_conf": (
            round(total_conf_sum / total_detections, 4) if total_detections > 0 else 0.0
        ),
        "unique_track_ids": unique_track_ids,
        "short_tracks_lt10": short_tracks_lt10,
        "short_track_ratio_pct": (
            round((short_tracks_lt10 / unique_track_ids) * 100.0, 2)
            if unique_track_ids > 0
            else 0.0
        ),
        "median_track_len_frames": round(float(np.median(all_lengths)), 1) if all_lengths else 0.0,
        "mean_track_len_frames": round(float(np.mean(all_lengths)), 1) if all_lengths else 0.0,
        "median_track_dur_sec": (
            round(float(np.median(all_durations)), 2) if all_durations else 0.0
        ),
        "mean_track_dur_sec": round(float(np.mean(all_durations)), 2) if all_durations else 0.0,
        "total_gaps": total_gaps,
        "short_gaps_le8": short_gaps_le8,
        "long_gaps_gt8": long_gaps_gt8,
        "tracks_with_gaps_pct": (
            round((tracks_with_gaps / multi_frame_tracks) * 100.0, 2)
            if multi_frame_tracks > 0
            else 0.0
        ),
        "consecutive_jump_anomalies": consec_jumps,
        "post_gap_jump_anomalies": post_gap_jumps,
        "consecutive_jump_rate_per_1k": (
            round((consec_jumps / total_consec_steps) * 1000.0, 2)
            if total_consec_steps > 0
            else 0.0
        ),
        "class_flicker_pct": (
            round((class_switches / total_transitions) * 100.0, 2)
            if total_transitions > 0
            else 0.0
        ),
        "flicker_tracks_pct": (
            round((flickering_tracks / multi_frame_tracks) * 100.0, 2)
            if multi_frame_tracks > 0
            else 0.0
        ),
        "overlap_pairs_iou15_total": ov15_total,
        "overlap_pairs_iou15_to_70": ov15_to_70,
        "overlap_pairs_iou70_plus": ov70_plus,
        "overlap_pairs_iou30_total": ov30_total,
        "same_cls_iou15": same_cls_15,
        "diff_cls_iou15": diff_cls_15,
        "dev02_03_overlap_iou15_total": dev02_03_ov15_total,
        "dev02_03_overlap_iou15_to_70": dev02_03_ov15_to_70,
        "dev02_03_overlap_iou70_plus": dev02_03_ov70_plus,
        "dev02_03_longest_pair_overlap_iou15": dev02_03_longest_ov15,
        "dev02_03_longest_pair_overlap_iou30": dev02_03_longest_ov30,
        "post_overlap_eval_pairs": post_ov_eval,
        "post_overlap_both_survive": post_ov_survive,
        "post_overlap_both_survive_pct": post_ov_survive_pct,
        "dev06_dark_unique_ids": dev06_dark["unique_track_ids"] if dev06_dark else 0,
        "dev06_dark_short_ratio_pct": (
            dev06_dark["short_track_ratio_pct"] if dev06_dark else 0.0
        ),
        "per_video": clean_per_video,
    }


def run_tracker_suite(
    run_id: str,
    part: str,
    tracker_info: dict[str, Any],
    tracker_arg: str,
    model_source: str,
    dev_videos: list[Path],
    video_metas: dict[str, dict[str, Any]],
    detector_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    device: str,
    use_half: bool,
    agnostic_nms: bool = False,
    gmc_override: str | None = None,
    capture_videos: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Tek bir tracker konfigürasyonunu tüm `dev_videos` üzerinde hata-yalıtımlı çalıştırır."""
    print("\n" + "-" * 105)
    gmc_label = gmc_override if gmc_override is not None else str(tracker_info["gmc_method"])
    print(
        f"[{part}] Koşu Başlatılıyor: {run_id} | tracker={tracker_info['tracker_yaml']} "
        f"(type={tracker_info['tracker_type']}, gmc={gmc_label}, reid={tracker_info['with_reid']}) | "
        f"agnostic_nms={agnostic_nms}"
    )
    print("-" * 105)

    captured_by_video: dict[str, dict[str, Any]] = {}
    model: YOLO | None = None
    try:
        reset_cuda_memory(device)
        model = YOLO(model_source)

        warmup_ms = warmup_tracker(
            model=model,
            detector_cfg=detector_cfg,
            tracker_arg=tracker_arg,
            device=device,
            use_half=use_half,
            agnostic_nms=agnostic_nms,
        )
        print(f"  [Warm-up] 1 kare ({detector_cfg['imgsz']}x{detector_cfg['imgsz']}) -> {warmup_ms:.2f} ms")

        video_results: list[dict[str, Any]] = []
        for vp in dev_videos:
            want_capture = bool(capture_videos and vp.name in capture_videos)
            vres, cap_payload = run_single_video_tracker(
                model=model,
                video_path=vp,
                video_meta=video_metas[vp.name],
                detector_cfg=detector_cfg,
                preprocess_cfg=preprocess_cfg,
                tracker_arg=tracker_arg,
                device=device,
                use_half=use_half,
                agnostic_nms=agnostic_nms,
                capture_frame_records=want_capture,
            )
            video_results.append(vres)
            if cap_payload is not None:
                captured_by_video[vp.name] = cap_payload

            surv_str = (
                f"{vres['post_overlap_both_survive_pct']:>5.1f}%"
                if vres["post_overlap_both_survive_pct"] is not None
                else "  N/A "
            )
            print(
                f"  -> {vres['video']:<21} | fps(trk/e2e)={vres['infer_track_fps']:>5.1f}/{vres['e2e_fps']:>5.1f} | "
                f"IDs={vres['unique_track_ids']:>3d} (<10f:{vres['short_track_ratio_pct']:>5.1f}%) | "
                f"medL={vres['median_track_len_frames']:>5.1f}f | "
                f"gaps(<=8/>8)={vres['short_gaps_le8']:>3d}/{vres['long_gaps_gt8']:>2d} | "
                f"jmp={vres['consecutive_jump_anomalies']:>2d} | "
                f"ov(mid/70+)={vres['overlap_pairs_iou15_to_70']:>4d}/{vres['overlap_pairs_iou70_plus']:>3d} | "
                f"maxOv={vres['longest_pair_overlap_frames_iou15']:>3d}f | surv={surv_str}"
            )

        summary = aggregate_run_summary(
            run_id=run_id,
            part=part,
            tracker_info=tracker_info,
            tracker_arg=tracker_arg,
            agnostic_nms=agnostic_nms,
            gmc_override=gmc_override,
            warmup_ms=warmup_ms,
            video_results=video_results,
        )
        return summary, captured_by_video

    except Exception as exc:
        print(f"  [HATA] {run_id} çalıştırılamadı: {exc}", file=sys.stderr)
        return (
            {
                "run_id": run_id,
                "part": part,
                "status": "error",
                "error": str(exc),
                "tracker_name": tracker_info["name"],
                "tracker_yaml": tracker_info["tracker_yaml"],
                "tracker_arg": tracker_arg,
                "tracker_type": tracker_info["tracker_type"],
                "agnostic_nms": agnostic_nms,
                "gmc_method_effective": (
                    gmc_override if gmc_override is not None else tracker_info["gmc_method"]
                ),
                "with_reid": tracker_info["with_reid"],
                "per_video": [],
            },
            {},
        )
    finally:
        if model is not None:
            del model
        reset_cuda_memory(device)


# ---------------------------------------------------------------------------
# Danışman Sıralama (Bölüm B & C Seçimi İçin — Nihai Karar İnsan Onaylıdır)
# ---------------------------------------------------------------------------


def rank_part_a_runs(part_a_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Başarılı Bölüm A koşularını 5 dengeli kriterle normalize ederek danışman sırası üretir."""
    ok_runs = [r for r in part_a_runs if r.get("status") == "ok"]
    if not ok_runs:
        return []

    def _norm(values: list[float], higher_is_better: bool) -> list[float]:
        vmin = min(values)
        vmax = max(values)
        if math.isclose(vmin, vmax):
            return [1.0 for _ in values]
        if higher_is_better:
            return [(v - vmin) / (vmax - vmin) for v in values]
        return [(vmax - v) / (vmax - vmin) for v in values]

    short_scores = _norm([float(r["short_track_ratio_pct"]) for r in ok_runs], False)
    med_len_scores = _norm([float(r["median_track_len_frames"]) for r in ok_runs], True)
    jump_scores = _norm([float(r["consecutive_jump_rate_per_1k"]) for r in ok_runs], False)
    long_gap_scores = _norm([float(r["long_gaps_gt8"]) for r in ok_runs], False)
    ov_scores = _norm(
        [float(r["dev02_03_longest_pair_overlap_iou15"]) for r in ok_runs], True
    )
    surv_vals = [
        float(r["post_overlap_both_survive_pct"])
        if r.get("post_overlap_both_survive_pct") is not None
        else 50.0
        for r in ok_runs
    ]
    surv_scores = _norm(surv_vals, True)
    fps_scores = _norm([float(r["e2e_fps"]) for r in ok_runs], True)

    ranked: list[dict[str, Any]] = []
    for idx, run in enumerate(ok_runs):
        # Dengeli ağırlıklar:
        # Süreklilik/ID-switch (%30), Parçalanma (%25), Örtüşme & Olay Sonrası (%25), Hız (%20)
        continuity_part = 0.55 * jump_scores[idx] + 0.45 * long_gap_scores[idx]
        frag_part = 0.55 * short_scores[idx] + 0.45 * med_len_scores[idx]
        overlap_part = 0.50 * ov_scores[idx] + 0.50 * surv_scores[idx]
        fps_part = fps_scores[idx]

        composite = (
            0.30 * continuity_part
            + 0.25 * frag_part
            + 0.25 * overlap_part
            + 0.20 * fps_part
        )
        ranked.append(
            {
                "tracker_name": run["tracker_name"],
                "run_id": run["run_id"],
                "advisory_score": round(composite * 100.0, 2),
                "subscores": {
                    "continuity": round(continuity_part * 100.0, 1),
                    "fragmentation": round(frag_part * 100.0, 1),
                    "overlap_retention": round(overlap_part * 100.0, 1),
                    "speed": round(fps_part * 100.0, 1),
                },
            }
        )

    ranked.sort(key=lambda x: x["advisory_score"], reverse=True)
    for rank_idx, item in enumerate(ranked, start=1):
        item["advisory_rank"] = rank_idx
    return ranked


# ---------------------------------------------------------------------------
# Bölüm C: İki Geçişli Görsel Doğrulama (Ek Çıkarım Yapmadan) & Track CSV
# ---------------------------------------------------------------------------


def _color_for_track_id(track_id: int) -> tuple[int, int, int]:
    """Her `track_id` için ayırt edilebilir, kararlı bir BGR rengi üretir."""
    hue = int((track_id * 47) % 180)
    hsv = np.uint8([[[hue, 220, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _annotate_panel(
    frame: np.ndarray,
    records: list[dict[str, Any]],
    dominant_map: dict[int, str],
    overlap_pairs: list[tuple[int, int]],
    trail_history: dict[int, list[tuple[int, int]]],
    seen_ids: set[int],
    panel_title: str,
    frame_idx: int,
    timestamp_sec: float,
    panel_w: int,
    panel_h: int,
) -> np.ndarray:
    """Tek bir takipçi panelini bbox, dominant_class, zemin noktası izi ve HUD ile çizer."""
    orig_h, orig_w = frame.shape[:2]
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)
    canvas = cv2.resize(frame, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    centers_by_id: dict[int, tuple[int, int]] = {}

    for rec in records:
        tid = int(rec["track_id"])
        seen_ids.add(tid)
        x1 = int(round(rec["x1"] * sx))
        y1 = int(round(rec["y1"] * sy))
        x2 = int(round(rec["x2"] * sx))
        y2 = int(round(rec["y2"] * sy))
        h = max(1, y2 - y1)

        # Katman 3 önizlemesi: zemin temas noktası (x_c, y_bottom - 0.1*h)
        gx = int(round(0.5 * (x1 + x2)))
        gy = int(round(y2 - 0.1 * h))
        centers_by_id[tid] = (gx, gy)

        pts = trail_history.setdefault(tid, [])
        pts.append((gx, gy))
        if len(pts) > TRAIL_MAX_POINTS:
            del pts[:-TRAIL_MAX_POINTS]

        color = _color_for_track_id(tid)
        if len(pts) >= 2:
            poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [poly], isClosed=False, color=color, thickness=2)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.circle(canvas, (gx, gy), 3, color, -1)

        raw_name = COCO_CLASS_NAMES.get(int(rec["raw_cls"]), str(rec["raw_cls"]))
        dom_name = dominant_map.get(tid, raw_name)
        flk_mark = "*" if dom_name != raw_name else ""
        label = f"#{tid} {dom_name}{flk_mark} {rec['conf']:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, ty - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    # Aktif IoU >= 0.15 çiftlerini kırmızı keskin çizgiyle vurgula
    for id_a, id_b in overlap_pairs:
        pt_a = centers_by_id.get(id_a)
        pt_b = centers_by_id.get(id_b)
        if pt_a is not None and pt_b is not None:
            cv2.line(canvas, pt_a, pt_b, (0, 0, 255), 2, cv2.LINE_AA)

    # Üst HUD şeridi (36 px)
    hud_h = 36
    hud = np.zeros((hud_h, panel_w, 3), dtype=np.uint8)
    hud[:] = (24, 24, 28)
    header_line = (
        f"{panel_title} | f={frame_idx} t={timestamp_sec:.2f}s | "
        f"act={len(records)} totID={len(seen_ids)} ov15={len(overlap_pairs)}"
    )
    cv2.putText(
        hud,
        header_line,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([hud, canvas])


def render_side_by_side_video(
    video_path: Path,
    video_meta: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    panel_specs: list[tuple[str, dict[str, Any]]],
    out_path: Path,
    panel_width: int = 640,
) -> Path | None:
    """Birden fazla tracker'ı aynı video üzerinde senkronize yan yana (1xN) MP4 olarak kaydeder."""
    if not panel_specs:
        return None

    src_w = max(1, int(video_meta.get("width", 1280)))
    src_h = max(1, int(video_meta.get("height", 720)))
    fps = float(video_meta.get("fps", 25.0))
    if fps <= 0.0:
        fps = 25.0

    # Çift sayı (even) boyutlar MP4 kodlayıcı uyumluluğu için güvenli
    panel_w = panel_width - (panel_width % 2)
    panel_h = int(round(panel_w * (src_h / float(src_w))))
    panel_h = max(2, panel_h - (panel_h % 2))
    hud_h = 36
    out_w = panel_w * len(panel_specs)
    out_h = panel_h + hud_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        print(f"  [UYARI] VideoWriter açılamadı, atlanıyor: {out_path}", file=sys.stderr)
        return None

    dup_thresh = float(preprocess_cfg["duplicate_diff_thresh"])
    diff_resize_w = int(preprocess_cfg["diff_resize_width"])

    trails_per_panel: list[dict[int, list[tuple[int, int]]]] = [{} for _ in panel_specs]
    seen_per_panel: list[set[int]] = [set() for _ in panel_specs]
    ov_lookup_per_panel: list[dict[int, list[tuple[int, int]]]] = []
    for _title, payload in panel_specs:
        ov_map = {
            int(m["frame_idx"]): m["overlap_pairs"] for m in payload.get("frame_meta", [])
        }
        ov_lookup_per_panel.append(ov_map)

    try:
        for frame_idx, timestamp_sec, _dt, frame in iter_clean_frames(
            video_path,
            duplicate_diff_thresh=dup_thresh,
            diff_resize_width=diff_resize_w,
        ):
            panels: list[np.ndarray] = []
            for p_idx, (title, payload) in enumerate(panel_specs):
                recs = payload["frames"].get(int(frame_idx), [])
                ov_pairs = ov_lookup_per_panel[p_idx].get(int(frame_idx), [])
                panel_img = _annotate_panel(
                    frame=frame,
                    records=recs,
                    dominant_map=payload["dominant_class_map"],
                    overlap_pairs=ov_pairs,
                    trail_history=trails_per_panel[p_idx],
                    seen_ids=seen_per_panel[p_idx],
                    panel_title=title,
                    frame_idx=int(frame_idx),
                    timestamp_sec=float(timestamp_sec),
                    panel_w=panel_w,
                    panel_h=panel_h,
                )
                panels.append(panel_img)
            combined = np.hstack(panels)
            writer.write(combined)
    finally:
        writer.release()

    return out_path


def export_tracks_csv(
    capture_payload: dict[str, Any],
    out_csv_path: Path,
) -> Path:
    """Katman 1-2 tasarım sözleşmesine (12 sütun) birebir uygun örnek track CSV dışa aktarır."""
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
    dominant_map = capture_payload["dominant_class_map"]
    frames_dict = capture_payload["frames"]

    with out_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for meta in capture_payload["frame_meta"]:
            f_idx = int(meta["frame_idx"])
            t_sec = float(meta["timestamp_sec"])
            dt = float(meta["dt"])
            for rec in frames_dict.get(f_idx, []):
                tid = int(rec["track_id"])
                raw_cls_name = COCO_CLASS_NAMES.get(int(rec["raw_cls"]), str(rec["raw_cls"]))
                writer.writerow(
                    {
                        "frame_idx": f_idx,
                        "timestamp_sec": round(t_sec, 6),
                        "dt": round(dt, 6),
                        "track_id": tid,
                        "x1": round(float(rec["x1"]), 2),
                        "y1": round(float(rec["y1"]), 2),
                        "x2": round(float(rec["x2"]), 2),
                        "y2": round(float(rec["y2"]), 2),
                        "conf": round(float(rec["conf"]), 4),
                        "raw_class": raw_cls_name,
                        "entity_group": "vehicle",
                        "dominant_class": dominant_map.get(tid, raw_cls_name),
                    }
                )
    return out_csv_path


# ---------------------------------------------------------------------------
# Konsol Tabloları ve CSV/JSON Kaydı
# ---------------------------------------------------------------------------


def print_summary_tables(
    hw_info: dict[str, Any],
    detector_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    part_a_runs: list[dict[str, Any]],
    part_b1_runs: list[dict[str, Any]],
    part_b2_runs: list[dict[str, Any]],
    advisory_ranking: list[dict[str, Any]],
) -> None:
    """Tüm Faz 2B sonuçlarını konsola okunaklı hizalı özet tablolar olarak basar."""
    part_a_agn = bool(part_a_runs[0].get("agnostic_nms", False)) if part_a_runs else False
    print("\n" + "=" * 138)
    print(
        f"ÖZET TABLO 1: BÖLÜM A — ULTRALYTICS TRACKER ANA KIYASLAMASI "
        f"(data/dev/, agnostic_nms={part_a_agn})"
    )
    print(
        f"Donanım: {hw_info['gpu_name']} ({hw_info['total_vram_mb']} MB) | "
        f"Cihaz: {hw_info['resolved_device']} (half={hw_info['half']}) | "
        f"Dedektör: {detector_cfg['model']} @ {detector_cfg['imgsz']} "
        f"(conf={detector_cfg['conf']}, iou={detector_cfg['iou']}) | "
        f"Katman 0 thresh={preprocess_cfg['duplicate_diff_thresh']}"
    )
    print("=" * 138)
    header = (
        f"{'Run ID':<24} {'GMC':<13} {'ReID':<5} {'TrkFPS':>6} {'E2EFPS':>6} "
        f"{'VRAM(R)':>7} {'IDs':>5} {'<10f(%)':>7} {'MedLen':>6} "
        f"{'Gap<=8':>6} {'Gap>8':>5} {'Jmp/1k':>6} {'Flck%':>6} "
        f"{'d02+03Mid':>9} {'d02+03_70+':>10} {'MaxOv':>5} {'Surv%':>6}"
    )
    print(header)
    print("-" * len(header))

    def _print_rows(runs: list[dict[str, Any]]) -> None:
        for r in runs:
            if r.get("status") != "ok":
                print(f"{r['run_id']:<24} [HATA] {r.get('error')}")
                continue
            gmc_s = str(r.get("gmc_method_effective"))[:13]
            reid_s = "Yes" if r.get("with_reid") else "No"
            surv_s = (
                f"{r['post_overlap_both_survive_pct']:>5.1f}%"
                if r.get("post_overlap_both_survive_pct") is not None
                else "  N/A "
            )
            print(
                f"{r['run_id']:<24} {gmc_s:<13} {reid_s:<5} "
                f"{r['infer_track_fps']:>6.2f} {r['e2e_fps']:>6.2f} "
                f"{r['peak_vram_reserved_mb']:>7.1f} {r['unique_track_ids']:>5d} "
                f"{r['short_track_ratio_pct']:>6.1f}% {r['median_track_len_frames']:>6.1f} "
                f"{r['short_gaps_le8']:>6d} {r['long_gaps_gt8']:>5d} "
                f"{r['consecutive_jump_rate_per_1k']:>6.2f} {r['class_flicker_pct']:>5.2f}% "
                f"{r['dev02_03_overlap_iou15_to_70']:>9d} {r['dev02_03_overlap_iou70_plus']:>10d} "
                f"{r['dev02_03_longest_pair_overlap_iou15']:>5d} {surv_s:>6}"
            )

    _print_rows(part_a_runs)
    print("=" * 138)

    if advisory_ranking:
        print("\nDANIŞMAN SIRALAMA (Bölüm B/C otomatik seçimi için — nihai karar görsel teyitle verilir):")
        for item in advisory_ranking:
            sub = item["subscores"]
            print(
                f"  #{item['advisory_rank']} {item['tracker_name']:<12} | "
                f"Skor={item['advisory_score']:>5.2f} "
                f"(Süreklilik={sub['continuity']:>5.1f}, Parçalanma={sub['fragmentation']:>5.1f}, "
                f"Örtüşme={sub['overlap_retention']:>5.1f}, Hız={sub['speed']:>5.1f})"
            )

    if part_b1_runs:
        print("\n" + "=" * 138)
        print("ÖZET TABLO 2: BÖLÜM B1 — AGNOSTIC NMS (agnostic_nms=True) ABLASYONU")
        print("=" * 138)
        print(header)
        print("-" * len(header))
        _print_rows(part_b1_runs)
        print("=" * 138)

    if part_b2_runs:
        print("\n" + "=" * 138)
        print("ÖZET TABLO 3: BÖLÜM B2 — SABİT CCTV GMC KAPALI (gmc_method: None) ABLASYONU")
        print("=" * 138)
        print(header)
        print("-" * len(header))
        _print_rows(part_b2_runs)
        print("=" * 138)


def save_csv_reports(
    all_runs: list[dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Özet CSV ve video bazlı kırılım CSV raporlarını kaydeder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "phase2b_summary.csv"
    per_video_csv = out_dir / "phase2b_per_video.csv"

    summary_rows: list[dict[str, Any]] = []
    per_video_rows: list[dict[str, Any]] = []

    for r in all_runs:
        if r.get("status") != "ok":
            continue
        flat = {k: v for k, v in r.items() if k != "per_video"}
        summary_rows.append(flat)
        for vr in r.get("per_video", []):
            row = {
                "run_id": r["run_id"],
                "part": r["part"],
                "tracker_name": r["tracker_name"],
                "agnostic_nms": r["agnostic_nms"],
                "gmc_method_effective": r["gmc_method_effective"],
            }
            for k, v in vr.items():
                if isinstance(v, dict):
                    row[k] = json.dumps(v, ensure_ascii=False)
                else:
                    row[k] = v
            per_video_rows.append(row)

    if summary_rows:
        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    if per_video_rows:
        with per_video_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_video_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_video_rows)

    return summary_csv, per_video_csv


# ---------------------------------------------------------------------------
# CLI ve Ana Akış
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI argümanlarını ayrıştırır."""
    parser = argparse.ArgumentParser(
        description="SWE 417 Project-9 — Faz 2 / Aşama 2B Ultralytics Tracker Kıyaslama Deneyi"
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
        help="Merkezi YAML konfigürasyon dosyası (detector + classes + preprocess)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help=(
            "JSON, CSV ve görsel doğrulama videolarının kaydedileceği klasör "
            "(varsayılan: outputs/tracker_test; --fair-finalists ile outputs/tracker_test/fair_finalists)"
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("auto", "cuda", "mps", "cpu"),
        help="İsteğe bağlı cihaz geçersiz kılma (varsayılan: configs/default.yaml -> detector.device)",
    )
    parser.add_argument(
        "--trackers",
        nargs="+",
        default=None,
        help=(
            "Test edilecek tracker listesi (ör. tracktrack bytetrack ocsort). "
            "Verilmezse kurulu 6 Ultralytics tracker'ının tamamı denenir."
        ),
    )
    parser.add_argument(
        "--agnostic-nms",
        action="store_true",
        help="Bölüm A'yı doğrudan agnostic_nms=True ile çalıştırır (Bölüm B1 otomatik atlanır)",
    )
    parser.add_argument(
        "--fair-finalists",
        action="store_true",
        help=(
            "Adil finalist turunu çalıştırır: bytetrack + tracktrack_fair "
            "(high=0.25, low=0.10, new=0.25, gmc=none) + ocsort_byte (use_byte=True), "
            "üçü de agnostic_nms=True ve temiz 1x3 videolarla (~3-4 dk)."
        ),
    )
    parser.add_argument(
        "--ablation-top-k",
        type=int,
        default=3,
        help="Bölüm B1 (agnostic_nms=True) için Bölüm A'dan seçilecek ilk K tracker (varsayılan: 3)",
    )
    parser.add_argument(
        "--ablation-all",
        action="store_true",
        help="Bölüm B1 (agnostic_nms=True) ablasyonunu tüm başarılı Bölüm A tracker'larında çalıştırır",
    )
    parser.add_argument(
        "--skip-agnostic-ablation",
        action="store_true",
        help="Bölüm B1 (agnostic_nms=True) ablasyonunu atlar",
    )
    parser.add_argument(
        "--skip-gmc-ablation",
        action="store_true",
        help="Bölüm B2 (sabit CCTV gmc_method: None) ablasyonunu atlar",
    )
    parser.add_argument(
        "--skip-videos",
        action="store_true",
        help="Bölüm C görsel doğrulama videolarının üretimini atlar",
    )
    parser.add_argument(
        "--video-trackers",
        nargs="+",
        default=None,
        help="1xN yan yana videoda gösterilecek tracker adları (varsayılan: Bölüm A ilk 3)",
    )
    parser.add_argument(
        "--panel-width",
        type=int,
        default=640,
        help="Yan yana karşılaştırma videosunda her panelin genişliği (px, varsayılan: 640)",
    )
    parser.add_argument(
        "--save-tracks-csv",
        action="store_true",
        help="1. sıradaki tracker'ın görsel hedef videolar için 12 sütunlu track CSV'sini kaydeder",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Faz 2B tracker kıyaslama deneyini yürütür."""
    args = parse_args(argv)
    dev_dir = Path(args.dev_dir).resolve()
    if args.out_dir is not None:
        out_dir = Path(args.out_dir).resolve()
    elif args.fair_finalists:
        out_dir = (PROJECT_ROOT / "outputs" / "tracker_test" / "fair_finalists").resolve()
    else:
        out_dir = (PROJECT_ROOT / "outputs" / "tracker_test").resolve()

    part_a_agnostic = bool(args.agnostic_nms or args.fair_finalists)
    skip_b1 = bool(args.skip_agnostic_ablation or part_a_agnostic)
    skip_b2 = bool(args.skip_gmc_ablation or args.fair_finalists)

    # Data leakage güvenlik kilidi: test_25 dizinine erişimi kesin olarak reddet
    if "test_25" in str(dev_dir).lower():
        raise RuntimeError(
            "VERİ SIZINTISI (DATA LEAKAGE) İHLALİ: Faz 2B deneyleri test_25 üzerinde çalıştırılamaz!"
        )
    if not dev_dir.is_dir():
        raise RuntimeError(f"Geliştirme video klasörü bulunamadı: {dev_dir}")

    dev_videos = sorted(
        p for p in dev_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not dev_videos:
        raise RuntimeError(f"Geliştirme klasöründe desteklenen video bulunamadı: {dev_dir}")
    if len(dev_videos) != 6:
        print(
            f"[UYARI] data/dev altında 6 video bekleniyordu, {len(dev_videos)} adet bulundu.",
            file=sys.stderr,
        )

    config_path = Path(args.config).resolve()
    detector_cfg = load_detector_config(config_path)
    preprocess_cfg = load_preprocess_config(config_path)

    requested_device = args.device if args.device is not None else str(detector_cfg["device"])
    device, use_half, hw_info = resolve_device(
        requested=requested_device,
        config_half=bool(detector_cfg["half"]),
    )
    model_source = resolve_model_source(str(detector_cfg["model"]))

    requested_trackers = (
        create_fair_finalist_yamls(out_dir) if args.fair_finalists else args.trackers
    )
    available_trackers, unavailable_trackers, supported_types = discover_trackers(
        requested_trackers
    )

    print("=" * 105)
    print("SWE 417 PROJECT-9 — FAZ 2 / AŞAMA 2B: ULTRALYTICS TRACKER KIYASLAMASI")
    print("=" * 105)
    print(f"Proje Kök Dizini : {PROJECT_ROOT}")
    print(f"Konfigürasyon    : {config_path}")
    print(f"Veri Kümesi      : {dev_dir} ({len(dev_videos)} video — YALNIZCA data/dev)")
    print(f"Çıktı Klasörü    : {out_dir}")
    print(
        f"Donanım / Cihaz  : {hw_info['gpu_name']} ({hw_info['total_vram_mb']} MB VRAM) -> "
        f"{device} (half={use_half})"
    )
    print(
        f"Sürümler         : Python {hw_info['python_version']} | PyTorch {hw_info['torch_version']} | "
        f"Ultralytics {hw_info['ultralytics_version']} | OpenCV {hw_info['opencv_version']}"
    )
    print(
        f"YOLO Ayarı (YAML): model={detector_cfg['model']} | imgsz={detector_cfg['imgsz']} | "
        f"conf={detector_cfg['conf']} | iou={detector_cfg['iou']} | "
        f"classes={detector_cfg['vehicle_ids']} | nms=None (harici NMS)"
    )
    print(
        f"Katman 0 Ayarı   : duplicate_diff_thresh={preprocess_cfg['duplicate_diff_thresh']} | "
        f"diff_resize_width={preprocess_cfg['diff_resize_width']}"
    )
    print(f"TRACKER_MAP      : {supported_types if supported_types else 'bilinmiyor'}")
    print(f"\nKeşfedilen Tracker Adayları ({len(available_trackers)} adet):")
    for t in available_trackers:
        p = t["yaml_params"]
        print(
            f"  [OK]   {t['tracker_yaml']:<17} | type={t['tracker_type']:<10} | "
            f"gmc={str(t['gmc_method']):<13} | reid={str(t['with_reid']):<5} | "
            f"high={p.get('track_high_thresh', '-')}, low={p.get('track_low_thresh', '-')}, "
            f"buf={p.get('track_buffer', '-')}, match={p.get('match_thresh', '-')}"
        )
    for miss in unavailable_trackers:
        print(f"  [EKSIK] {miss['tracker_yaml']:<16} -> {miss['reason']}")

    if not available_trackers:
        raise RuntimeError(
            "Hiçbir geçerli Ultralytics tracker YAML dosyası bulunamadı. "
            "Lütfen `ultralytics` kurulumunu kontrol edin."
        )

    # Video metadata'larını tek seferde topla
    video_metas: dict[str, dict[str, Any]] = {}
    for vp in dev_videos:
        video_metas[vp.name] = inspect_video(vp, config=preprocess_cfg, check_duplicates=False)

    visual_capture_set = set(VISUAL_TARGET_VIDEOS) if (not args.skip_videos or args.save_tracks_csv) else set()

    # ------------------------------------------------------------------
    # BÖLÜM A: Tüm Mevcut Tracker Adayları
    # ------------------------------------------------------------------
    part_a_runs: list[dict[str, Any]] = []
    part_a_captures: dict[str, dict[str, dict[str, Any]]] = {}

    for t_info in available_trackers:
        run_suffix = "agnostic" if part_a_agnostic else "default"
        run_id = f"{t_info['name']}_{run_suffix}"
        summary, captures = run_tracker_suite(
            run_id=run_id,
            part="Bölüm A (Adil Finalistler)" if args.fair_finalists else "Bölüm A",
            tracker_info=t_info,
            tracker_arg=t_info["resolved_path"],
            model_source=model_source,
            dev_videos=dev_videos,
            video_metas=video_metas,
            detector_cfg=detector_cfg,
            preprocess_cfg=preprocess_cfg,
            device=device,
            use_half=use_half,
            agnostic_nms=part_a_agnostic,
            gmc_override=None,
            capture_videos=visual_capture_set,
        )
        part_a_runs.append(summary)
        if captures:
            part_a_captures[t_info["name"]] = captures

    advisory_ranking = rank_part_a_runs(part_a_runs)
    tracker_info_by_name = {t["name"]: t for t in available_trackers}

    # ------------------------------------------------------------------
    # BÖLÜM B1: agnostic_nms=True Ablasyonu (İlk K veya Tüm Adaylar)
    # ------------------------------------------------------------------
    part_b1_runs: list[dict[str, Any]] = []
    part_b1_captures: dict[str, dict[str, dict[str, Any]]] = {}

    if not skip_b1 and advisory_ranking:
        if args.ablation_all:
            selected_b1_names = [item["tracker_name"] for item in advisory_ranking]
        else:
            k = max(1, int(args.ablation_top_k))
            selected_b1_names = [item["tracker_name"] for item in advisory_ranking[:k]]

        top1_name = advisory_ranking[0]["tracker_name"]
        for t_name in selected_b1_names:
            t_info = tracker_info_by_name[t_name]
            run_id = f"{t_name}_agnostic"
            cap_set = {"dev_02_collision.mp4"} if (not args.skip_videos and t_name == top1_name) else set()
            summary, captures = run_tracker_suite(
                run_id=run_id,
                part="Bölüm B1 (Agnostic NMS)",
                tracker_info=t_info,
                tracker_arg=t_info["resolved_path"],
                model_source=model_source,
                dev_videos=dev_videos,
                video_metas=video_metas,
                detector_cfg=detector_cfg,
                preprocess_cfg=preprocess_cfg,
                device=device,
                use_half=use_half,
                agnostic_nms=True,
                gmc_override=None,
                capture_videos=cap_set,
            )
            part_b1_runs.append(summary)
            if captures:
                part_b1_captures[t_name] = captures

    # ------------------------------------------------------------------
    # BÖLÜM B2: Sabit CCTV Optimizasyonu (Aktif GMC olan tüm tracker'larda gmc_method: None)
    # ------------------------------------------------------------------
    part_b2_runs: list[dict[str, Any]] = []
    tmp_yaml_dir = out_dir / "_tmp_yamls"

    if not skip_b2:
        gmc_trackers = [
            t_info
            for t_info in available_trackers
            if t_info["has_active_gmc"]
            and any(
                r["tracker_name"] == t_info["name"] and r.get("status") == "ok"
                for r in part_a_runs
            )
        ]
        for t_info in gmc_trackers:
            no_gmc_yaml = create_no_gmc_yaml(t_info, tmp_yaml_dir)
            run_id = f"{t_info['name']}_nogmc"
            summary, _ = run_tracker_suite(
                run_id=run_id,
                part="Bölüm B2 (Sabit CCTV GMC=None)",
                tracker_info=t_info,
                tracker_arg=str(no_gmc_yaml),
                model_source=model_source,
                dev_videos=dev_videos,
                video_metas=video_metas,
                detector_cfg=detector_cfg,
                preprocess_cfg=preprocess_cfg,
                device=device,
                use_half=use_half,
                agnostic_nms=False,
                gmc_override="none",
                capture_videos=None,
            )
            part_b2_runs.append(summary)

    # ------------------------------------------------------------------
    # BÖLÜM C: Görsel Doğrulama Videoları & Opsiyonel Track CSV
    # ------------------------------------------------------------------
    rendered_videos: list[str] = []
    exported_csvs: list[str] = []

    if not args.skip_videos and advisory_ranking:
        print("\n" + "=" * 105)
        print("BÖLÜM C — İKİ GEÇİŞLİ GÖRSEL DOĞRULAMA VİDEOLARI (EK ÇIKARIM YAPILMADAN)")
        print("=" * 105)

        if args.video_trackers:
            vid_tracker_names = [
                Path(_normalize_tracker_spec(n)).stem
                for n in args.video_trackers
                if Path(_normalize_tracker_spec(n)).stem in part_a_captures
            ]
        else:
            vid_tracker_names = [
                item["tracker_name"]
                for item in advisory_ranking[:3]
                if item["tracker_name"] in part_a_captures
            ]

        for v_name in VISUAL_TARGET_VIDEOS:
            v_path = dev_dir / v_name
            if not v_path.is_file():
                continue
            panel_specs = [
                (t_name, part_a_captures[t_name][v_name])
                for t_name in vid_tracker_names
                if v_name in part_a_captures.get(t_name, {})
            ]
            if not panel_specs:
                continue
            out_vid = out_dir / f"compare_{v_path.stem}_top{len(panel_specs)}.mp4"
            saved = render_side_by_side_video(
                video_path=v_path,
                video_meta=video_metas[v_name],
                preprocess_cfg=preprocess_cfg,
                panel_specs=panel_specs,
                out_path=out_vid,
                panel_width=int(args.panel_width),
            )
            if saved is not None:
                rendered_videos.append(str(saved))
                print(f"  [VIDEO] Kaydedildi: {saved}")

        # dev_02_collision için agnostic_nms=False vs True 1x2 karşılaştırma klibi
        top1_name = advisory_ranking[0]["tracker_name"]
        col_name = "dev_02_collision.mp4"
        col_path = dev_dir / col_name
        if (
            col_path.is_file()
            and col_name in part_a_captures.get(top1_name, {})
            and col_name in part_b1_captures.get(top1_name, {})
        ):
            out_agn = out_dir / f"compare_dev_02_collision_{top1_name}_agnostic_nms.mp4"
            saved_agn = render_side_by_side_video(
                video_path=col_path,
                video_meta=video_metas[col_name],
                preprocess_cfg=preprocess_cfg,
                panel_specs=[
                    (f"{top1_name} (agnostic=False)", part_a_captures[top1_name][col_name]),
                    (f"{top1_name} (agnostic=True)", part_b1_captures[top1_name][col_name]),
                ],
                out_path=out_agn,
                panel_width=max(640, int(args.panel_width)),
            )
            if saved_agn is not None:
                rendered_videos.append(str(saved_agn))
                print(f"  [VIDEO] Kaydedildi: {saved_agn}")

    if args.save_tracks_csv and advisory_ranking:
        top1_name = advisory_ranking[0]["tracker_name"]
        csv_dir = out_dir / "tracks_csv"
        for v_name, payload in part_a_captures.get(top1_name, {}).items():
            out_csv = export_tracks_csv(
                payload,
                csv_dir / f"{Path(v_name).stem}_{top1_name}_tracks.csv",
            )
            exported_csvs.append(str(out_csv))
            print(f"  [CSV]   Örnek 12 sütunlu track tablosu kaydedildi: {out_csv}")

    # ------------------------------------------------------------------
    # Konsol Özeti + JSON / CSV Rapor Kaydı
    # ------------------------------------------------------------------
    print_summary_tables(
        hw_info=hw_info,
        detector_cfg=detector_cfg,
        preprocess_cfg=preprocess_cfg,
        part_a_runs=part_a_runs,
        part_b1_runs=part_b1_runs,
        part_b2_runs=part_b2_runs,
        advisory_ranking=advisory_ranking,
    )

    all_runs = part_a_runs + part_b1_runs + part_b2_runs
    summary_csv, per_video_csv = save_csv_reports(all_runs, out_dir)

    out_json = out_dir / "phase2b_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware_and_env": hw_info,
        "detector_config_from_yaml": detector_cfg,
        "preprocess_config_from_yaml": preprocess_cfg,
        "ultralytics_tracker_map_keys": supported_types,
        "discovered_trackers": available_trackers,
        "unavailable_trackers": unavailable_trackers,
        "advisory_ranking_part_a": advisory_ranking,
        "part_a_runs": part_a_runs,
        "part_b1_agnostic_nms_runs": part_b1_runs,
        "part_b2_no_gmc_runs": part_b2_runs,
        "rendered_videos": rendered_videos,
        "exported_track_csvs": exported_csvs,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n[JSON Kaydedildi] {out_json}")
    print(f"[CSV  Kaydedildi] {summary_csv}")
    print(f"[CSV  Kaydedildi] {per_video_csv}")
    if rendered_videos:
        print(f"[VİDEOLAR]        {len(rendered_videos)} adet karşılaştırma videosu -> {out_dir}")
    print("\nFAZ 2B TRACKER BENCHMARK TAMAMLANDI.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
