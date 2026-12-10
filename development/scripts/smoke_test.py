"""Faz 0 - Ortam ve Donanım Doğrulama (Smoke Test) Betiği.

Bu betik aşağıdaki adımları sırasıyla doğrular:
1. Python sürümü, PyTorch sürümü, aktif cihaz seçimi (CUDA / MPS / CPU),
   varsa GPU adı ve toplam VRAM (GB).
2. Temel proje paketlerinin (cv2, numpy, scipy, sklearn, pandas, matplotlib,
   yaml, ultralytics, supervision, lap) import edilmesi ve sürümleri.
3. Ultralytics içerisinde bytetrack.yaml, tracktrack.yaml ve botsort.yaml
   konfigürasyon dosyalarının erişilebilir olması.
4. yolo26s.pt modelinin yüklenip seçilen cihazda (CUDA ise FP16/half=True ve
   peak VRAM ölçümüyle; MPS veya CPU ise FP32/half=False ile) sentetik
   640x640 (np.zeros) tek karede örnek çıkarım yapması ve süre (ms) ölçümü.

Başarılıysa "FAZ 0 SMOKE TEST BASARILI" yazdırır ve exit code 0 ile çıkar;
herhangi bir hata durumunda net hata mesajı basarak exit code 1 ile çıkar.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
from pathlib import Path
import sys
import time


REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("yaml", "PyYAML"),
    ("ultralytics", "ultralytics"),
    ("supervision", "supervision"),
    ("lap", "lap"),
]

TRACKER_CONFIGS: list[str] = [
    "bytetrack.yaml",
    "tracktrack.yaml",
    "botsort.yaml",
]

VALID_DEVICES: tuple[str, ...] = ("auto", "cuda", "mps", "cpu")


def _get_package_version(module: object, dist_name: str) -> str:
    version = getattr(module, "__version__", None)
    if version:
        return str(version)
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_default_device_from_config() -> str:
    config_path = Path(__file__).resolve().parents[2] / "src" / "default.yaml"
    if not config_path.is_file():
        return "auto"
    try:
        import yaml

        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        device = str(cfg.get("detector", {}).get("device", "auto")).strip().lower()
        return device if device in VALID_DEVICES else "auto"
    except Exception:
        return "auto"


def parse_args() -> argparse.Namespace:
    default_device = _load_default_device_from_config()
    parser = argparse.ArgumentParser(
        description="Faz 0 - Ortam ve Donanım Doğrulama (Smoke Test)"
    )
    parser.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default=default_device,
        help=(
            "Çalıştırma cihazı seçimi: {auto,cuda,mps,cpu} "
            f"(varsayılan: configs/default.yaml -> '{default_device}')"
        ),
    )
    return parser.parse_args()


def check_python_and_resolve_device(requested_device: str) -> tuple[str, bool]:
    print("=== 1. Python, PyTorch ve Cihaz (CUDA / MPS / CPU) Kontrolü ===")
    print(f"Python Sürümü   : {sys.version.split()[0]}")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (torch) paketi bulunamadı. Lütfen PyTorch kurulumunu tamamlayın."
        ) from exc

    cuda_available = torch.cuda.is_available()
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )

    print(f"PyTorch Sürümü  : {torch.__version__}")
    print(f"CUDA Durumu     : {cuda_available} (CUDA build: {torch.version.cuda})")
    print(f"MPS Durumu      : {mps_available}")
    print(f"İstenen Cihaz   : {requested_device}")

    if requested_device == "auto":
        if cuda_available:
            resolved_device = "cuda"
        elif mps_available:
            resolved_device = "mps"
        else:
            print("GPU bulunamadı, CPU (FP32) modunda devam ediliyor...")
            resolved_device = "cpu"
    elif requested_device == "cuda":
        if cuda_available:
            resolved_device = "cuda"
        else:
            print("GPU bulunamadı, CPU (FP32) modunda devam ediliyor...")
            resolved_device = "cpu"
    elif requested_device == "mps":
        if mps_available:
            resolved_device = "mps"
        else:
            print("GPU bulunamadı, CPU (FP32) modunda devam ediliyor...")
            resolved_device = "cpu"
    else:
        resolved_device = "cpu"

    use_half = resolved_device == "cuda"
    precision_label = "FP16 (half=True)" if use_half else "FP32 (half=False)"
    print(f"Seçilen Cihaz   : {resolved_device} [{precision_label}]")

    if resolved_device == "cuda":
        device_idx = 0
        gpu_name = torch.cuda.get_device_name(device_idx)
        props = torch.cuda.get_device_properties(device_idx)
        total_vram_gb = props.total_memory / (1024**3)
        print(f"GPU Adı         : {gpu_name}")
        print(f"Toplam VRAM     : {total_vram_gb:.2f} GB")

    print()
    return resolved_device, use_half


def check_required_packages() -> None:
    print("=== 2. Temel Paket Import ve Sürüm Kontrolü ===")
    missing: list[str] = []

    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = _get_package_version(mod, dist_name)
            print(f"  [OK] {import_name:<12} ({dist_name}): v{version}")
        except Exception as exc:
            print(f"  [HATA] {import_name:<12} ({dist_name}) import edilemedi: {exc}")
            missing.append(f"{import_name} ({dist_name})")

    if missing:
        raise RuntimeError(
            f"Eksik veya hatalı paketler tespit edildi: {', '.join(missing)}"
        )
    print()


def check_tracker_configs() -> None:
    print("=== 3. Ultralytics Tracker Konfigürasyon Kontrolü ===")
    import ultralytics
    from ultralytics.utils.checks import check_yaml

    trackers_dir = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers"

    for cfg_name in TRACKER_CONFIGS:
        candidate_path = trackers_dir / cfg_name
        if candidate_path.is_file():
            resolved = candidate_path
        else:
            try:
                resolved = Path(check_yaml(cfg_name))
            except Exception as exc:
                raise RuntimeError(
                    f"Tracker konfigürasyon dosyası bulunamadı veya erişilemedi: {cfg_name}"
                ) from exc

            if not resolved.is_file():
                raise RuntimeError(
                    f"Tracker konfigürasyon dosyası mevcut değil: {cfg_name} -> {resolved}"
                )

        print(f"  [OK] {cfg_name:<16} -> {resolved}")
    print()


def check_yolo26_inference(device: str, use_half: bool) -> None:
    precision_str = "FP16" if use_half else "FP32"
    print(f"=== 4. YOLO26s ({device.upper()} + {precision_str}) Sentetik Çıkarım Testi ===")
    import numpy as np
    import torch
    from ultralytics import YOLO

    model_name = "yolo26s.pt"
    synthetic_frame = np.zeros((640, 640, 3), dtype=np.uint8)

    try:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

        print(f"Model yükleniyor: {model_name} ...")
        model = YOLO(model_name)

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        results = model.predict(
            source=synthetic_frame,
            imgsz=640,
            conf=0.20,
            iou=0.70,
            half=use_half,
            device=device,
            verbose=False,
        )

        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        num_boxes = len(results[0].boxes) if results else 0

        print(f"  [OK] Çıkarım tamamlandı (tespit sayısı: {num_boxes})")
        print(
            f"  [OK] Çıkarım Süresi (1 kare, 640x640, {device.upper()}, {precision_str}): "
            f"{elapsed_ms:.2f} ms"
        )

        if device == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
            peak_vram_gb = peak_vram_mb / 1024.0
            print(
                f"  [OK] Peak VRAM Kullanımı                          : "
                f"{peak_vram_mb:.2f} MB ({peak_vram_gb:.3f} GB)"
            )
        print()
    except Exception as exc:
        raise RuntimeError(
            f"{model_name} {device.upper()} + {precision_str} sentetik çıkarım testi başarısız oldu: {exc}"
        ) from exc


def main() -> int:
    try:
        args = parse_args()
        resolved_device, use_half = check_python_and_resolve_device(args.device)
        check_required_packages()
        check_tracker_configs()
        check_yolo26_inference(resolved_device, use_half)
    except Exception as exc:
        print(f"\n[FAZ 0 SMOKE TEST HATASI] {exc}", file=sys.stderr)
        return 1

    print("FAZ 0 SMOKE TEST BASARILI")
    return 0


if __name__ == "__main__":
    sys.exit(main())
