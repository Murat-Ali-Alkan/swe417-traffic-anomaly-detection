"""Katman 0 — Veri Hijyeni, Video Kalite Denetçisi ve Donmuş Kare Filtresi.

Bu modül, SWE 417 Project-9 kapsamında ham CCTV videolarını:
1. Ders teknik şartlarına (minimum 512x512 çözünürlük, >= 15.0 sn süre, geçerli FPS)
   ve kodlama hatası kaynaklı donmuş/tekrarlı kare oranına göre denetler (`inspect_video`).
2. Orijinal `.mp4` dosyalarını değiştirmeden veya kısaltmadan, çalışma zamanında
   donmuş kareleri atlayarak gerçek zaman damgası (`timestamp_sec`) ve zaman
   adımı (`dt`) üreten bellek dostu bir generator sunar (`iter_clean_frames`).

Referans:
    Proje/Codes/docs/phases/phase1-preprocess/design.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")

DEFAULT_PREPROCESS_CONFIG: dict[str, Any] = {
    "min_width": 512,
    "min_height": 512,
    "min_duration_sec": 15.0,
    "duplicate_diff_thresh": 0.02,
    "diff_resize_width": 320,
}


def load_preprocess_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """YAML konfigürasyon dosyasından `preprocess:` bloğunu okur.

    Dosya bulunamazsa veya bazı anahtarlar eksikse güvenli varsayılan değerleri
    (`512, 512, 15.0, 0.02, 320`) kullanır.

    Args:
        config_path: YAML ayar dosyasının yolu.

    Returns:
        Preprocess parametrelerini içeren sözlük.
    """
    cfg = dict(DEFAULT_PREPROCESS_CONFIG)
    path = Path(config_path)
    if not path.is_file():
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    preprocess_block = raw.get("preprocess")
    if isinstance(preprocess_block, dict):
        if "min_width" in preprocess_block and preprocess_block["min_width"] is not None:
            cfg["min_width"] = int(preprocess_block["min_width"])
        if "min_height" in preprocess_block and preprocess_block["min_height"] is not None:
            cfg["min_height"] = int(preprocess_block["min_height"])
        if (
            "min_duration_sec" in preprocess_block
            and preprocess_block["min_duration_sec"] is not None
        ):
            cfg["min_duration_sec"] = float(preprocess_block["min_duration_sec"])
        if (
            "duplicate_diff_thresh" in preprocess_block
            and preprocess_block["duplicate_diff_thresh"] is not None
        ):
            cfg["duplicate_diff_thresh"] = float(preprocess_block["duplicate_diff_thresh"])
        if (
            "diff_resize_width" in preprocess_block
            and preprocess_block["diff_resize_width"] is not None
        ):
            cfg["diff_resize_width"] = int(preprocess_block["diff_resize_width"])

    return cfg


def _to_diff_gray(frame: np.ndarray, resize_width: int) -> np.ndarray:
    """BGR kareyi gri tona çevirir ve gerekirse en-boy oranını koruyarak küçültür.

    Args:
        frame: Orijinal BGR görüntü (`H x W x 3`).
        resize_width: Fark hesabı için hedef maksimum genişlik (piksel).

    Returns:
        Küçültülmüş (veya orijinal genişlikte) 8-bit gri görüntü.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if resize_width > 0 and w > resize_width:
        new_h = max(1, int(round(h * (resize_width / float(w)))))
        gray = cv2.resize(gray, (resize_width, new_h), interpolation=cv2.INTER_AREA)
    return gray


def iter_clean_frames(
    video_path: str | Path,
    duplicate_diff_thresh: float = 0.02,
    diff_resize_width: int = 320,
) -> Iterator[tuple[int, float, float, np.ndarray]]:
    """Donmuş/tekrarlı kareleri çalışma zamanında filtreleyen bellek dostu generator.

    Orijinal `.mp4` dosyasına dokunmaz. Her kareyi son kabul edilen geçerli karenin
    küçültülmüş gri haliyle (`prev_gray`) karşılaştırır. Ortalama mutlak piksel
    farkı `duplicate_diff_thresh` altında kalan donmuş kareleri atlar; geçerli
    karelerde ise gerçek zaman damgası (`timestamp_sec = frame_idx / fps`) ve
    bir önceki geçerli kareden bu yana geçen gerçek süreyi (`dt`) döndürür.

    Args:
        video_path: Okunacak video dosyasının yolu.
        duplicate_diff_thresh: Ardışık gri kareler arası ortalama mutlak fark eşiği (0-255).
        diff_resize_width: Fark hesabı için gri görüntü küçültme genişliği (px).

    Yields:
        `(frame_idx, timestamp_sec, dt, frame)` dörtlüsü:
            - `frame_idx` (int): Orijinal videodaki 0-tabanlı kare indeksi.
            - `timestamp_sec` (float): `frame_idx / fps` cinsinden saniye damgası.
            - `dt` (float): Son kabul edilen geçerli kareden bu yana geçen süre (ilk karede `0.0`).
            - `frame` (np.ndarray): Orijinal çözünürlükte bozulmamış BGR görüntü.

    Raises:
        RuntimeError: Video dosyası açılamazsa, `fps <= 0` ise veya hiç kare okunamazsa.
    """
    path = Path(video_path)
    if not path.is_file():
        raise RuntimeError(f"Video dosyası bulunamadı: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Video dosyası açılamadı: {path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or np.isnan(fps):
            raise RuntimeError(f"Geçersiz FPS değeri ({fps}) tespit edildi: {path}")

        frame_idx = 0
        prev_gray: np.ndarray | None = None
        prev_t: float = 0.0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            curr_gray = _to_diff_gray(frame, diff_resize_width)

            if prev_gray is None:
                prev_gray = curr_gray
                prev_t = 0.0
                yield (frame_idx, 0.0, 0.0, frame)
            else:
                mean_diff = float(cv2.absdiff(curr_gray, prev_gray).mean())
                if mean_diff >= duplicate_diff_thresh:
                    timestamp_sec = frame_idx / fps
                    dt = timestamp_sec - prev_t
                    prev_gray = curr_gray
                    prev_t = timestamp_sec
                    yield (frame_idx, timestamp_sec, dt, frame)

            frame_idx += 1

        if frame_idx == 0:
            raise RuntimeError(f"Videodan hiçbir kare okunamadı: {path}")
    finally:
        cap.release()


def inspect_video(
    video_path: str | Path,
    config: dict[str, Any] | None = None,
    check_duplicates: bool = False,
) -> dict[str, Any]:
    """Tek bir video dosyasının teknik hijyen ve donmuş kare istatistiklerini denetler.

    Ders şartları (`min_width`, `min_height`, `min_duration_sec`) sağlanmasa bile
    exception fırlatmaz; `meets_spec=False` olarak raporlar.

    Args:
        video_path: Denetlenecek video dosyasının yolu.
        config: Preprocess parametre sözlüğü (`None` ise varsayılanlar yüklenir).
        check_duplicates: `True` ise tüm kareleri tarayarak donmuş kare ve fark
            dağılımı (`min_diff`, `p5_diff`, `median_diff`, `max_diff`) hesaplar.

    Returns:
        Video metadata ve denetim sonuçlarını içeren sözlük.
    """
    cfg = dict(DEFAULT_PREPROCESS_CONFIG)
    if config is not None:
        cfg.update(config)

    path = Path(video_path)
    size_mb = round(path.stat().st_size / (1024 * 1024), 2) if path.is_file() else 0.0

    result: dict[str, Any] = {
        "filename": path.name,
        "path": str(path),
        "ok": False,
        "error": None,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frames": 0,
        "duration_sec": 0.0,
        "size_mb": size_mb,
        "meets_spec": False,
        "valid_frames": None,
        "duplicate_frames": None,
        "duplicate_ratio_pct": None,
        "min_diff": None,
        "p5_diff": None,
        "median_diff": None,
        "max_diff": None,
    }

    if not path.is_file():
        result["error"] = "Dosya bulunamadı"
        return result

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            result["error"] = "VideoCapture açılamadı"
            return result

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        prop_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0.0 or np.isnan(fps):
            result["width"] = width
            result["height"] = height
            result["fps"] = fps
            result["frames"] = max(0, prop_frames)
            result["error"] = f"Geçersiz FPS: {fps}"
            return result

        if not check_duplicates:
            ret, first_frame = cap.read()
            if not ret or first_frame is None:
                result["error"] = "İlk kare okunamadı (bozuk video)"
                return result
            if width <= 0 or height <= 0:
                height, width = first_frame.shape[:2]

            frames = max(1, prop_frames)
            duration_sec = round(frames / fps, 2)
            meets_spec = (
                width >= int(cfg["min_width"])
                and height >= int(cfg["min_height"])
                and duration_sec >= float(cfg["min_duration_sec"])
            )

            result.update(
                {
                    "ok": True,
                    "width": width,
                    "height": height,
                    "fps": round(fps, 3),
                    "frames": frames,
                    "duration_sec": duration_sec,
                    "meets_spec": meets_spec,
                }
            )
            return result

        # check_duplicates=True: iter_clean_frames ile birebir aynı mantıkla tara
        thresh = float(cfg["duplicate_diff_thresh"])
        resize_w = int(cfg["diff_resize_width"])

        total_frames = 0
        valid_frames = 0
        duplicate_frames = 0
        prev_gray: np.ndarray | None = None
        diffs: list[float] = []

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if total_frames == 0 and (width <= 0 or height <= 0):
                height, width = frame.shape[:2]

            curr_gray = _to_diff_gray(frame, resize_w)
            if prev_gray is None:
                prev_gray = curr_gray
                valid_frames += 1
            else:
                mean_diff = float(cv2.absdiff(curr_gray, prev_gray).mean())
                diffs.append(mean_diff)
                if mean_diff < thresh:
                    duplicate_frames += 1
                else:
                    valid_frames += 1
                    prev_gray = curr_gray

            total_frames += 1

        if total_frames == 0:
            result["error"] = "Videodan hiçbir kare okunamadı"
            return result

        duration_sec = round(total_frames / fps, 2)
        meets_spec = (
            width >= int(cfg["min_width"])
            and height >= int(cfg["min_height"])
            and duration_sec >= float(cfg["min_duration_sec"])
        )
        dup_ratio_pct = round((duplicate_frames / total_frames) * 100.0, 2)

        if diffs:
            diffs_arr = np.asarray(diffs, dtype=np.float64)
            min_diff = round(float(np.min(diffs_arr)), 4)
            p5_diff = round(float(np.percentile(diffs_arr, 5)), 4)
            median_diff = round(float(np.median(diffs_arr)), 4)
            max_diff = round(float(np.max(diffs_arr)), 4)
        else:
            min_diff = 0.0
            p5_diff = 0.0
            median_diff = 0.0
            max_diff = 0.0

        result.update(
            {
                "ok": True,
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frames": total_frames,
                "duration_sec": duration_sec,
                "meets_spec": meets_spec,
                "valid_frames": valid_frames,
                "duplicate_frames": duplicate_frames,
                "duplicate_ratio_pct": dup_ratio_pct,
                "min_diff": min_diff,
                "p5_diff": p5_diff,
                "median_diff": median_diff,
                "max_diff": max_diff,
            }
        )
        return result
    finally:
        cap.release()


def _status_label(item: dict[str, Any]) -> str:
    """Video denetim sonucuna göre `[OK]`, `[UYARI]` veya `[HATA]` etiketi döndürür."""
    if not item.get("ok"):
        return "[HATA]"
    if not item.get("meets_spec"):
        return "[UYARI]"
    return "[OK]"


def _print_report_table(
    results: list[dict[str, Any]],
    target_dir: Path,
    cfg: dict[str, Any],
    check_duplicates: bool,
) -> None:
    """Terminalde hizalı, okunaklı özet tablo yazdırır."""
    print(f"\n=== KATMAN 0: VİDEO HİJYEN DENETİMİ ({target_dir}) ===")
    print(
        f"Şartlar: min_res={cfg['min_width']}x{cfg['min_height']} px | "
        f"min_duration={cfg['min_duration_sec']} sn | "
        f"duplicate_diff_thresh={cfg['duplicate_diff_thresh']} (@{cfg['diff_resize_width']}px)"
    )

    if check_duplicates:
        header = (
            f"{'Durum':<8} {'Dosya Adı':<36} {'Çözünürlük':<11} {'FPS':>6} "
            f"{'Süre(s)':>8} {'Kare':>6} {'Geçerli':>7} {'Donmuş(%)':>13} "
            f"{'min_d':>7} {'p5_d':>7} {'med_d':>7} {'max_d':>7}"
        )
    else:
        header = (
            f"{'Durum':<8} {'Dosya Adı':<36} {'Çözünürlük':<11} {'FPS':>6} "
            f"{'Süre(s)':>8} {'Kare':>6} {'Boyut(MB)':>10}"
        )

    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    ok_count = 0
    warn_count = 0
    err_count = 0

    for item in results:
        label = _status_label(item)
        if label == "[OK]":
            ok_count += 1
        elif label == "[UYARI]":
            warn_count += 1
        else:
            err_count += 1

        res_str = f"{item['width']}x{item['height']}"
        if not item.get("ok"):
            print(f"{label:<8} {item['filename']:<36} HATA: {item.get('error')}")
            continue

        if check_duplicates:
            dup_str = f"{item['duplicate_frames']} ({item['duplicate_ratio_pct']:.2f}%)"
            print(
                f"{label:<8} {item['filename']:<36} {res_str:<11} {item['fps']:>6.2f} "
                f"{item['duration_sec']:>8.2f} {item['frames']:>6d} {item['valid_frames']:>7d} "
                f"{dup_str:>13} {item['min_diff']:>7.3f} {item['p5_diff']:>7.3f} "
                f"{item['median_diff']:>7.3f} {item['max_diff']:>7.3f}"
            )
        else:
            print(
                f"{label:<8} {item['filename']:<36} {res_str:<11} {item['fps']:>6.2f} "
                f"{item['duration_sec']:>8.2f} {item['frames']:>6d} {item['size_mb']:>10.2f}"
            )

    print(sep)
    print(
        f"Toplam: {len(results)} video | [OK]: {ok_count} | "
        f"[UYARI]: {warn_count} | [HATA]: {err_count}\n"
    )


def _save_report(results: list[dict[str, Any]], save_path: Path) -> None:
    """Denetim sonuçlarını `.csv` veya `.json` formatında kaydeder."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = save_path.suffix.lower()
    if suffix == ".json":
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    elif suffix == ".csv":
        if not results:
            return
        fieldnames = list(results[0].keys())
        with save_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
    else:
        raise ValueError(f"Desteklenmeyen rapor uzantısı (yalnızca .csv veya .json): {save_path}")


def main(argv: list[str] | None = None) -> int:
    """CLI giriş noktası (`python -m src.preprocess`)."""
    parser = argparse.ArgumentParser(
        description="SWE 417 Project-9 — Katman 0 Video Hijyen ve Donmuş Kare Denetçisi"
    )
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Taranacak video klasörü (.mp4, .avi, .mov, .mkv)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="YAML konfigürasyon dosyası yolu (varsayılan: configs/default.yaml)",
    )
    parser.add_argument(
        "--check-duplicates",
        action="store_true",
        help="Donmuş/tekrarlı kare analizi ve fark istatistiklerini çalıştırır",
    )
    parser.add_argument(
        "--save-report",
        type=str,
        default=None,
        help="Raporun kaydedileceği opsiyonel dosya yolu (.csv veya .json)",
    )

    args = parser.parse_args(argv)
    target_dir = Path(args.dir)
    if not target_dir.is_dir():
        print(f"[HATA] Klasör bulunamadı: {target_dir}", file=sys.stderr)
        return 1

    cfg = load_preprocess_config(args.config)
    video_files = sorted(
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        print(f"[HATA] Klasörde desteklenen video dosyası bulunamadı: {target_dir}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    for vf in video_files:
        res = inspect_video(vf, config=cfg, check_duplicates=args.check_duplicates)
        results.append(res)

    _print_report_table(results, target_dir, cfg, args.check_duplicates)

    if args.save_report:
        report_path = Path(args.save_report)
        _save_report(results, report_path)
        print(f"Rapor kaydedildi: {report_path}")

    has_error = any(not r.get("ok", False) for r in results)
    return 1 if has_error else 0


if __name__ == "__main__":
    sys.exit(main())
