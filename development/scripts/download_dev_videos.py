"""Faz 1 - Geliştirme Mini-Seti (data/dev/) Video İndirme ve Doğrulama Betiği.

Bu betik onaylanan 6 sabit CCTV kavşak geliştirme videosunu YouTube üzerinden
yalnızca görüntü (.mp4, en fazla 1080p, ffmpeg birleştirmesi gerekmeden)
Proje/Codes/data/dev/ klasörüne indirir ve ardından OpenCV ile çözünürlük
(>= 512x512) ve süre (>= 15 sn) kontrollerini raporlar.

Kullanım:
    python download_dev_videos.py           # Eksik videoları indir ve doğrula
    python download_dev_videos.py --force   # Mevcut dosyaları yeniden indir
"""


# Yalnızca ticari olmayan akademik ders projesi (SWE 417) içindir; videoların hakları ilgili içerik sahiplerine aittir.


from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2


DEV_VIDEOS: list[dict[str, str]] = [
    {
        "filename": "dev_01_normal.mp4",
        "category": "normal",
        "url": "https://www.youtube.com/watch?v=eO19UTm93GQ",
    },
    {
        "filename": "dev_02_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=HIe5NquMxBw",
    },
    {
        "filename": "dev_03_nearmiss.mp4",
        "category": "near_miss",
        "url": "https://www.youtube.com/watch?v=zP_zhjyYzUI",
    },
    {
        "filename": "dev_04_wrongway.mp4",
        "category": "wrong_way",
        "url": "https://www.youtube.com/watch?v=-McnpD6e7lA",
    },
    {
        "filename": "dev_05_decel.mp4",
        "category": "sudden_decel",
        "url": "https://www.youtube.com/watch?v=rD_Y3-tzslU",
    },
    {
        "filename": "dev_06_dark.mp4",
        "category": "dark_stress",
        "url": "https://www.youtube.com/watch?v=3vCSD_ZDFII",
    },
]

MIN_WIDTH = 512
MIN_HEIGHT = 512
MIN_DURATION_SEC = 15.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Onaylı 6 dev CCTV videosunu Proje/Codes/data/dev/ klasörüne indirir."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Dosya zaten mevcut olsa bile yeniden indir.",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=1080,
        help="İndirilecek maksimum video yüksekliği (varsayılan: 1080).",
    )
    return parser.parse_args()


def download_video(url: str, output_path: Path, max_height: int) -> bool:
    fmt = (
        f"bestvideo[height<={max_height}][ext=mp4]/"
        f"best[height<={max_height}][ext=mp4]/"
        "bestvideo[ext=mp4]/best[ext=mp4]"
    )
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        fmt,
        "-o",
        str(output_path),
        url,
    ]
    result = subprocess.run(cmd)
    return result.returncode == 0 and output_path.is_file() and output_path.stat().st_size > 0


def inspect_video(video_path: Path) -> dict[str, object]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "error": "Video açılamadı"}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = frames / fps if fps > 0 else 0.0
    size_mb = video_path.stat().st_size / (1024 * 1024)
    meets_spec = width >= MIN_WIDTH and height >= MIN_HEIGHT and duration >= MIN_DURATION_SEC

    return {
        "ok": True,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "duration": duration,
        "size_mb": size_mb,
        "meets_spec": meets_spec,
    }


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    dev_dir = project_root / "data" / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)

    print(f"Hedef klasör: {dev_dir}\n")
    failed: list[str] = []

    for idx, item in enumerate(DEV_VIDEOS, start=1):
        filename = item["filename"]
        out_path = dev_dir / filename
        print(f"[{idx}/{len(DEV_VIDEOS)}] {filename} ({item['category']})")

        if out_path.is_file() and out_path.stat().st_size > 0 and not args.force:
            print("  -> Zaten mevcut, atlandı (yeniden indirmek için --force kullanın).")
            continue

        if out_path.is_file():
            out_path.unlink()

        ok = download_video(item["url"], out_path, args.max_height)
        if ok:
            print(f"  -> İndirildi: {out_path.name}")
        else:
            print(f"  -> [HATA] İndirilemedi: {item['url']}", file=sys.stderr)
            failed.append(filename)

    print("\n================ DEV SET DOĞRULAMA RAPORU ================")
    all_valid = True
    for item in DEV_VIDEOS:
        path = dev_dir / item["filename"]
        if not path.is_file():
            print(f"  [EKSİK] {item['filename']}")
            all_valid = False
            continue

        info = inspect_video(path)
        if not info.get("ok"):
            print(f"  [HATA]  {item['filename']}: {info.get('error')}")
            all_valid = False
            continue

        tag = "OK" if info["meets_spec"] else "UYARI"
        if not info["meets_spec"]:
            all_valid = False

        print(
            f"  [{tag:<5}] {item['filename']:<22} | "
            f"{info['width']}x{info['height']} @ {info['fps']:.1f} fps | "
            f"{info['duration']:.1f} sn ({info['frames']} kare) | "
            f"{info['size_mb']:.2f} MB"
        )

    if failed or not all_valid:
        print("\nBazı videolar eksik veya minimum şartları sağlamıyor.", file=sys.stderr)
        return 1

    print("\nTÜM 6 DEV VİDEOSU HAZIR VE DOĞRULANDI!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
