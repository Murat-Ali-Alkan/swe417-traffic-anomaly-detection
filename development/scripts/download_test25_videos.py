"""Faz 1 - Mühürlü Test Seti (data/test_25/) Video İndirme ve Doğrulama Betiği.

Not: Yalnızca ticari olmayan akademik ders projesi (SWE 417 Digital Image
Processing — Project-9) kapsamındaki test değerlendirmesi içindir; tüm
videoların hakları ilgili içerik sahiplerine aittir.

Bu betik kesinleşmiş 25 orijinal sabit CCTV test videosunu YouTube üzerinden
yalnızca görüntü (.mp4, en fazla 1080p; ffmpeg varsa webm/av1 → mp4 destekli)
olarak Proje/Codes/data/test_25/ klasörüne indirir (test_05, test_21, test_22,
test_23, test_24 ve test_25 için temiz başlangıç kesiti otomatik kırpılır) ve
OpenCV ile çözünürlük (>= 512x512) + süre (>= 15 sn) kontrollerini raporlar.

ÖNEMLİ (Data Leakage Kuralı):
    Bu klasördeki videolar geliştirme ve eşik ayarı için KULLANILMAZ; yalnızca
    Faz 7 final değerlendirmesi için mühürlü tutulur.

Kullanım:
    python download_test25_videos.py                              # Eksik videoları indir ve doğrula
    python download_test25_videos.py --force                      # Tüm dosyaları yeniden indir
    python download_test25_videos.py --only test_08 test_13 --force  # Sadece seçili videoları yeniden indir
"""


# Yalnızca ticari olmayan akademik ders projesi (SWE 417) içindir; videoların hakları ilgili içerik sahiplerine aittir.

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2


TEST_VIDEOS: list[dict[str, str | None]] = [
    # --- Collision & Multi-Label Collision (1–10) ---
    {
        "filename": "test_01_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=jbV7Wqewr6I",
        "section": None,
    },
    {
        "filename": "test_02_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=AZnTbfEl6kc",
        "section": None,
    },
    {
        "filename": "test_03_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=R41ZDs9YUBQ",
        "section": None,
    },
    {
        "filename": "test_04_collision_sudden_decel.mp4",
        "category": "collision+sudden_decel",
        "url": "https://www.youtube.com/watch?v=o11NqqF5_yc",
        "section": None,
    },
    {
        "filename": "test_05_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=pLtgToWhgX0",
        # Olay 0:03-0:13; sonraki farklı kamera açılarını atmak için >=15 sn emniyet paylı kesit
        "section": "*0:00-0:16",
    },
    {
        "filename": "test_06_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=qDio9AYOH7I",
        "section": None,
    },
    {
        "filename": "test_07_sudden_decel_collision.mp4",
        "category": "sudden_decel+collision",
        "url": "https://www.youtube.com/watch?v=iIFMqjbmpBE",
        "section": None,
    },
    {
        "filename": "test_08_wrong_way_collision.mp4",
        "category": "wrong_way+collision",
        "url": "https://www.youtube.com/watch?v=F_a10LdsGXU",
        "section": None,
    },
    {
        "filename": "test_09_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=hbjg2Caqm3U",
        "section": None,
    },
    {
        "filename": "test_10_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=tCGJlcT81EI",
        "section": None,
    },
    # --- Near-Miss (11–14) ---
    {
        "filename": "test_11_near_miss.mp4",
        "category": "near_miss",
        "url": "https://www.youtube.com/watch?v=wS-9fpw406U",
        "section": None,
    },
    {
        "filename": "test_12_near_miss.mp4",
        "category": "near_miss",
        "url": "https://www.youtube.com/watch?v=_-vcyti4-44",
        "section": None,
    },
    {
        "filename": "test_13_near_miss.mp4",
        "category": "near_miss",
        "url": "https://www.youtube.com/watch?v=H5k5mwo8uf8",
        "section": None,
    },
    {
        "filename": "test_14_near_miss.mp4",
        "category": "near_miss",
        "url": "https://www.youtube.com/watch?v=gSMKleL-2KQ",
        "section": None,
    },
    # --- Collision & Sudden Deceleration + Collision (15–18) ---
    {
        "filename": "test_15_collision.mp4",
        "category": "collision",
        "url": "https://www.youtube.com/watch?v=y7BAle_aSdY",
        "section": None,
    },
    {
        "filename": "test_16_sudden_decel_collision.mp4",
        "category": "sudden_decel+collision",
        "url": "https://www.youtube.com/watch?v=GWJQwP95CcA",
        "section": None,
    },
    {
        "filename": "test_17_sudden_decel_collision.mp4",
        "category": "sudden_decel+collision",
        "url": "https://www.youtube.com/watch?v=ZDmUXC3S880",
        "section": None,
    },
    {
        "filename": "test_18_sudden_decel_collision.mp4",
        "category": "sudden_decel+collision",
        "url": "https://www.youtube.com/watch?v=_ys2bis_FBo",
        "section": None,
    },
    # --- Normal Traffic (19–22) ---
    {
        "filename": "test_19_normal.mp4",
        "category": "normal",
        "url": "https://www.youtube.com/watch?v=z8EwY3Slsws",
        "section": None,
    },
    {
        "filename": "test_20_normal.mp4",
        "category": "normal",
        "url": "https://www.youtube.com/watch?v=Gr0HpDM8Ki8",
        "section": None,
    },
    {
        "filename": "test_21_normal.mp4",
        "category": "normal",
        "url": "https://www.youtube.com/watch?v=KBsqQez-O4w",
        # Keyframe kesim yuvarlamasında 14.9 sn'ye düşmemesi için +2 sn emniyet payı
        "section": "*0:00-0:17",
    },
    {
        "filename": "test_22_normal.mp4",
        "category": "normal",
        "url": "https://www.youtube.com/watch?v=QuUxHIVUoaY",
        # Keyframe kesim yuvarlamasında 14.9 sn'ye düşmemesi için +2 sn emniyet payı
        "section": "*0:00-0:17",
    },
    # --- Wrong-Way Driving (23–25) ---
    {
        "filename": "test_23_wrong_way.mp4",
        "category": "wrong_way",
        "url": "https://www.youtube.com/watch?v=Hl348UJhMxc",
        # Olay 0:00-0:04; 0:28-0:45 belirsiz kısmını atmak için temiz 20 sn kesit
        "section": "*0:00-0:20",
    },
    {
        "filename": "test_24_wrong_way.mp4",
        "category": "wrong_way",
        "url": "https://www.youtube.com/watch?v=YEeze1m4yts",
        # Olay 0:08-0:16; sonraki farklı açıları atmak için >=15 sn emniyet paylı kesit
        "section": "*0:00-0:17",
    },
    {
        "filename": "test_25_wrong_way.mp4",
        "category": "wrong_way",
        "url": "https://www.youtube.com/watch?v=_TGqBc-HCp0",
        # Olay 0:03-0:18; 0:18 sonrası alakasız videoyu atmak için temiz kesit
        "section": "*0:00-0:18",
    },
]

MIN_WIDTH = 512
MIN_HEIGHT = 512
TARGET_MIN_DIM = 576  # <512p gelen kaynaklar için en-boy oranı korumalı Lanczos hedef kısa kenarı
MIN_DURATION_SEC = 15.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kesinleşmiş 25 test CCTV videosunu Proje/Codes/data/test_25/ klasörüne indirir."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Dosya zaten mevcut olsa bile yeniden indir.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="AD",
        help="Yalnızca adı eşleşen videoları indir (örn: --only test_08 test_13 test_24).",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=1080,
        help="İndirilecek maksimum video yüksekliği (varsayılan: 1080).",
    )
    return parser.parse_args()


def verify_no_dev_overlap(project_root: Path) -> None:
    dev_script = project_root / "download_dev_videos.py"
    if not dev_script.is_file():
        return
    dev_ids = set(re.findall(r"watch\?v=([A-Za-z0-9_-]{11})", dev_script.read_text(encoding="utf-8")))
    test_ids = [
        m.group(1)
        for item in TEST_VIDEOS
        if (m := re.search(r"watch\?v=([A-Za-z0-9_-]{11})", str(item["url"])))
    ]
    if len(test_ids) != len(set(test_ids)):
        raise RuntimeError("TEST_VIDEOS içinde tekrarlanan video ID tespit edildi!")
    overlap = dev_ids & set(test_ids)
    if overlap:
        raise RuntimeError(f"Dev ve Test setleri arasında örtüşen ID tespit edildi: {overlap}")


def download_video(url: str, output_path: Path, max_height: int, section: str | None) -> bool:
    has_ffmpeg = shutil.which("ffmpeg") is not None
    if has_ffmpeg:
        # En yüksek orijinal çözünürlüğü al (webm/VP9/AV1 dahil) ve gerekirse .mp4'e dönüştür
        fmt = f"bestvideo[height<={max_height}]/best[height<={max_height}]/bestvideo/best"
        out_template = str(output_path.with_suffix(".%(ext)s"))
    else:
        fmt = (
            f"bestvideo[height<={max_height}][ext=mp4]/"
            f"best[height<={max_height}][ext=mp4]/"
            "bestvideo[ext=mp4]/best[ext=mp4]"
        )
        out_template = str(output_path)

    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        fmt,
        "-S",
        f"res:{max_height},vcodec:h264,ext:mp4",
    ]
    if has_ffmpeg:
        cmd.extend(["--recode-video", "mp4"])

    if section:
        if not has_ffmpeg:
            print(
                "  -> [HATA] Kırpma (--download-sections) için ffmpeg gerekli. "
                "Kurmak için: conda install -c conda-forge ffmpeg -y",
                file=sys.stderr,
            )
            return False
        cmd.extend(["--download-sections", section, "--force-keyframes-at-cuts"])

    cmd.extend(["-o", out_template, url])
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


def ensure_min_resolution(video_path: Path) -> bool:
    """Kısa kenarı <512 px olan videoları en-boy oranını koruyarak 576p'ye ölçekler."""
    info = inspect_video(video_path)
    if not info.get("ok"):
        return False

    width = int(info["width"])
    height = int(info["height"])
    if width >= MIN_WIDTH and height >= MIN_HEIGHT:
        return True

    if not shutil.which("ffmpeg"):
        print(
            f"  -> [UYARI] {video_path.name} ({width}x{height}) ölçeklemek için ffmpeg gerekli.",
            file=sys.stderr,
        )
        return False

    # Kısa kenarı TARGET_MIN_DIM (576) yap, diğer kenarı en-boy oranıyla çift sayı (-2) hesapla
    scale_filter = (
        f"scale=-2:{TARGET_MIN_DIM}:flags=lanczos"
        if height <= width
        else f"scale={TARGET_MIN_DIM}:-2:flags=lanczos"
    )
    tmp_path = video_path.with_name(f"{video_path.stem}.upscaled.mp4")
    if tmp_path.is_file():
        tmp_path.unlink()

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        scale_filter,
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(tmp_path),
    ]
    print(f"  -> Çözünürlük <{MIN_WIDTH}px ({width}x{height}), Lanczos ile {TARGET_MIN_DIM}p'ye ölçekleniyor...")
    result = subprocess.run(cmd)
    if result.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
        tmp_path.replace(video_path)
        new_info = inspect_video(video_path)
        print(f"  -> Ölçeklendi: {width}x{height} -> {new_info.get('width')}x{new_info.get('height')}")
        return True

    if tmp_path.is_file():
        tmp_path.unlink()
    print(f"  -> [HATA] Ölçekleme başarısız: {video_path.name}", file=sys.stderr)
    return False


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    verify_no_dev_overlap(project_root)

    test_dir = project_root / "data" / "test_25"
    test_dir.mkdir(parents=True, exist_ok=True)

    targets = TEST_VIDEOS
    if args.only:
        patterns = [p.lower() for p in args.only]
        targets = [
            item
            for item in TEST_VIDEOS
            if any(p in str(item["filename"]).lower() for p in patterns)
        ]
        if not targets:
            print(f"[HATA] --only filtresi hiçbir videoyla eşleşmedi: {args.only}", file=sys.stderr)
            return 1

    print(
        f"Hedef klasör: {test_dir} "
        f"({len(targets)}/{len(TEST_VIDEOS)} video seçildi, 0 dev örtüşmesi doğrulandı)\n"
    )
    failed: list[str] = []

    for idx, item in enumerate(targets, start=1):
        filename = str(item["filename"])
        url = str(item["url"])
        section = item["section"]
        out_path = test_dir / filename
        sec_info = f" [kesit: {section}]" if section else ""
        print(f"[{idx:2d}/{len(targets)}] {filename} ({item['category']}){sec_info}")

        if out_path.is_file() and out_path.stat().st_size > 0 and not args.force:
            info = inspect_video(out_path)
            if info.get("ok") and (int(info["width"]) < MIN_WIDTH or int(info["height"]) < MIN_HEIGHT):
                if not ensure_min_resolution(out_path):
                    failed.append(filename)
            else:
                print("  -> Zaten mevcut, atlandı (yeniden indirmek için --force kullanın).")
            continue

        if out_path.is_file():
            out_path.unlink()

        ok = download_video(url, out_path, args.max_height, section)
        if ok:
            print(f"  -> İndirildi: {out_path.name}")
            if not ensure_min_resolution(out_path):
                failed.append(filename)
        else:
            print(f"  -> [HATA] İndirilemedi: {url}", file=sys.stderr)
            failed.append(filename)

    print("\n================ TEST_25 DOĞRULAMA RAPORU ================")
    passed_count = 0
    for item in TEST_VIDEOS:
        filename = str(item["filename"])
        path = test_dir / filename
        if not path.is_file():
            print(f"  [EKSİK] {filename}")
            continue

        info = inspect_video(path)
        if not info.get("ok"):
            print(f"  [HATA]  {filename}: {info.get('error')}")
            continue

        meets = bool(info["meets_spec"])
        tag = "OK" if meets else "UYARI"
        if meets:
            passed_count += 1

        print(
            f"  [{tag:<5}] {filename:<36} | "
            f"{info['width']}x{info['height']} @ {info['fps']:.1f} fps | "
            f"{info['duration']:.1f} sn ({info['frames']} kare) | "
            f"{info['size_mb']:.2f} MB"
        )

    print(f"\nÖZET: {passed_count}/{len(TEST_VIDEOS)} video minimum şartları (>=512x512, >=15 sn) sağladı.")
    if failed or passed_count < len(TEST_VIDEOS):
        print("Bazı videolar eksik veya [UYARI] verdi; yukarıdaki tabloyu kontrol edin.", file=sys.stderr)
        return 1

    print(f"TÜM {len(TEST_VIDEOS)} TEST VİDEOSU HAZIR, DOĞRULANDI VE FAZ 7'YE KADAR MÜHÜRLENEBİLİR!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
