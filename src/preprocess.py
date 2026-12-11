"""Katman 0 — Merkezi YAML Okuyucu, Video Okuma ve Donmuş Kare Filtresi (`src/preprocess.py`)."""

from pathlib import Path
import cv2
import numpy as np
import yaml

DEFAULT_YAML = Path(__file__).with_name("default.yaml")


def load_config(section=None, config_path=None):
    """`src/default.yaml` ayar dosyasını (veya istenen bölümünü) okur."""
    path = Path(config_path) if config_path and Path(config_path).is_file() else DEFAULT_YAML
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return raw.get(section, {}) if section else raw


def load_preprocess_config(config_path=None):
    return load_config("preprocess", config_path)


def _to_small_gray(frame, resize_width):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if resize_width > 0 and w > resize_width:
        gray = cv2.resize(gray, (resize_width, max(1, round(h * resize_width / w))), interpolation=cv2.INTER_AREA)
    return gray


def iter_clean_frames(video_path, duplicate_diff_thresh=0.02, diff_resize_width=320):
    """Donmuş kareleri `cv2.absdiff` ile atlayarak `(frame_idx, t_sec, dt, frame)` üretir."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or np.isnan(fps):
            raise RuntimeError(f"Geçersiz FPS ({fps}): {video_path}")

        frame_idx, prev_gray, prev_t = 0, None, 0.0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            curr_gray = _to_small_gray(frame, diff_resize_width)
            if prev_gray is None:
                prev_gray, prev_t = curr_gray, 0.0
                yield frame_idx, 0.0, 0.0, frame
            # [DONMUS KARE FILTRESI] Ardışık gri kare farkı eşik altındaysa donmuş kareyi atla
            elif float(cv2.absdiff(curr_gray, prev_gray).mean()) >= duplicate_diff_thresh:
                t_sec = frame_idx / fps
                dt = t_sec - prev_t
                prev_gray, prev_t = curr_gray, t_sec
                yield frame_idx, t_sec, dt, frame
            frame_idx += 1

        if frame_idx == 0:
            raise RuntimeError(f"Videodan kare okunamadı: {video_path}")
    finally:
        cap.release()


def inspect_video(video_path, config=None, check_duplicates=False):
    """Video çözünürlüğü, FPS, kare sayısı ve süresini okur."""
    path = Path(video_path)
    if not path.is_file():
        return {"ok": False, "error": "Dosya bulunamadı", "filename": path.name}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return {"ok": False, "error": "Video açılamadı", "filename": path.name}
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, frames = float(cap.get(cv2.CAP_PROP_FPS)), max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, first = cap.read()
        if not ok or first is None or fps <= 0 or np.isnan(fps):
            return {"ok": False, "error": "Geçersiz video veya FPS", "filename": path.name}
        if w <= 0 or h <= 0:
            h, w = first.shape[:2]
        return {
            "ok": True, "filename": path.name, "width": w, "height": h,
            "fps": round(fps, 3), "frames": frames, "frame_count": frames,
            "duration_sec": round(frames / fps, 2),
        }
    finally:
        cap.release()
