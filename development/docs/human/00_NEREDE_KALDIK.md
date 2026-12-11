# En Son Nerede Kaldık? (Ortak Ekip Panosu)

> **Amaç:** Ekibin herhangi bir üyesi projeye döndüğünde **1 dakikada** ortak hedefi, milestone durumunu ve kimin ne üzerinde çalıştığını görsün. *(Detaylı görev/Scope panosu: [04_TASK_BOARD.md](../agent/04_TASK_BOARD.md) | Kişisel handoff'lar: `docs/agent/handoffs/`)*

## Proje Özeti & Aktif Milestone
- **Son Güncelleme:** 2026-12-05
- **Aktif Sürüm / Faz:** Faz 6 (`src/anomalies.py` 4-sınıf motor `REVIEW`) → Faz 7 — Mühürlü `data/test_25/` Tek Seferlik Değerlendirme (`src/eval.py`)
- **Ortak Hedef:** Katman 0–5B (`preprocess` → `detect_track` → `kinematics` → `roi` → 4-sınıf `anomalies` + lokal Farnebäck/Sobel/OSD) ve sunum kalitesinde demo defteri `data/dev/` üzerinde tamamlandı; DoD kapanışı (`smoke_test.py`) ardından Faz 7 değerlendirmeye geçilecek.

## Ekip Özeti (Tek Bakışta)
| Geliştirici | Son Tamamlanan | Aktif Odak / Sıradaki Adım | Handoff |
|---|---|---|---|
| `@mur` | Faz 6 Layer 5B (`near_miss`, `collision`, `blind_dip`, lokal Farnebäck/Sobel & OSD) + sunum demo defteri (`07_phase6_all_anomalies_demo.ipynb`) — 6/6 `dev` klibinde görsel doğrulandı | `smoke_test.py` DoD kapanışı (`3.1`–`6.1`) → Faz 7 `src/eval.py` tasarımı (`⛔ data/test_25/` onay kapısı) | [HANDOFF_mur.md](../agent/handoffs/HANDOFF_mur.md) |
| `@cey` | Ekip handoff yuvası hazırlandı | Yerel `.agent-me` (`cey`) + `smoke_test.py` → `04_TASK_BOARD.md`'den görev üstlenme | [HANDOFF_cey.md](../agent/handoffs/HANDOFF_cey.md) |
| `@sud` | Ekip handoff yuvası hazırlandı | Yerel `.agent-me` (`sud`) + `smoke_test.py` → `04_TASK_BOARD.md`'den görev üstlenme | [HANDOFF_sud.md](../agent/handoffs/HANDOFF_sud.md) |

## Milestone Özeti
| Faz | Durum | Öne Çıkan Çıktı |
|---|---|---|
| **Faz 0** | ✅ Tamamlandı | `dip-project` Conda ortamı, `device: "auto"` ve `smoke_test.py` |
| **Faz 1** | ✅ Tamamlandı | `6 dev` + mühürlü `25 test_25` (`ground_truth.csv`) & Katman 0 `src/preprocess.py` (`0.02`) |
| **Faz 2A** | ✅ Tamamlandı | Dedektör/NMS benchmark → **`yolo26m @ 960, iou=0.70`** (`34.3 FPS`, `166 MB` VRAM) |
| **Faz 2B–2C** | ✅ Tamamlandı | 6 tracker + adil finalist turu → **`bytetrack.yaml + agnostic_nms=true`** (`35.5 FPS`) & `src/detect_track.py` |
| **Faz 3–4** | 🔍 İnceleme (`REVIEW`) | Zemin noktası + Savitzky-Golay kinematik (`src/kinematics.py`) & Hibrit ROI/akış (`src/roi.py`) |
| **Faz 5–6** | 🔍 İnceleme (`REVIEW`) | 4 anomali (`wrong_way`, `sudden_decel`, `near_miss`, `collision`) + lokal Farnebäck/Sobel & OSD + sunum MP4 demosu |
| **Faz 7** | ⏳ Sırada | Mühürlü `data/test_25/` üzerinde tek seferlik değerlendirme, PR-AUC/F1/FAR/$\mathcal{T},\mathcal{S}$ & demo videoları |
