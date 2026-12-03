# En Son Nerede Kaldık? (Ortak Ekip Panosu)

> **Amaç:** Ekibin herhangi bir üyesi projeye döndüğünde **1 dakikada** ortak hedefi, milestone durumunu ve kimin ne üzerinde çalıştığını görsün. *(Detaylı görev/Scope panosu: [04_TASK_BOARD.md](../agent/04_TASK_BOARD.md) | Kişisel handoff'lar: `docs/agent/handoffs/`)*

## Proje Özeti & Aktif Milestone
- **Son Güncelleme:** 2026-12-03
- **Aktif Sürüm / Faz:** Faz 2B–2C — Tracker Kıyaslaması & `src/detect_track.py` Kilidi
- **Ortak Hedef:** `yolo26m @ 960` üzerinde `ByteTrack` / `TrackTrack` / `BoT-SORT` (+ `agnostic_nms`) kıyaslamasını `data/dev/` üzerinde tamamlayıp `src/detect_track.py` + `configs/default.yaml` kilidini kapatmak ve Faz 3 kinematik katmanına geçmek.

## Ekip Özeti (Tek Bakışta)
| Geliştirici | Son Tamamlanan | Aktif Odak / Sıradaki Adım | Handoff |
|---|---|---|---|
| `@mur` | Faz 0–1–2A, ara sunum dokümanları & ekip docs mimarisi kurulumu (`chore/teamdocs-setup`) | `chore/teamdocs-setup` birleştirme → Faz 2B tracker benchmark (`2B.1`) | [HANDOFF_mur.md](../agent/handoffs/HANDOFF_mur.md) |
| `@cey` | Ekip handoff yuvası hazırlandı | Yerel `.agent-me` (`cey`) + `smoke_test.py` → `04_TASK_BOARD.md`'den görev üstlenme | [HANDOFF_cey.md](../agent/handoffs/HANDOFF_cey.md) |
| `@sud` | Ekip handoff yuvası hazırlandı | Yerel `.agent-me` (`sud`) + `smoke_test.py` → `04_TASK_BOARD.md`'den görev üstlenme | [HANDOFF_sud.md](../agent/handoffs/HANDOFF_sud.md) |

## Milestone Özeti
| Faz | Durum | Öne Çıkan Çıktı |
|---|---|---|
| **Faz 0** | ✅ Tamamlandı | `dip-project` Conda ortamı, `device: "auto"` ve `smoke_test.py` |
| **Faz 1** | ✅ Tamamlandı | `6 dev` + mühürlü `25 test_25` (`ground_truth.csv`) & Katman 0 `src/preprocess.py` (`0.02`) |
| **Faz 2A** | ✅ Tamamlandı | Dedektör/NMS benchmark → **`yolo26m @ 960, iou=0.70`** (`34.3 FPS`, `166 MB` VRAM) |
| **Faz 2B–2C** | 🔄 Sırada | `ByteTrack` vs `TrackTrack` vs `BoT-SORT` kıyaslaması & final `src/detect_track.py` |
| **Faz 3–4** | ⏳ Planlandı | Zemin noktası + Savitzky-Golay kinematik (`src/kinematics.py`) & Hibrit ROI/akış (`src/roi.py`) |
| **Faz 5–6** | ⏳ Planlandı | 4 anomali (`wrong_way`, `sudden_decel`, `near_miss`, `collision`) + lokal Farnebäck Optical Flow & OSD |
| **Faz 7** | ⏳ Planlandı | Mühürlü `data/test_25/` üzerinde tek seferlik değerlendirme, PR-AUC/F1/FAR/$\mathcal{T},\mathcal{S}$ & demo videoları |
