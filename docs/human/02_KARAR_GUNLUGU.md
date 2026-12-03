# Ortak Mimari & Tasarım Karar Günlüğü

> **Amaç:** Ekip içinde *"Bunu kim, ne zaman, neden böyle seçmişti?"* sorusuna 10 saniyede cevap bulmak.
> **Durum Etiketleri:** `Aktif` | `Tamamlandı` | `Güncellendi → Karar XXX` | `İptal`

---

### Karar 001 — `MOG2 + Saf IoU` Yerine Hibrit Mimari (`YOLO26 + Modern Tracker` + Klasik DIP)
- **Tarih:** 2026-11-20 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Araç tespit ve kimlik takibinde `YOLO26 + Modern Tracker` (`ByteTrack` / `TrackTrack` / `BoT-SORT`), veri hijyeni/sinyal işleme/ROI ve çarpışma doğrulamasında ise klasik DIP (`cv2.absdiff`, Medyan + Savitzky-Golay, OpenCV ROI, lokal `Farnebäck Optical Flow` & OSD) kullanılacak.
- **Gerekçe & Elenen Alternatifler:** Çarpışma anında temas eden iki araç `MOG2`'de tek bir ön plan lekesine (*blob*) birleşerek kimlik kaybına yol açar; gece farı ve gölgeler de `MOG2`'yi bozar. 7B VLM'ler (`Qwen2.5-VL-7B`, `Molmo-7B`) 4 GB VRAM'e sığmaz ve `ACCIDENT` makalesinde çarpışma sınıflandırmasında zayıf kalmıştır.

---

### Karar 002 — Sıfır Örtüşmeli Veri Bölümü (`6 dev` + Mühürlü `25 test_25`) ve Data Leakage Yasağı
- **Tarih:** 2026-11-21 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Tüm eşik kalibrasyonu, dedektör/tracker seçimi ve demo geliştirme **yalnızca `data/dev/` (6 sabit CCTV klibi)** üzerinde yapılır. 25 orijinal test videosu (`data/test_25/`, `0` ortak ID, `ground_truth.csv` 32 olay satırı) Faz 7 final değerlendirmesine kadar mühürlü tutulur.
- **Gerekçe & Elenen Alternatifler:** Dersin *"use these only for test"* kuralını %100 korumak ve test setine aşırı uyum (*data leakage*) riskini sıfırlamak için veri havuzu Faz 1'de ayrılıp sabitlenmiştir.

---

### Karar 003 — Katman 0: Çalışma Zamanı Donmuş Kare Filtresi (`cv2.absdiff`, `duplicate_diff_thresh: 0.02`, Gerçek `dt`)
- **Tarih:** 2026-11-21 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** Donmuş CCTV kareleri videoları yeniden kodlamadan çalışma zamanında `src/preprocess.py` (`iter_clean_frames`) içinde `duplicate_diff_thresh: 0.02` eşiğiyle atlanır ve atlanan süre gerçek `dt` olarak bir sonraki temiz kareye yansıtılır.
- **Gerekçe & Elenen Alternatifler:** Çevrimdışı `ffmpeg` temizliği klipleri kısaltıp `≥ 15 sn` şartını ve GT saniyelerini bozar. İlk tahmin edilen `0.50` eşiği gece videosu `dev_06_dark`'ta geçerli karelerin `%85.6`'sını yanlışlıkla sildiği için `data/dev/` ölçümüyle `0.02`'ye çekildi (`dev_05_decel`'de 58 donmuş karenin tamamı `%12.06` temizlendi, ham hız zikzağı `86.5 → 55.8 px/s`, `-%35.5` düştü).

---

### Karar 004 — Faz 2A Dedektör & NMS Seçimi: `yolo26m.pt @ imgsz=960` (`nms=None, iou=0.70`)
- **Tarih:** 2026-11-22 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `data/dev/` (4.271 temiz kare, RTX 3050 Ti FP16) benchmark sonucuna göre dedektör **`yolo26m.pt @ imgsz=960, iou=0.70, nms=None`** olarak seçildi (`configs/default.yaml` kilidi Faz 2C'de kazanan tracker ile birlikte yapılacak). `agnostic_nms=True` Faz 2B tracker benchmark'ında doğrulanacak.
- **Gerekçe & Elenen Alternatifler:** `yolo26s @ 640`'a kıyasla yalnızca `166 MB` VRAM (`%4`) ve `34.3 FPS` ile gece tespitinde `+%43.2`, motosiklet tespitinde `2.77×` artış ve en düşük sınıf titremesi (`%28.9`) sağladı. `nms=False` (`end2end=True`) modu aynı araç üzerinde 6'ya kadar sahte çift kutu ürettiği için (`dev_03_nearmiss`'te `14 → 912`) elendi.

---

### Karar 005 — İki Katmanlı Motorlu Araç Sınıf Tasarımı (`entity_group` + `dominant_class`)
- **Tarih:** 2026-11-22 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Kapsam yalnızca motorlu araçlardır (`[2, 3, 5, 7]`: `car, motorcycle, bus, truck`). Takip ve anomali akışında ortak üst-sınıf **`entity_group = "vehicle"`** kullanılır; her `track_id` için yaşam boyu çoğunluk oylamasıyla sabit **`dominant_class`** atanır.
- **Gerekçe & Elenen Alternatifler:** En iyi dedektör `yolo26m @ 960` bile yoğun `dev_04_wrongway` sahnesinde izlerin `%43.8`'inde `car ↔ truck` titremesi gösterdi. Ham sınıf bazlı takip/kural yazmak ID ve kural kopmasına yol açacağı için iki katmanlı tasarım deneysel olarak kesinleştirildi.

---

### Karar 006 — 3 Geliştiricili Dokümantasyon ve Git Çalışma Akışı (`@mur`, `@cey`, `@sud`)
- **Tarih:** 2026-12-03 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Agent hafızası İngilizce `docs/agent/` altında, insan ekip panosu Türkçe `docs/human/` altında tutulur; her geliştirici yalnızca kendi `docs/agent/handoffs/HANDOFF_<handle>.md` dosyasını günceller. Ortak `src/`, `configs/`, `docs/` dosyalarında feature branch (`feat/<handle>/<slug>`) + PR kullanılır; `colab-notebooks/` ve `experiments/` için opsiyonel `_<handle>` / `_shared/` isimlendirmesi etkindir. Multi-agent `work_orders/` şimdilik kapalıdır; mevcut akademik/faz/sunum/onboarding belgeleri yerinde korunmuştur.
- **Gerekçe & Elenen Alternatifler:** 3 kişinin paralel çalışırken `.ipynb` JSON çatışması, ortak doküman ezilmesi ve agent bağlam şişmesi yaşamasını engellemek için sıfır çakışmalı handoff + Scope kilit düzeni benimsendi.
