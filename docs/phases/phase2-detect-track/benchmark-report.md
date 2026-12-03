# SWE 417 — Project-9: Faz 2 (`Detect & Track`) Kıyaslama ve Doğrulama Raporu

> **Faz:** Faz 2 / Aşama 2A & 2B — Dedektör (`YOLO26s` vs `YOLO26m`, `640` vs `960`, End-to-End/NMS) & Ultralytics Tracker Kıyaslaması  
> **Tasarım Referansı:** `Proje/Codes/docs/phases/phase2-detect-track/design.md`  
> **Deney Betikleri:** `Proje/Codes/experiments/phase2a_detector_benchmark.py` (Aşama 2A) & `Proje/Codes/experiments/phase2b_tracker_benchmark.py` (Aşama 2B)  
> **Çalışma Ortamı:** `dip-project` (`NVIDIA GeForce RTX 3050 Ti Laptop GPU — 4 GB VRAM`, Python `3.12.16`, PyTorch `2.14.1+cu126`, Ultralytics `8.4.216`, OpenCV `5.1.0`)  
> **Data Leakage Kuralı:** Tüm kıyaslama ve analizler **yalnızca `data/dev/` (6 video, toplam 4.271 temiz kare)** üzerinde yürütülmüştür; `data/test_25/` klasörüne hiçbir erişim yapılmamıştır.

---

## 1. Ortam, Donanım ve Deney Kurulumu

### 1.1. Donanım ve Yazılım Ortamı (`dip-project`)

| Bileşen | Değer / Sürüm | Notlar |
|---|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Ti Laptop GPU` | Lokal hedef referans donanım |
| **Toplam VRAM** | `4095.56 MB` (`4.00 GB`) | OOM güvenlik sınırı açısından kritik bütçe |
| **Aktif Cihaz & Hassasiyet** | `cuda` (`device="auto"` → `cuda`), `half=True` (`FP16` / `quantize=16`) | CUDA üzerinde yarı hassasiyetli (FP16) çıkarım |
| **Python Sürümü** | `3.12.16` | Anaconda `dip-project` ortamı |
| **PyTorch & CUDA** | `2.14.1+cu126` (CUDA `12.6`) | `torch.cuda.synchronize()` ile hassas süre/VRAM ölçümü |
| **Ultralytics** | `8.4.216` | `YOLO26` (`yolo26s.pt`, `yolo26m.pt`) + yerleşik tracker desteği |
| **OpenCV & NumPy** | `opencv-python 5.1.0`, `numpy 2.5.5` | Katman 0 gri fark ve video okuma |

### 1.2. Katman 0 (`src/preprocess.py`) ve Sabit Dedektör/Tracker Parametreleri

Deney boyunca tüm videolar ham `cv2.VideoCapture` yerine doğrudan `src.preprocess.iter_clean_frames` generator fonksiyonu üzerinden okunmuş; böylece `dev_05_decel.mp4` (%12.06 donmuş kare) başta olmak üzere kodlama kaynaklı tekrarlı kareler tracker'a girmeden ayıklanmıştır.

| Katman | Parametre | Değer | Açıklama |
|---|---|---|---|
| **Katman 0 (`configs/default.yaml`)** | `duplicate_diff_thresh` | `0.02` | Ardışık gri kareler arası ortalama mutlak fark eşiği (`0–255`) |
| **Katman 0 (`configs/default.yaml`)** | `diff_resize_width` | `320` | Fark hesabı için gri görüntü küçültme genişliği (`px`) |
| **Katman 1 (Dedektör Sabitleri)** | `conf` | `0.20` | Uzak/gece araçlarını kaçırmamak için düşük tutulan güven eşiği |
| **Katman 1 (Dedektör Sabitleri)** | `iou` | `0.70` | Bölüm A standart NMS IoU eşiği (Bölüm B'de `0.50`, `0.70`, `0.85` kıyaslandı) |
| **Katman 1 (Sınıf Kapsamı)** | `classes` | `[2, 3, 5, 7]` | Yalnızca motorlu araçlar: `car (2)`, `motorcycle (3)`, `bus (5)`, `truck (7)` |
| **Katman 2 (Bölüm A Sabit Tracker)** | `tracker` | `"bytetrack.yaml"` | `persist=True`; her video başında `model.predictor = None` + `BaseTrack.reset_id()` ile sıfırlanır |

### 1.3. Ölçüm Metodolojisi
- **Warm-up:** Her `(model_name, imgsz)` kombinasyonunda 6 videoluk döngü başlamadan önce `(imgsz × imgsz × 3)` sentetik kare üzerinde 1 adet warm-up çıkarımı yapılarak CUDA kernel derleme gecikmesinin FPS ölçümlerini bozması engellenmiştir.
- **Video Bazlı State ve VRAM Sıfırlama:** Her video başlangıcında `model.predictor = None`, `BaseTrack.reset_id()`, `gc.collect()`, `torch.cuda.empty_cache()` ve `torch.cuda.reset_peak_memory_stats(0)` çağrılarak videolara arası ID sızıntısı önlenmiş ve gerçek **Peak Allocated VRAM (MB)** ile **Peak Reserved VRAM (MB)** ölçülmüştür.
- **Sınıf Titremesi (`class_flicker_pct` & `flicker_tracks_pct`):** En az 2 kare boyunca izlenen (`len >= 2`) her `track_id` için:
  - `class_flicker_pct`: Aynı `track_id` içindeki ardışık tespit geçişlerinde (`t-1 -> t`) ham COCO sınıfının değişme yüzdesi (`100 * class_switches / total_transitions`).
  - `flicker_tracks_pct`: Yaşam süresi boyunca en az 1 kez ham sınıfı değişen (`car <-> truck` vb.) izlerin toplam çok-kareli izlere oranı (`100 * flickering_tracks / multi_frame_tracks`).
- **Örtüşen Araç Çiftleri (`overlap_pairs_iou15` & `overlap_pairs_iou30`):** Aynı karede tespit edilen araç kutusu çiftleri `(i, j)` arasında `IoU >= 0.15` ve `IoU >= 0.30` olan çiftlerin toplam sayısı (ayrıca aynı sınıfa ait iki farklı aracın örtüşmesini gösteren `same_cls` alt kırılımı ile birlikte).

---

## 2. Aşama 2A — Dedektör Kıyaslama Sonuçları (`yolo26s` vs `yolo26m`, `640` vs `960`)

### 2.1. 4 Ana Konfigürasyon Genel Özet Tablosu (`data/dev/` — 6 Video, 4.271 Temiz Kare)

| Konfigürasyon | `infer_fps` | `e2e_fps` | `peak_vram_alloc_mb` | `peak_vram_reserved_mb` | Toplam Tespit | Genel `det/frame` | `dev_06_dark` `det/frame` | `mean_conf` | Benzersiz `track_id` | `class_flicker_pct` *(Geçiş %)* | `flicker_tracks_pct` *(İz %)* | `dev_02+dev_03` `overlap_iou15` *(same_cls)* | `dev_02+dev_03` `overlap_iou30` *(same_cls)* | Tüm Videolar `overlap_iou15` *(same_cls)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`yolo26s.pt @ 640`** | **70.42** | **47.96** | **68.87 MB** | **74.00 MB** | 40.604 | 9.507 | 2.998 | 0.6071 | 414 | 1.73% | 37.03% | 396 *(384)* | 386 *(374)* | 2.103 *(1.160)* |
| **`yolo26s.pt @ 960`** | 59.49 | 42.28 | 77.13 MB | 94.00 MB | 48.482 | 11.351 | 3.610 | 0.6364 | 455 | 1.45% | 35.06% | 71 *(5)* | 66 *(0)* | 2.276 *(1.000)* |
| **`yolo26m.pt @ 640`** | 65.26 | 45.02 | 112.37 MB | 124.00 MB | 46.973 | 10.998 | 3.653 | 0.6428 | 416 | 1.38% | 35.81% | 53 *(24)* | 48 *(19)* | 1.701 *(660)* |
| **`yolo26m.pt @ 960`** | 46.13 | 34.30 | 122.31 MB | 166.00 MB | **54.458** | **12.751** | **4.294** | **0.6692** | 425 | **1.16%** | **28.87%** | 361 *(14)* | 361 *(14)* | **3.742 *(1.888)*** |

#### Sınıf Dağılımı Özeti (6 Video Toplamı)

| Konfigürasyon | `car (2)` | `motorcycle (3)` | `bus (5)` | `truck (7)` | Toplam Tespit |
|---|---:|---:|---:|---:|---:|
| **`yolo26s.pt @ 640`** | 34.970 | 174 | 2.186 | 3.274 | 40.604 |
| **`yolo26s.pt @ 960`** | 41.522 | 295 | 2.345 | 4.320 | 48.482 |
| **`yolo26m.pt @ 640`** | 40.130 | 201 | 2.213 | 4.429 | 46.973 |
| **`yolo26m.pt @ 960`** | **46.154** | **482** | 2.269 | **5.553** | **54.458** |

---

### 2.2. Video Bazlı Kırılım Tablosu (6 `dev` Videosu × 4 Konfigürasyon)

| Video (`Temiz Kare`) | Konfigürasyon | `infer_fps` | `e2e_fps` | `alloc / resrv (MB)` | Toplam Tespit | `det/frame` | `mean_conf` | `unique_track_ids` | `class_flicker_pct` *(Geçiş)* | `flicker_tracks_pct` *(İz)* | `overlap_iou15` *(same_cls)* | `overlap_iou30` *(same_cls)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev_01_normal.mp4`** (`1191`) | `yolo26s @ 640` | 67.94 | 51.86 | 68.9 / 74.0 | 13.469 | 11.309 | 0.6435 | 111 | 0.84% | 26.26% | 199 *(74)* | 186 *(73)* |
| **`dev_01_normal.mp4`** (`1191`) | `yolo26s @ 960` | 53.64 | 42.80 | 77.1 / 94.0 | 16.659 | 13.987 | 0.6847 | 128 | 0.51% | 25.21% | 482 *(390)* | 336 *(256)* |
| **`dev_01_normal.mp4`** (`1191`) | `yolo26m @ 640` | 63.98 | 48.99 | 112.4 / 124.0 | 15.743 | 13.218 | 0.6884 | 107 | 0.24% | 14.29% | 349 *(299)* | 176 *(143)* |
| **`dev_01_normal.mp4`** (`1191`) | `yolo26m @ 960` | 47.14 | 38.29 | 122.3 / 166.0 | **17.717** | **14.876** | **0.7133** | **97** | **0.16%** | 15.96% | 435 *(390)* | 181 *(148)* |
| **`dev_02_collision.mp4`** (`331`) | `yolo26s @ 640` | 68.02 | 43.26 | 68.9 / 74.0 | 2.373 | 7.169 | 0.6735 | 15 | 0.00% | 0.00% | 220 *(220)* | 220 *(220)* |
| **`dev_02_collision.mp4`** (`331`) | `yolo26s @ 960` | 65.17 | 42.91 | 77.1 / 94.0 | 2.478 | 7.486 | 0.7368 | 27 | 0.08% | 4.17% | 19 *(0)* | 19 *(0)* |
| **`dev_02_collision.mp4`** (`331`) | `yolo26m @ 640` | 62.64 | 41.13 | 112.4 / 124.0 | 2.091 | 6.317 | **0.8266** | 11 | 0.00% | 0.00% | 0 *(0)* | 0 *(0)* |
| **`dev_02_collision.mp4`** (`331`) | `yolo26m @ 960` | 45.64 | 32.64 | 122.3 / 166.0 | **2.719** | **8.215** | 0.7597 | 43 | 0.75% | 12.82% | 202 *(0)* | 202 *(0)* |
| **`dev_03_nearmiss.mp4`** (`1046`) | `yolo26s @ 640` | 73.41 | 42.83 | 68.9 / 74.0 | 7.777 | 7.435 | 0.7548 | 19 | 0.14% | 17.65% | 176 *(164)* | 166 *(154)* |
| **`dev_03_nearmiss.mp4`** (`1046`) | `yolo26s @ 960` | 61.48 | 38.64 | 77.1 / 94.0 | 7.862 | 7.516 | 0.7701 | 24 | 0.28% | 21.05% | 52 *(5)* | 47 *(0)* |
| **`dev_03_nearmiss.mp4`** (`1046`) | `yolo26m @ 640` | 67.87 | 40.87 | 112.4 / 124.0 | 7.724 | 7.384 | 0.7602 | 18 | 0.23% | 29.41% | 53 *(24)* | 48 *(19)* |
| **`dev_03_nearmiss.mp4`** (`1046`) | `yolo26m @ 960` | 45.73 | 30.13 | 122.3 / 166.0 | **9.266** | **8.859** | **0.7870** | 30 | **0.00%** | **0.00%** | 159 *(14)* | 159 *(14)* |
| **`dev_04_wrongway.mp4`** (`808`) | `yolo26s @ 640` | 75.73 | 52.91 | 68.9 / 74.0 | 11.785 | 14.585 | 0.4584 | 195 | 4.06% | 50.00% | 978 *(300)* | 935 *(259)* |
| **`dev_04_wrongway.mp4`** (`808`) | `yolo26s @ 960` | 57.46 | 42.35 | 77.1 / 94.0 | 14.632 | 18.109 | 0.4971 | 206 | 3.40% | 48.07% | 1.100 *(114)* | 1.032 *(64)* |
| **`dev_04_wrongway.mp4`** (`808`) | `yolo26m @ 640` | 63.27 | 45.13 | 112.4 / 124.0 | 15.482 | 19.161 | 0.5106 | 214 | 3.20% | 48.94% | 866 *(106)* | 805 *(55)* |
| **`dev_04_wrongway.mp4`** (`808`) | `yolo26m @ 960` | 45.35 | 35.04 | 122.3 / 166.0 | **17.619** | **21.806** | **0.5434** | **187** | **3.00%** | **43.75%** | 1.606 *(402)* | 1.350 *(180)* |
| **`dev_05_decel.mp4`** (`423`) | `yolo26s @ 640` | 75.77 | 51.23 | 68.9 / 74.0 | 3.785 | 8.948 | 0.6090 | 51 | 2.73% | 47.50% | 523 *(398)* | 523 *(398)* |
| **`dev_05_decel.mp4`** (`423`) | `yolo26s @ 960` | 66.49 | 45.50 | 77.1 / 94.0 | **5.147** | **12.168** | 0.6161 | 49 | 1.88% | 46.51% | 619 *(487)* | 612 *(480)* |
| **`dev_05_decel.mp4`** (`423`) | `yolo26m @ 640` | 65.83 | 45.64 | 112.4 / 124.0 | 4.209 | 9.950 | 0.6509 | 50 | 2.26% | 50.00% | 312 *(213)* | 298 *(199)* |
| **`dev_05_decel.mp4`** (`423`) | `yolo26m @ 960` | 45.41 | 34.12 | 122.3 / 166.0 | 5.110 | 12.080 | **0.6688** | **47** | **1.05%** | **40.54%** | **1.207 *(949)*** | **743 *(485)*** |
| **`dev_06_dark.mp4`** (`472`) | `yolo26s @ 640` | 60.86 | 45.00 | 68.9 / 74.0 | 1.415 | 2.998 | 0.5713 | 23 | 0.00% | 0.00% | 7 *(4)* | 4 *(4)* |
| **`dev_06_dark.mp4`** (`472`) | `yolo26s @ 960` | 66.78 | 47.10 | 77.1 / 94.0 | 1.704 | 3.610 | 0.6587 | 21 | 0.00% | 0.00% | 4 *(4)* | 4 *(4)* |
| **`dev_06_dark.mp4`** (`472`) | `yolo26m @ 640` | 68.02 | 48.38 | 112.4 / 124.0 | 1.724 | 3.653 | 0.6447 | 16 | 0.41% | 14.29% | 121 *(18)* | 121 *(18)* |
| **`dev_06_dark.mp4`** (`472`) | `yolo26m @ 960` | 46.90 | 36.01 | 122.3 / 166.0 | **2.027** | **4.294** | **0.7172** | 21 | **0.00%** | **0.00%** | **133 *(133)*** | **63 *(63)*** |

---

## 3. YOLO26 End-to-End / NMS Örtüşme Analizi (`dev_02_collision` & `dev_03_nearmiss`)

### 3.1. Kurulu `ultralytics 8.4.216` Sürümünde `YOLO26` Mimari ve NMS Davranışı

`experiments/phase2a_detector_benchmark.py` içinde yapılan çalışma zamanı mimari sorgulaması (`inspect_yolo26_end2end_capabilities`) ve Ultralytics `8.4.216` çekirdek incelemesi şu kritik bulguları ortaya koymuştur:

1. **Çift Dallı (`Dual-Head`) `Detect` Mimarisi:**
   - Hem `yolo26s.pt` hem `yolo26m.pt` içindeki son katman (`Detect`), hem klasik **`one2many` (`cv2`, `cv3`)** dalını hem de NMS-free **`one2one` (`one2one_cv2`, `one2one_cv3`)** dalını barındırmaktadır (`head_has_one2many_branch = True`, `head_has_one2one_branch = True`).
2. **Varsayılan Başlangıç Durumu (`end2end = False`):**
   - Model ilk yüklendiğinde `getattr(model.model, "end2end", None)` ve `getattr(model.model.model[-1], "end2end", None)` değerleri **`False`** dönmektedir.
   - Ultralytics `8.4.216` genel konfigürasyonunda (`DEFAULT_CFG_DICT`) eski `end2end` parametresi kaldırılarak yerine **`nms`** parametresi (`default: None`) getirilmiştir (`end2end=True` verildiğinde otomatik olarak `nms=False` değerine dönüştürülmektedir).
   - `BasePredictor.setup_model` aşamasında `AutoBackend(..., end2end=self.args.nms is False)` kuralı çalıştığından:
     - **Varsayılan çağrıda (`nms=None`):** `self.args.nms is False` ifadesi `False` üretir; `Detect.fuse()` katmanı `one2one` dalını budayarak **`one2many` dalı + harici sınıf-bazlı NMS (`non_max_suppression`, `iou=0.70`)** ile çalışır (`active_end2end = False`).
     - **`nms=False` (veya `end2end=True`) çağrısında:** `self.args.nms is False` ifadesi `True` üretir; `Detect.fuse()` katmanı `one2many` dalını budayarak **gerçek End-to-End NMS-Free (`one2one`) dalını** aktifleştirir (`active_end2end = True`).
3. **Sınıf-Bazlı NMS vs `agnostic_nms=True` Etkisi:**
   - Varsayılan `agnostic_nms=False` modunda (hem `nms=None` harici NMS'te hem `nms=False` top-k seçiminde), aynı fiziksel araç (ör. SUV/kamyonet) hem `car (2)` hem `truck (7)` olarak `conf >= 0.20` aldığında iki farklı sınıf kutusu birbirini bastırmaz. Bu durum aynı araç üzerinde `IoU > 0.85` olan çift-sınıf (`diff_cls`) ikiz kutuları üretir.
   - `agnostic_nms=True` verildiğinde ise aynı fiziksel araca ait düşük güvenli ikinci sınıf kutusu bastırılır; böylece kalan tüm örtüşmeler (`same_cls_pairs_iou15`) yalnızca **iki farklı aracın gerçek fiziksel yakınlaşma/çarpışma örtüşmesini** temsil eder.

### 3.2. `dev_02_collision.mp4` ve `dev_03_nearmiss.mp4` Örtüşme Kıyaslama Tablosu (`imgsz = 960`)

Aşağıdaki tabloda `dev_02_collision.mp4` (`331` temiz kare) ve `dev_03_nearmiss.mp4` (`1046` temiz kare) üzerinde 7 farklı `nms / end2end / iou / agnostic_nms` kombinasyonunun sonuçları yer almaktadır (`same_cls` parantez içi değerler aynı sınıftan iki farklı aracın örtüşme çifti sayısıdır):

| Model (`@960`) | Mod / Parametreler | Aktif `end2end` | `dev_02` `det/f` | `dev_02` `iou15` *(same)* | `dev_02` `iou30` *(same)* | `dev_03` `det/f` | `dev_03` `iou15` *(same)* | `dev_03` `iou30` *(same)* | Toplam `iou15` *(same)* | Toplam `iou30` *(same)* | Ort. `mean_conf` |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`yolo26s.pt`** | **1. Varsayılan (`nms=None, iou=0.70`)** | `False` | 7.486 | 19 *(0)* | 19 *(0)* | 7.516 | 52 *(5)* | 47 *(0)* | 71 *(5)* | 66 *(0)* | 0.7621 |
| **`yolo26s.pt`** | **2. Harici Gevşek NMS (`nms=None, iou=0.85`)** | `False` | 7.502 | 24 *(5)* | 24 *(5)* | 7.528 | 67 *(20)* | 60 *(13)* | 91 *(25)* | 84 *(18)* | 0.7615 |
| **`yolo26s.pt`** | **3. Harici Sıkı NMS (`nms=None, iou=0.50`)** | `False` | 7.486 | 19 *(0)* | 19 *(0)* | 7.494 | 52 *(5)* | 47 *(0)* | 71 *(5)* | 66 *(0)* | 0.7633 |
| **`yolo26s.pt`** | **4. Harici Agnostic NMS (`nms=None, iou=0.70, agnostic=True`)** | `False` | 7.429 | 0 *(0)* | 0 *(0)* | 7.474 | 5 *(5)* | 0 *(0)* | 5 *(5)* | 0 *(0)* | **0.7645** |
| **`yolo26s.pt`** | **5. End-to-End NMS-Free (`nms=False, iou=0.70`)** | `True` | 8.453 | 349 *(18)* | 349 *(18)* | 7.688 | 336 *(16)* | 330 *(10)* | 685 *(34)* | 679 *(28)* | 0.7344 |
| **`yolo26s.pt`** | **6. End-to-End NMS-Free (`nms=False, iou=0.85`)** | `True` | 8.453 | 349 *(18)* | 349 *(18)* | 7.688 | 336 *(16)* | 330 *(10)* | 685 *(34)* | 679 *(28)* | 0.7344 |
| **`yolo26s.pt`** | **7. End-to-End + Agnostic Top-K (`nms=False, agnostic=True`)** | `True` | 7.453 | 18 *(18)* | 18 *(18)* | 7.386 | 15 *(15)* | 9 *(9)* | 33 *(33)* | 27 *(27)* | 0.7625 |
| **`yolo26m.pt`** | **1. Varsayılan (`nms=None, iou=0.70`)** | `False` | 8.215 | 202 *(0)* | 202 *(0)* | 8.859 | 159 *(14)* | 159 *(14)* | 361 *(14)* | 361 *(14)* | 0.7808 |
| **`yolo26m.pt`** | **2. Harici Gevşek NMS (`nms=None, iou=0.85`)** | `False` | 8.221 | 202 *(0)* | 202 *(0)* | 9.259 | 580 *(433)* | 580 *(433)* | 782 *(433)* | 782 *(433)* | 0.7657 |
| **`yolo26m.pt`** | **3. Harici Sıkı NMS (`nms=None, iou=0.50`)** | `False` | 8.215 | 202 *(0)* | 202 *(0)* | 8.845 | 145 *(0)* | 145 *(0)* | 347 *(0)* | 347 *(0)* | 0.7813 |
| **`yolo26m.pt`** | **4. Harici Agnostic NMS (`nms=None, iou=0.70, agnostic=True`)** | `False` | 7.613 | 0 *(0)* | 0 *(0)* | 8.720 | 14 *(14)* | 14 *(14)* | 14 *(14)* | 14 *(14)* | **0.7884** |
| **`yolo26m.pt`** | **5. End-to-End NMS-Free (`nms=False, iou=0.70`)** | `True` | 8.133 | 331 *(18)* | 331 *(18)* | 9.860 | 1.540 *(912)* | 1.540 *(912)* | 1.871 *(930)* | 1.871 *(930)* | 0.6710 |
| **`yolo26m.pt`** | **6. End-to-End NMS-Free (`nms=False, iou=0.85`)** | `True` | 8.133 | 331 *(18)* | 331 *(18)* | 9.860 | 1.540 *(912)* | 1.540 *(912)* | 1.871 *(930)* | 1.871 *(930)* | 0.6710 |
| **`yolo26m.pt`** | **7. End-to-End + Agnostic Top-K (`nms=False, agnostic=True`)** | `True` | 7.190 | 19 *(18)* | 19 *(18)* | 9.699 | 1.318 *(968)* | 1.318 *(968)* | 1.337 *(986)* | 1.337 *(986)* | 0.6824 |

### 3.3. Bölüm B Bulgularının Teknik Yorumu

1. **`nms=False` (`end2end=True`) Modunda `iou` Parametresinin Etkisizliği Kanıtlandı:**
   - Tablodaki **5. ve 6. satırlar** karşılaştırıldığında, `nms=False` (`active_end2end=True`) iken `iou=0.70` ve `iou=0.85` ayarları hem `yolo26s` hem `yolo26m` modelinde **virgülüne kadar birebir aynı** tespit sayılarını (`10.840` ve `13.006`), güven skorlarını (`0.7344` ve `0.6710`) ve örtüşme sayılarını (`685` ve `1.871`) üretmiştir. Çünkü `one2one` dalında IoU tabanlı NMS uygulanmamaktadır.
2. **Neden `nms=False` (`one2one` NMS-free) Yerine Varsayılan `nms=None` (`one2many` + Harici NMS) Kullanılmalı?**
   - `yolo26m.pt @ 960` üzerinde `nms=False` (`end2end=True`) açıldığında, IoU bastırması olmadığı için `dev_03_nearmiss.mp4` içindeki yakın/büyük araçların üzerinde komşu anchor'lar aynı anda tetiklenmekte; aynı sınıftan örtüşen kutu çifti sayısı `14`'ten **`912–968`** seviyesine fırlamakta, ortalama güven `0.7870`'ten **`0.6570`**'e düşmekte ve `unique_track_ids` sayısı `30`'dan **`52`**'ye (sahte/parçalanmış iz patlaması) çıkmaktadır.
   - Ayrıca `track.py` (satır 75–88) incelendiğinde, `end2end=True` olan modellerde `Detect` katmanı öznitelik kancası (`register_forward_pre_hook`) yerine harici `yolo26n-cls.pt` sınıflandırıcısına geri dönmektedir (`fallback`). Bu durum Aşama 2B'de test edilecek `TrackTrack` ve `BoT-SORT` takipçilerinin yerel özellik çıkarımını (`save_feats`) devre dışı bırakmaktadır.
3. **Harici NMS'te (`nms=None`) `iou=0.70` Değerinin Optimal Dengesi:**
   - `iou=0.50` (Sıkı NMS) seçildiğinde `yolo26m.pt @ 960` modelinde `dev_03_nearmiss.mp4` içindeki `14` adet gerçek aynı-sınıf (`car-car`) near-miss örtüşmesinin tamamı (`14 -> 0`) bastırılmaktadır.
   - `iou=0.85` (Gevşek NMS) seçildiğinde aynı araç üzerinde mükerrer `car` kutuları sızarak `same_cls` örtüşmesini yapay biçimde `14 -> 433` seviyesine şişirmekte ve `unique_track_ids` sayısını `30 -> 40` artırmaktadır.
   - **`iou=0.70` (Varsayılan)** ise `dev_03_nearmiss.mp4` içindeki `14` gerçek near-miss örtüşme karesini korurken mükerrer kutu patlamasını engelleyen en dengeli noktadır (ACCIDENT makalesindeki `NMS IoU: 0.7` referansıyla da birebir örtüşmektedir).

---

## 4. Aşama 2A Mühendislik Değerlendirmesi ve Dedektör Önerisi

Aşama 2A deneylerinden elde edilen nicel veriler ışığında 5 temel mühendislik kriteri aşağıda değerlendirilmiştir:

### 4.1. Kriter Bazlı Kıyaslama

1. **4 GB VRAM Güvenliği (RTX 3050 Ti Laptop GPU — 4095.56 MB):**
   - En ağır konfigürasyon olan **`yolo26m.pt @ imgsz=960`** dahi FP16 (`half=True`) modunda yalnızca **`122.31 MB` Peak Allocated VRAM** ve **`166.00 MB` Peak Reserved VRAM** tüketmektedir.
   - Bu değer, 4 GB (4096 MB) VRAM bütçesinin yalnızca **`%4.05`**'ine karşılık gelmektedir (`~3.9 GB` güvenli boşluk). Dolayısıyla `yolo26m.pt @ 960` için lokal donanımda **hiçbir OOM (Out-of-Memory) riski yoktur**.
2. **Gece (`dev_06_dark.mp4`) ve Uzak/Küçük Araç Tespit Duyarlılığı (`det/frame` & `motorcycle`):**
   - **Gece Videosu (`dev_06_dark.mp4`):** Kare başına ortalama araç tespiti `yolo26s @ 640` modelinde `2.998` (`mean_conf=0.5713`) iken, **`yolo26m @ 960`** modelinde **`%43.2` artışla `4.294` (`mean_conf=0.7172`)** seviyesine ulaşmıştır. Üstelik `dev_06_dark.mp4` üzerinde sınıf titremesi **`%0.00`**'dır.
   - **Genel Tespit ve Küçük Araçlar (`motorcycle`):** Tüm `data/dev/` genelinde `det/frame` değeri `9.507` (`yolo26s @ 640`) → `11.351` (`yolo26s @ 960`) → **`12.751` (`yolo26m @ 960`)** olarak yükselmiştir. En zorlu küçük motorlu araç sınıfı olan `motorcycle (3)` tespiti `174` adetten (`yolo26s @ 640`) **`482` adede (`yolo26m @ 960`, `2.77x` artış)** çıkmıştır.
3. **Tespit Güvenilirliği (`mean_conf`) ve Sınıf Kararlılığı (`class_flicker_pct`):**
   - `yolo26m.pt @ 960`, daha fazla araç tespit etmesine rağmen tüm konfigürasyonlar arasında **en yüksek ortalama güven skoruna (`mean_conf = 0.6692`)** sahiptir (`yolo26s @ 640`: `0.6071`, `yolo26s @ 960`: `0.6364`, `yolo26m @ 640`: `0.6428`). Bu durum artışın gürültülü kutulardan değil, yüksek çözünürlük ve orta ölçekli omurganın gerçek araçları net yakalamasından kaynaklandığını kanıtlar.
   - Aynı `track_id` içindeki ardışık sınıf titreme oranı (`class_flicker_pct`) **`%1.73` (`yolo26s @ 640`) → `%1.16` (`yolo26m @ 960`)** seviyesine, en az bir kez sınıfı değişen iz oranı (`flicker_tracks_pct`) ise **`%37.03` → `%28.87`** seviyesine düşerek **en kararlı sınıf temsilini** sağlamıştır.
   - Buna rağmen yoğun uzak trafikte (`dev_04_wrongway.mp4`) izlerin `%43.75`'i yaşam süresi boyunca en az 1 kez `car <-> truck` geçişi yaşadığından, `design.md` Bölüm 2.3'te tasarlanan **İki Katmanlı Sınıf Mimarisi (`entity_group="vehicle"` + `dominant_class=majority_vote`)** zorunluluğu deneysel olarak doğrulanmıştır.
4. **Çarpışma ve Near-Miss Örtüşme Gücü (`dev_02_collision` & `dev_03_nearmiss`):**
   - `yolo26m.pt @ 640` düşük çözünürlükte `dev_02_collision` videosunda `6.317 det/frame` ile en düşük tespit sayısında kalırken, **`yolo26m.pt @ 960`** çözünürlüğü `8.215 det/frame` (`dev_02`) ve `8.859 det/frame` (`dev_03`, `%0.00` sınıf titremesi) ile her iki kritik videoda da en yüksek araç yakalama başarısını göstermiştir.
5. **Çıkarım Hızı (`infer_fps` & `e2e_fps`):**
   - **`yolo26m.pt @ 960`** modelinin saf çıkarım hızı **`46.13 FPS`**, Katman 0 okuma dahil uçtan uca hızı **`34.30 FPS`**'tir.
   - `34.30 FPS` uçtan uca hız, gerçek zamanlı CCTV akış hızının (`25–30 FPS`) üzerinde olup `data/dev/` içindeki 6 videonun tamamını (`4.271` temiz kare) yalnızca **`124.5 saniyede` (`~2 dakika`)** işlemektedir.

---

### 4.2. Aşama 2B (Tracker Kıyaslaması) İçin Kazanan Dedektör Önerisi

| Parametre | Önerilen Kazanan Değer | Seçim Gerekçesi |
|---|---|---|
| **`detector.model`** | **`"yolo26m.pt"`** | Gece (`dev_06_dark`: `+18.9% det/frame` vs `yolo26s@960`), küçük araç (`motorcycle`: `+63.4%`), güven (`0.6692`) ve en düşük sınıf titremesi (`%1.16`) |
| **`detector.imgsz`** | **`960`** | `1920×1080` CCTV kavşaklarında uzak/küçük araçları ve `dev_02`/`dev_03` etkileşimlerini yakalamada `640 px`'e göre `+15.9%` daha fazla tespit; yalnızca `166 MB` VRAM |
| **`detector.conf`** | **`0.20`** | Gece ve kısmi örtüşme anlarında düşük güvenli kutuları tracker'ın ikinci aşamasına (`ByteTrack` / `TrackTrack`) iletmek için ideal eşik |
| **`detector.iou` & `nms`** | **`iou: 0.70`, `nms: None` *(Varsayılan Harici NMS)*** | `nms=False` (`end2end=True`) modundaki komşu anchor kutu patlamasını (`1.540` çift) ve ReID özellik kancası kaybını önler; `iou=0.50`'nin sildiği near-miss örtüşmelerini korur |

> **Aşama 2A Kapanış Notu:** Sabitlenen dedektör konfigürasyonu (**`yolo26m.pt @ imgsz=960, conf=0.20, iou=0.70, nms=None`**) `configs/default.yaml` içine işlenerek aşağıda raporlanan **Aşama 2B (Tracker Kıyaslaması ve Ablasyonlar)** deneyine girdi olarak verilmiştir.

---

## 5. Aşama 2B — Ultralytics Tracker Kıyaslaması (6 Yerleşik Aday)

Aşama 2B deneyi **`experiments/phase2b_tracker_benchmark.py`** ile yürütülmüş; tüm YOLO (`yolo26m.pt`, `imgsz=960`, `conf=0.20`, `iou=0.70`, `classes=[2, 3, 5, 7]`, `nms=None`) ve Katman 0 (`duplicate_diff_thresh=0.02`, `diff_resize_width=320`) parametreleri doğrudan `configs/default.yaml` üzerinden okunmuştur. Tüm koşular **yalnızca `data/dev/` (6 video, `4.271` temiz kare)** üzerinde, `NVIDIA GeForce RTX 3050 Ti Laptop GPU` (`cuda`, `half=True`, FP16) ile gerçekleştirilmiştir (`data/test_25/` klasörüne hiç erişilmemiştir).

### 5.1. Kurulu `ultralytics 8.4.216` İçinde Keşfedilen 6 Yerleşik Tracker ve Varsayılan YAML Parametreleri

| Tracker (`YAML`) | `tracker_type` | `high_thresh` | `low_thresh` | `new_track_thresh` | `track_buffer` | `match_thresh` | `gmc_method` | `with_reid` | Özel / Kritik Varsayılan Ayar |
|---|---|---:|---:|---:|---:|---:|---|:---:|---|
| **`tracktrack.yaml`** | `tracktrack` | **`0.60`** | **`0.25`** | **`0.70`** | 30 | 0.70 | `sparseOptFlow` | `False` | `tai_thr=0.55`, `min_track_len=3` *(aşırı muhafazakâr eşikler)* |
| **`bytetrack.yaml`** | `bytetrack` | `0.25` | `0.10` | `0.25` | 30 | 0.80 | `None` | `False` | `fuse_score=True` |
| **`botsort.yaml`** | `botsort` | `0.25` | `0.10` | `0.25` | 30 | 0.80 | `sparseOptFlow` | `False` | `fuse_score=True`, `proximity_thresh=0.5` |
| **`ocsort.yaml`** | `ocsort` | `0.25` | `0.10` | `0.25` | 30 | 0.80 | `None` | `False` | `delta_t=3`, `inertia=0.2`, **`use_byte=False`** |
| **`deepocsort.yaml`** | `deepocsort` | `0.30` | `0.10` | `0.30` | 30 | 0.80 | `none` | `False` | `delta_t=3`, `inertia=0.2`, **`use_byte=False`** |
| **`fasttrack.yaml`** | `fasttrack` | `0.25` | `0.10` | `0.25` | 30 | 0.80 | `None` | `False` | **`init_iou_suppress=0.70`**, `occ_cover_thresh=0.70`, `occ_reappear_window=40` |

### 5.2. Bölüm A — 6 Tracker Ana Kıyaslama Sonuçları (`agnostic_nms=False`, Varsayılan YAML'lar)

| Run ID | GMC | `TrkFPS` | `E2E FPS` | `VRAM(R)` | Toplam Tespit | `IDs` | `<10f (%)` | `MedLen` *(kare)* | `Gap <=8` | `Gap >8` | `Jmp/1k` | `Flck%` | `d02+03 Mid` *(0.15–0.70)* | `d02+03 70+` *(ikiz kutu)* | `MaxOv` *(kare)* | `Surv%` *(Olay Sonrası)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tracktrack_default`** | `sparseOptFlow` | 25.54 | 21.11 | 178.0 MB | **37.859** *(−%30.5!)* | 123 | 1.63% | 259.0 | 109 | 8 | 0.00 | 0.46% | **0** | 0 | 0 | 47.1% |
| **`bytetrack_default`** | `None` | **47.65** | **35.85** | 178.0 MB | 54.458 | 425 | 40.00% | 21.0 | 256 | 56 | 0.00 | 1.16% | 14 | 347 | 69 | 35.5% |
| **`botsort_default`** | `sparseOptFlow` | 30.73 | 25.21 | 178.0 MB | 54.422 | 424 | 41.04% | 17.5 | 224 | 51 | 0.00 | 1.08% | 14 | 347 | 69 | 26.4% |
| **`ocsort_default`** | `None` | 45.97 | 34.77 | 178.0 MB | 53.241 | 424 | 41.51% | 17.0 | 480 | 72 | 0.00 | 1.27% | 14 | 347 | 69 | 35.2% |
| **`deepocsort_default`** | `none` | 45.07 | 33.95 | 178.0 MB | 50.744 | 428 | 45.09% | 14.5 | 550 | 79 | 0.00 | 1.14% | 14 | 347 | 69 | 36.2% |
| **`fasttrack_default`** | `None` | 46.05 | 34.64 | 178.0 MB | 53.408 | 277 | 23.47% | 88.0 | 282 | 49 | 0.00 | 0.62% | 14 | **0** | 14 | 21.2% |

#### Bölüm A Kritik Bulguları
1. **`tracktrack_default` Eşik Tuzağı:** `tracktrack.yaml` varsayılanında `new_track_thresh=0.70` ve `track_high_thresh=0.60` olduğu için `data/dev/` üzerindeki gerçek araç tespitlerinin **`%30.5`'ini hiç izlemeden elemiştir** (`54.458 → 37.859`; `dev_04_wrongway`'de `%56` kayıp, `dev_05_decel`'de `%36` kayıp, `dev_03_nearmiss`'teki `14` gerçek near-miss örtüşmesinin tamamı `0`'a düşmüştür). Bu nedenle varsayılan `tracktrack.yaml` kaza/gece tespitinde kullanılamaz.
2. **`agnostic_nms=False` Kaynaklı İkiz Kutu Zehirlenmesi:** `ByteTrack`, `BoT-SORT`, `OC-SORT` ve `DeepOCSORT` koşularının tamamında `dev_02+dev_03` üzerinde `347` adet `IoU >= 0.70` cross-class ikiz kutusu (`car+truck`) iki ayrı `track_id` olarak izlenmiş, medyan iz uzunluğunu yapay olarak `14–21` kareye düşürmüştür. `fasttrack_default` ise içindeki `init_iou_suppress=0.70` kuralıyla bunları kendiliğinden bastırmıştır (`d02+03 70+ = 0`, `MedLen = 88.0`).
3. **Tüm Adaylarda `0.00` Ardışık Işınlanma (`Jmp/1k`) ve `178 MB` Sabit Peak VRAM:** 6 tracker'ın tamamı RTX 3050 Ti'da yalnızca `122.84 MB` allocated / `178.0 MB` reserved VRAM tüketmiştir.

---

## 6. Aşama 2B Ablasyonları (`agnostic_nms=True` & Sabit CCTV `gmc_method: none`)

### 6.1. Bölüm B1 — `agnostic_nms=True` Etkisi (Öne Çıkan İlk 3 Aday, `data/dev/` Tamamı)

| Run ID | `TrkFPS` | `E2E FPS` | Toplam Tespit | `IDs` | `<10f (%)` | `MedLen` *(kare)* | `Gap <=8` | `Gap >8` | `Flck%` | `d02+03 Mid` | `d02+03 70+` | `MaxOv` | `Surv%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tracktrack_agnostic`** | 28.13 | 23.45 | 37.958 | 123 | 1.63% | 259.0 | 112 | 9 | 0.43% | 0 | 0 | 0 | 47.1% |
| **`bytetrack_agnostic`** | **46.65** | **35.12** | 52.948 | 269 | 22.30% | 90.0 | **190** | **51** | 0.63% | **14** | **0** | **14** | 33.3% |
| **`ocsort_agnostic`** | 45.47 | 34.30 | 51.803 | 257 | 20.23% | 96.0 | 407 | 71 | 0.60% | **14** | **0** | **14** | 34.8% |

- **`agnostic_nms=True` Zorunlu Kazanç Olarak Kanıtlandı:** `ByteTrack`'te `agnostic_nms=True` açılınca benzersiz ID sayısı `425 → 269` (`-%36.7`), `<10` kare kısa iz oranı `%40.0 → %22.3`, medyan iz uzunluğu **`21.0 → 90.0` kare (`4.29×` artış)**, sınıf titremesi `%1.16 → %0.63` ve toplam kopma `312 → 241` olmuştur. `dev_02+dev_03` içindeki `347` sahte `car+truck` ikiz kutusu `0`'a inerken `dev_03_nearmiss`'teki **`14/14` gerçek near-miss örtüşmesinin tamamı korunmuştur**.
- **`ocsort_agnostic` Neden 2 Kat Fazla Kopma Üretti (`478` vs `241`)?** `ocsort.yaml` varsayılanında `use_byte: false` geldiği için güveni `0.20–0.25` arasına düşen kutular 2. aşamada kurtarılamamıştır.

### 6.2. Bölüm B2 — Sabit CCTV Kamera Telafisi Kapatma (`gmc_method: none`, `agnostic_nms=False`)

| Run ID | GMC Önce → Sonra | `TrkFPS` Önce → Sonra | `E2E FPS` Önce → Sonra | Hız Artışı (`E2E`) | `IDs` | `MedLen` | `Surv%` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`tracktrack_nogmc`** | `sparseOptFlow` → `none` | 25.54 → **37.82** | 21.11 → **28.74** | **`+36.1%`** | 123 → 120 | 259.0 → 291.0 | 47.1% → 44.4% |
| **`botsort_nogmc`** | `sparseOptFlow` → `none` | 30.73 → **46.47** | 25.21 → **34.85** | **`+38.2%`** | 424 → 421 | 17.5 → 18.0 | 26.4% → 28.2% |

- Sabit CCTV kameralarda `sparseOptFlow` GMC çalıştırmak hiçbir takip kalitesi kazancı sunmadan **`%36–38` hız kaybına** yol açmaktadır.

---

## 7. Aşama 2B Adil Finalist Turu (`--fair-finalists`)

Varsayılan eşik farklarını ve GMC etkisini ortadan kaldırmak için en güçlü 3 mimari **birebir eşitlenmiş eşikler (`high=0.25, low=0.10, new=0.25, gmc=none`) + `agnostic_nms=True`** altında yeniden yarıştırılmıştır (`python experiments/phase2b_tracker_benchmark.py --fair-finalists`, çıktılar: `outputs/tracker_test/fair_finalists/`):
- **`bytetrack.yaml`:** Yerleşik standart config (sıfır değişiklik).
- **`ocsort_byte.yaml`:** `ocsort.yaml` üzerinde yalnızca `use_byte: true`.
- **`tracktrack_fair.yaml`:** `tracktrack.yaml` üzerinde `track_high_thresh: 0.25`, `track_low_thresh: 0.10`, `new_track_thresh: 0.25`, `gmc_method: none`.

### 7.1. Adil Finalistler Genel Kıyaslama Tablosu (`data/dev/` — 6 Video, `4.271` Temiz Kare, `agnostic_nms=True`)

| Finalist (`Run ID`) | `TrkFPS` | `E2E FPS` | Toplam Tespit | `IDs` | `<10f (%)` | `MedLen` *(kare / sn)* | `Gap <=8` | `Gap >8` | Toplam Gap | `Jmp/1k` | `Flck%` | `d02 Mid` | `d03 Mid` | `MaxOv` *(d02+03)* | `Surv%` | Danışman Skoru |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bytetrack_agnostic`** 🥇 | **46.93** | **35.50** | 52.948 | 269 | 22.30% | 90.0 / 3.90s | 190 | **51** | **241** | 0.00 | 0.63% | 0 | **14** | **14** | **33.3%** | **75.00 (#1)** |
| **`ocsort_byte_agnostic`** 🥈 | 44.41 | 33.29 | 52.915 | 255 | 19.22% | 112.0 / 5.04s | **186** | 57 | 243 | 0.00 | 0.63% | 0 | **14** | **14** | 31.1% | 66.79 (#2) |
| **`tracktrack_fair_agnostic`** | 40.03 | 31.14 | 54.937 | **244** | **15.98%** | **145.0 / 6.01s** | 345 | 66 | 411 | 0.00 | 0.63% | **12** | **0** | 10 | 26.2% | 41.50 (#3) |

### 7.2. Adil Finalistler Video Bazlı Kırılım Tablosu

| Video (`Temiz Kare`, `FPS`) | Finalist | `E2E FPS` | `det/f` | `IDs` | `<10f (%)` | `MedLen` *(kare)* | `Gap <=8 / >8` | `ov(mid / 70+)` | `MaxOv` *(kare)* | `Surv%` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev_01_normal.mp4`** (`1191`, `25.0`) | `bytetrack` | **37.67** | 14.848 | 87 | 16.09% | 153.0 | 73 / 9 | 392 / 10 | 57 | **33.3%** |
| **`dev_01_normal.mp4`** (`1191`, `25.0`) | `ocsort_byte` | 36.19 | 14.830 | 82 | 15.85% | 197.5 | **62 / 7** | 381 / 4 | 57 | 24.0% |
| **`dev_01_normal.mp4`** (`1191`, `25.0`) | `tracktrack_fair` | 31.72 | 15.054 | **70** | **11.43%** | **240.0** | 98 / 6 | 346 / 63 | 57 | 16.7% |
| **`dev_02_collision.mp4`** (`331`, `10.02`) | `bytetrack` | **34.89** | 7.613 | 33 | 42.42% | 15.0 | **25 / 4** | 0 / 0 | 0 | N/A |
| **`dev_02_collision.mp4`** (`331`, `10.02`) | `ocsort_byte` | 25.67 | 7.656 | **30** | **36.67%** | 15.5 | 27 / 6 | 0 / 0 | 0 | N/A |
| **`dev_02_collision.mp4`** (`331`, `10.02`) | `tracktrack_fair` | 29.36 | 7.915 | 33 | 42.42% | **17.0** | 54 / 6 | **12 / 0** | **10** | 0.0% |
| **`dev_03_nearmiss.mp4`** (`1046`, `30.0`) | `bytetrack` | **31.92** | 8.720 | 12 | 0.00% | 1046.0 | 1 / 10 | **14 / 0** | **14** | 0.0% |
| **`dev_03_nearmiss.mp4`** (`1046`, `30.0`) | `ocsort_byte` | 31.38 | 8.678 | 13 | 0.00% | 1046.0 | **1 / 8** | **14 / 0** | **14** | 0.0% |
| **`dev_03_nearmiss.mp4`** (`1046`, `30.0`) | `tracktrack_fair` | 29.61 | 8.939 | **11** | 0.00% | 1046.0 | 10 / 16 | **0 / 0** | 0 | N/A |
| **`dev_04_wrongway.mp4`** (`808`, `29.97`) | `bytetrack` | **37.87** | 20.707 | 95 | 20.00% | 95.0 | **63 / 17** | 681 / 1 | 133 | 40.0% |
| **`dev_04_wrongway.mp4`** (`808`, `29.97`) | `ocsort_byte` | 32.80 | 20.743 | 91 | 18.68% | 95.0 | 61 / 22 | 693 / 1 | 133 | **46.9%** |
| **`dev_04_wrongway.mp4`** (`808`, `29.97`) | `tracktrack_fair` | 33.59 | 22.009 | **90** | **12.22%** | **134.0** | 144 / 29 | 821 / 1 | **135** | 40.0% |
| **`dev_05_decel.mp4`** (`423`, `30.0`) | `bytetrack` | **35.23** | 11.501 | 21 | 19.05% | 335.0 | **11 / 3** | 948 / 2 | 325 | **23.1%** |
| **`dev_05_decel.mp4`** (`423`, `30.0`) | `ocsort_byte` | 35.01 | 11.468 | **18** | 5.56% | 338.0 | 14 / 4 | 910 / 2 | 248 | 10.0% |
| **`dev_05_decel.mp4`** (`423`, `30.0`) | `tracktrack_fair` | 30.10 | 12.184 | 19 | **0.00%** | **403.0** | 10 / 6 | 1471 / 73 | 325 | 7.1% |
| **`dev_06_dark.mp4`** (`472`, `20.0`) | `bytetrack` | 36.03 | 4.294 | 21 | 42.86% | 15.0 | **17 / 8** | 124 / 9 | 40 | 25.0% |
| **`dev_06_dark.mp4`** (`472`, `20.0`) | `ocsort_byte` | **37.94** | 4.303 | 21 | 33.33% | 17.0 | 21 / 10 | 134 / 8 | 40 | 16.7% |
| **`dev_06_dark.mp4`** (`472`, `20.0`) | `tracktrack_fair` | 31.69 | 4.451 | 21 | **28.57%** | **26.0** | 29 / 3 | 96 / 25 | **82** | **50.0%** |

---

## 8. Aşama 2B Mühendislik Değerlendirmesi ve Karar Önerisi

1. **`bytetrack.yaml` + `agnostic_nms=True` (1. Öneri — En Dengeli & Sıfır Özel YAML Bakımı):**
   - Danışman sıralamasında net **#1 (`75.00`)**: en yüksek hız (`35.50 E2E FPS`), en az ağır kopma (`51`), en yüksek olay sonrası ID hayatta kalma (`%33.3`), `dev_03_nearmiss` `14/14` tam koruma ve `ACCIDENT` (CVPRW 2025) makalesindeki sabit CCTV standardıyla birebir uyum. Hiçbir özel tracker YAML dosyası gerektirmez.
2. **`ocsort_byte.yaml` (`use_byte: true`) + `agnostic_nms=True` (Güçlü 2. Seçenek):**
   - `use_byte: true` açıldığında kopma sayısı `478 → 243` seviyesine inerek `ByteTrack` (`241`) ile eşitlenmiş; parçalanmada (`255` vs `269 ID`, `%19.2` vs `%22.3` kısa iz, `112` vs `90` kare medyan iz) ve `dev_05_decel` (`%5.56` kısa iz) / `dev_06_dark` (`%33.3` kısa iz) kliplerinde `ByteTrack`'ten bir adım daha uzun izler üretmiştir. Bedeli `-2.2 FPS` (`33.29` vs `35.50`), `-2.2` puan `Surv%` (`%31.1` vs `%33.3`) ve repoda 1 adet özel YAML dosyası tutmaktır.
3. **`tracktrack_fair.yaml` Neden 3. Sırada Kaldı?**
   - Eşikler eşitlenince tespit kaybı (`54.937`) düzelmiş ve en uzun medyan izi (`145.0` kare) üretmiştir; ancak `tai_thr: 0.55` nedeniyle `dev_03_nearmiss` etkileşimini hâlâ tamamen kaçırmış (`0/14`), toplam kopması (`411`) diğer iki finalistin `%70` üzerinde kalmış ve `dev_01` (`63`) / `dev_05` (`73`) videolarında aşırı `IoU >= 0.70` üst üste binen kutu üretmiştir.

> **Görsel Doğrulama ve Onay Kapısı (`⛔ Approval on 2B winner`):** Son karar öncesinde 3 finalistin seçilen tek bir `data/dev/` videosu üzerinde kare kare ve zaman çizelgesiyle incelenmesi için **`colab-notebooks/03_phase2b_tracker_finalists_demo.ipynb`** defteri ve `outputs/tracker_test/fair_finalists/` yan yana videoları hazırlanmıştır. Ekip onayının ardından kazanan ikili `configs/default.yaml` içinde kilitlenip **Aşama 2C (`src/detect_track.py`)** geliştirilecektir.
