# SWE 417 — Project-9: Faz 2 — Dedektör (`YOLO26`) & Tracker Kıyaslama Protokolü ve Tasarım Dokümanı

> **İlgili Modüller:** Deneyler (`Proje/Codes/experiments/`), Merkezi Ayarlar (`Proje/Codes/configs/default.yaml`) ve Final Modül (`Proje/Codes/src/detect_track.py`)  
> **Mimari Konumu:** Katman 1 (Nesne Tespiti) & Katman 2 (Çoklu Nesne Takibi) — Katman 0 (`src/preprocess.py`) çıktısını temiz araç yörüngelerine dönüştüren temel motor  
> **Sınıf Kapsamı:** Yalnızca motorlu araçlar (`vehicle_ids: [2, 3, 5, 7]` → `car`, `motorcycle`, `bus`, `truck`)  
> **Donanım & Çalışma Politikası:** `device: "auto"` (`cuda → mps → cpu`; CUDA'da FP16); lokal referans donanım **RTX 3050 Ti (4 GB VRAM)**  
> **Data Leakage Kuralı (Değişmez):** Tüm model/çözünürlük/tracker kıyaslamaları ve görsel incelemeler **yalnızca `data/dev/` (6 video)** üzerinde yürütülür; `data/test_25/` Faz 7'ye kadar mühürlü kalır.

---

## 1. Faz 2'nin Amacı ve Literatür Dayanağı

Sonraki tüm fazlar (Faz 3 kinematik türevler, Faz 4 şerit akış haritası, Faz 5 ters yön/ani fren, Faz 6 near-miss/çarpışma) iki temel sorunun doğruluğuna dayanır:
1. **Detection (Katman 1):** *"Bu karedeki motorlu araçlar tam olarak nerede?"*
2. **Tracking (Katman 2):** *"Bu karedeki araç, bir önceki karedeki hangi araçla aynı?"*

### Literatür Referansı (`ACCIDENT-DATASEt.pdf`)
- **Konum:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 6** *(bildiri sayfa 690)*, **Bölüm 6 (`Baselines` — `Object tracklets`)**, **Sol Sütun**
- **Birebir Alıntı:**
  > *"In each video, we detect and track selected agent categories (e.g., car, bus, truck) to obtain stable tracklets for the heuristic baselines. For detection, we use YOLO11x [20] (conf: 0.15, NMS IoU: 0.7) with an input-scaling policy that sets the detector input to 640 px when the longer image side is ≤750 px and to 1280 px otherwise; all boxes are mapped back to the native resolution. To produce per-object tracklets, we use ByteTrack (IoU match threshold 0.7, track buffer 30 frames)."*
- **Project-9 Uyarlamamız:**
  - `ACCIDENT` makalesi sabit CCTV'de **YOLO + ByteTrack** yaklaşımının ve yüksek çözünürlüklü giriş boyutunun küçük/uzak kavşak araçları için önemini doğrulamıştır.
  - Ancak `YOLO11x @ 1280 px`, lokal **4 GB VRAM** bütçesi için aşırı ağırdır. Bu nedenle projemizde daha güncel ve hafif olan **`YOLO26`** (`yolo26s.pt` ve `yolo26m.pt`, `imgsz=640` vs `960`) mimarisini test ediyor; takipçi tarafında ise yalnızca `ByteTrack`'e körlemesine bağlanmak yerine **`ByteTrack`**, **`TrackTrack`** ve **`BoT-SORT`** adaylarını aynı `data/dev/` kliplerinde nesnel metriklerle kıyaslıyoruz.

---

## 2. Temel Mimari Kurallar

```mermaid
flowchart LR
    A["Katman 0\nsrc/preprocess.py\niter_clean_frames(thresh=0.02)"] --> B["Katman 1\nYOLO26 (s / m)\nclasses=[2, 3, 5, 7]"]
    B --> C["Katman 2\nSeçilen Tracker\n(ByteTrack / TrackTrack / BoT-SORT)"]
    C --> D["İki Katmanlı Sınıf\nentity_group = 'vehicle'\ndominant_class = majority_vote(id)"]
    D --> E["Standart Zaman-Serisi\n(frame_idx, t, dt, track_id,\nbbox, conf, entity_group, dominant_class)"]
    E --> F["Faz 3+: Kinematik, ROI,\nAnomali & Lokal Optical Flow"]
```

### 2.1. Katman 0 (`src/preprocess.py`) ile Zorunlu Entegrasyon
- Hem Faz 2 kıyaslama deneyleri hem de final `src/detect_track.py` modülü, videoları doğrudan `cv2.VideoCapture` ile değil **`iter_clean_frames(video_path, duplicate_diff_thresh=0.02, diff_resize_width=320)`** üzerinden okur.
- **Neden?** `dev_05_decel.mp4` içinde doğrulanan `%12.06` oranındaki tekrarlı/donmuş CCTV kareleri (`docs/phases/phase1-preprocess/report.md`) tracker'a girmeden ayıklanır; böylece Kalman filtresi duraksamaz ve gerçek `(frame_idx, timestamp_sec, dt)` zaman damgaları doğrudan yörünge tablosuna aktarılır.

### 2.2. Video Bazlı Tracker Durum (*State*) Sıfırlama Kuralı
- Ultralytics `model.track(frame, persist=True, ...)` akışında takipçi iç durumu (*track IDs*, Kalman kovaryansları) `model.predictor` nesnesinde tutulur.
- Farklı bir videoya veya farklı bir tracker adayına geçerken eski videonun ID/durum bilgisinin sızmaması için **her video başlangıcında tracker state'i mutlaka sıfırlanır** (ör. `model.predictor = None` veya yeni `YOLO(model_path)` örneği).

### 2.3. İki Katmanlı Sınıf Tasarımı (`entity_group` + `dominant_class`)
Sabit CCTV sahnelerinde özellikle uzak, karanlık veya kısmen örtülü karelerde aynı araç bir kare `car`, sonraki kare `truck` veya `bus` olarak sınıflandırılabilir (*class flickering*). Bunu çözmek için iki katmanlı bir yapı uygulanır:
1. **Katman A — Üst-Sınıf (`entity_group`):** Motorlu araç sınıflarının tamamı (`car=2`, `motorcycle=3`, `bus=5`, `truck=7`) takip ve genel anomali akışında tek ortak **`"vehicle"`** üst-sınıfında değerlendirilir. Böylece sınıf titremesi ID kopmasına veya kural kesintisine neden olmaz.
2. **Katman B — Sabitlenmiş Alt-Sınıf (`dominant_class`):** Ham sınıf bilgisi (`raw_class`) atılmaz; her `track_id` için yaşam süresi boyunca gelen ham tespitler üzerinden **çoğunluk oylaması** (*majority voting*; eşitlik durumunda ilgili sınıfa ait toplam güven skoru `sum(conf)` yüksek olan kazanır) uygulanarak araca tek bir kararlı sınıf atanır.
   - **Sonraki fazlara faydası:** Faz 3'te `motorcycle` vs `bus/truck` ölçek-normalize hız/ivme dengesi, Faz 6'da büyük araçların yan şerit perspektif örtüşmesi için IoU toleransı ve Faz 7'de araç sınıfı bazlı hata analizi.

---

## 3. İki Aşamalı Kıyaslama Protokolü (Yalnızca `data/dev/` — 6 Video)

Klasör hijyeni kuralı gereği tüm lokal `.py` deneysel kıyaslama kodları **`Proje/Codes/experiments/`** altında yürütülür (`colab-notebooks/` yalnızca `.ipynb` defterleri içindir); `Proje/Codes/src/` içine yalnızca kazanan ikili kilitlendikten sonra final `src/detect_track.py` yazılır.

### 3.1. Aşama 2A — Dedektör Kıyaslaması (`YOLO26s` vs `YOLO26m` & `imgsz` / `NMS`)
- **Sabit tutulan ayarlar:** `tracker="bytetrack.yaml"`, `conf=0.20`, `iou=0.70`, `classes=[2, 3, 5, 7]`, `device="auto"`, `half=True` (CUDA), Katman 0 `iter_clean_frames(thresh=0.02)`.
- **Test edilecek 4 ana konfigürasyon:**
  1. `yolo26s.pt @ imgsz=640`
  2. `yolo26s.pt @ imgsz=960`
  3. `yolo26m.pt @ imgsz=640`
  4. `yolo26m.pt @ imgsz=960`
- **Ek kontrol (Örtüşme & NMS davranışı):** `dev_02_collision.mp4` ve `dev_03_nearmiss.mp4` üzerinde `YOLO26`'nın varsayılan end-to-end çıkarım modu ile standart/farklı `iou` / `nms` ayarlarının çarpışma anındaki çift-araç örtüşmesine etkisi gözlemlenir.
- **Ölçülecek Dedektör Metrikleri:**

| Metrik | Ne Ölçer? | Neden Önemli? |
|---|---|---|
| **Ortalama FPS & Toplam Süre** | Çıkarım hızı | 25 test videosu ve canlı/yarı-canlı CCTV uygulanabilirliği |
| **Peak GPU VRAM (MB)** | Bellek zirvesi (`torch.cuda.max_memory_allocated`) | Lokal RTX 3050 Ti **4 GB VRAM** sınırında OOM riskini önleme |
| **Kare Başına Ort. Tespit (`det/frame`)** | Tespit duyarlılığı (özellikle `dev_06_dark` ve uzak açılar) | Gece ve uzak araç kaçırmalarını (`False Negative`) yakalama |
| **Ortalama Güven (`mean_conf`)** | Tespit kararlılığı | Düşük kaliteli/gürültülü kutu patlamasını ayırt etme |
| **Sınıf Titreme Oranı (`class_flicker_pct`)** | Aynı `track_id` içinde ham sınıfın değişme sıklığı | Dedektör tutarlılığı ve iki katmanlı sınıf tasarımının etkisini ölçme |
| **Yüksek Örtüşmeli Çift (`pairs_iou>=0.15`)** | Yakın/çarpışan araçların aynı karede birlikte tespiti | `dev_02_collision` ve `dev_03_nearmiss` anında iki aracın da kaybolmaması |

### 3.2. Aşama 2B — Tracker Kıyaslaması (`ByteTrack` vs `TrackTrack` vs `BoT-SORT`)
- **Girdi:** Aşama 2A'da seçilen kazanan `YOLO26` modeli + `imgsz` + Katman 0 `iter_clean_frames(thresh=0.02)`.
- **Adaylar:**
  1. **`bytetrack.yaml`:** İki aşamalı (high-conf + low-conf) ilişkilendirme; örtüşme/çarpışma anında düşük güvenli kutuları kurtarmada güçlü.
  2. **`tracktrack.yaml`:** Çoklu ipucu maliyeti ile muhafazakâr ve düşük ID-switch'li uzun izler hedefleyen güncel `ultralytics` takipçisi.
  3. **`botsort.yaml`:** Kamera hareketi telafisi (GMC) destekli yedek aday *(özellikle `test_21_normal` gibi yavaş hareketli veya rüzgârla titreyen kameralarda avantaj/hız maliyeti incelenir)*.
- **Ölçülecek Tracker Metrikleri (Ground-truth etiket gerektirmeyen nesnel vekil metrikler):**

| Kriter (`roadmap.md`) | Ölçülecek Metrik | İdeal Yön |
|---|---|---|
| **1. İz Parçalanması** | Toplam benzersiz `track_id` sayısı | Makul / düşük (gereksiz ID patlaması olmamalı) |
| **1. İz Parçalanması** | Kısa/parçalanmış iz oranı (`< 10` geçerli kare süren ID %) | **Düşük** |
| **1. İz Parçalanması** | Medyan & ortalama iz süresi (kare ve saniye) | **Yüksek** |
| **2. ID Switch & Süreklilik** | İz içi kopma sayısı (`track_gaps`: aynı ID'de ≥1 geçerli kare boşluk) | **Düşük** |
| **2. ID Switch & Süreklilik** | Ani ışınlanma / ID-switch vekili (`jump_anomalies`: ardışık merkez kayması `> 1.5 × sqrt(w·h)`) | **Düşük** |
| **3. Örtüşme / Çarpışma Koruması** | `dev_02_collision` & `dev_03_nearmiss` içinde `IoU >= 0.15` iken eşzamanlı iz korunan kare sayısı ve en uzun kesintisiz örtüşme süresi | **Yüksek** |
| **4. Performans** | Tracker dahil toplam FPS | Yüksek / gerçekçi |

### 3.3. İnsan Gözüyle Görsel Doğrulama (`outputs/tracker_test/`)
Nicel vekil metrikler tek başına yeterli değildir; özellikle çarpışma ve gece sahnelerinde insan gözüyle son teyit alınır:
- En kritik 3 geliştirme videosu için (**`dev_02_collision.mp4`**, **`dev_03_nearmiss.mp4`**, **`dev_06_dark.mp4`**) 3 tracker'ın (`ByteTrack`, `TrackTrack`, `BoT-SORT`) üzerinde **Track ID + `dominant_class` + `conf` + yörünge izi** çizilmiş karşılaştırma videoları `Proje/Codes/outputs/tracker_test/` altına kaydedilir.
- Tüm nicel tablolar ve karar önerisi **`Proje/Codes/docs/phases/phase2-detect-track/benchmark-report.md`** dosyasına raporlanır.

---

## 4. Aşama 2C — Final Modül (`src/detect_track.py`) Tasarım Sözleşmesi

Aşama 2A + 2B sonuçları incelenip kazanan `YOLO26 + Tracker` ikilisi onaylandıktan sonra:
1. Kazanan ayarlar `Proje/Codes/configs/default.yaml` içinde kilitlenir.
2. `Proje/Codes/src/detect_track.py` kalıcı modülü yazılır.
3. Her video için üretilecek standart zaman-serisi şeması (Faz 3 `src/kinematics.py` girdisi):

| Sütun | Tip | Açıklama |
|---|---|---|
| `frame_idx` | `int` | Orijinal videodaki 0-tabanlı kare indeksi (Katman 0) |
| `timestamp_sec` | `float` | `frame_idx / fps` saniye damgası (Katman 0) |
| `dt` | `float` | Önceki kabul edilen kareden bu yana geçen gerçek süre (Katman 0) |
| `track_id` | `int` | Tracker tarafından atanan araç kimliği |
| `x1`, `y1`, `x2`, `y2` | `float` | Orijinal video çözünürlüğünde bounding box piksel koordinatları |
| `conf` | `float` | Dedektör güven skoru (`0–1`) |
| `raw_class` | `str` | O karedeki ham COCO araç sınıfı (`car`, `motorcycle`, `bus`, `truck`) |
| `entity_group` | `str` | Sabit üst-sınıf (`"vehicle"`) |
| `dominant_class` | `str` | Track ID boyunca çoğunluk oylamasıyla sabitlenmiş araç sınıfı |

---

## 5. Faz 2 Bitti Kriteri (Definition of Done)
- `data/dev/` (6 video) üzerinde Aşama 2A (`YOLO26s` vs `YOLO26m`, `640` vs `960`) ve Aşama 2B (`ByteTrack` vs `TrackTrack` vs `BoT-SORT`) kıyaslamaları tamamlanıp `docs/phases/phase2-detect-track/benchmark-report.md` olarak raporlandı.
- Kritik `dev` videolarında (`dev_02_collision`, `dev_03_nearmiss`, `dev_06_dark`) görsel doğrulama yapıldı ve kazanan ikili `configs/default.yaml` içinde kilitlendi.
- Final `src/detect_track.py` modülü Katman 0 + iki katmanlı sınıf tasarımıyla yazıldı ve `data/dev/` üzerinde temiz zaman-serisi çıktısı ürettiği doğrulandı.
- `data/test_25/` klasörüne Faz 2 boyunca **hiç dokunulmadı**.
