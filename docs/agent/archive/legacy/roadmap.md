# SWE 417 — Project-9: Uygulama Yol Haritası (`roadmap.md`)

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Teknik Referans:** `Proje/Codes/docs/tools-and-reasons.md`  
> **Çalışma Prensibi:** Her faz öncesinde ilgili tasarım kararlarını birlikte netleştir → kodu oluştur → "Bitti Kriteri" ile doğrula → bir sonraki faza geç.  
> **Klasör & GitHub Hijyeni Kuralı:** Lokal `.py` deney/benchmark scriptleri `Proje/Codes/experiments/` altında, `.ipynb` defterleri `Proje/Codes/colab-notebooks/` altında yapılır; `Proje/Codes/src/` klasörüne **yalnızca final projede kullanılacak** kesinleşmiş modüller eklenir. `colab-notebooks/` altındaki notebook'lar GitHub'a pushlanmadan önce mutlaka **Clear All Outputs** yapılmalıdır.

---

## Faz Özeti ve İlerleme Takibi

| Faz | Başlık | İlgili Katman (`tools-and-reasons.md`) | Durum |
|---|---|---|---|
| **Faz 0** | `dip-project` Conda Ortamı & Proje İskeleti | Ortam & Altyapı | `[x]` Tamamlandı |
| **Faz 1** | Veri Toplama (Dev + Mühürlü Test Seti) & Veri Hijyeni | Katman 0 | `[x]` Tamamlandı |
| **Faz 2** | Dedektör (`YOLO26`) & Tracker Kıyaslamalı Seçimi | Katman 1 & Katman 2 | `[ ]` Devam Ediyor |
| **Faz 3** | Yörünge Temizleme & Ölçek-Normalize Kinematik | Katman 3 | `[ ]` Başlanmadı |
| **Faz 4** | Hibrit ROI & Akış Yönü Haritası | Katman 4 | `[ ]` Başlanmadı |
| **Faz 5** | Tekil Araç Anomalileri: Ters Yön & Ani Yavaşlama | Katman 5A | `[ ]` Başlanmadı |
| **Faz 6** | Etkileşimli Anomaliler + Lokal Optical Flow & OSD: Near-Miss & Çarpışma | Katman 5B | `[ ]` Başlanmadı |
| **Faz 7** | 25 Test Videosu Değerlendirme, Görselleştirme & Raporlama | Katman 6 | `[ ]` Başlanmadı |

---

## Faz 0 — Ortam Kurulumu & Proje İskeleti (`dip-project`) — ✅ Tamamlandı

### Neden Bu Fazı Yapıyoruz?
Bilgisayardaki farklı projelerin Python, PyTorch ve CUDA sürümleri birbirini sıkça bozar. İzole bir `dip-project` Conda ortamı kurup ilk adımda `device: "auto"` mantığıyla (NVIDIA GPU varsa CUDA, Apple Silicon varsa MPS, GPU yoksa CPU) ortamın hatasız çalıştığını doğrulamak, ileride saatler kaybettirecek sürüm ve donanım çakışmalarını en baştan önler. Baştan düzenli bir klasör yapısı kurmak ise yeni modüller eklendikçe projenin karmaşıklaşmasını engeller.

### Yapılacaklar
- [x] `dip-project` isimli Conda environment oluşturma (Python 3.12.16, `PYTHONNOUSERSITE=1` ile izole edildi).
- [x] Gerekli bağımlılıkları kurma (NVIDIA GPU'lu bilgisayarlarda CUDA'lı `torch 2.14.1+cu126`, GPU'suz ekip bilgisayarlarında standart CPU `torch` + `ultralytics 8.4.216`, `opencv-python 5.1.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `matplotlib 3.11.2`, `supervision 0.32.0`, `lap 0.5.14`, `pyyaml`, `yt-dlp`).
- [x] Donanım bağımsız (`device: "auto"`: `cuda → mps → cpu`) doğrulama ve duman testi (`smoke_test.py` ve `configs/default.yaml` hem GPU+FP16 hem CPU+FP32 uyumlu hale getirildi; RTX 3050 Ti CUDA'da `yolo26s.pt` FP16 peak VRAM **71.32 MB**, `bytetrack.yaml` / `tracktrack.yaml` / `botsort.yaml` doğrulandı).
- [x] Proje klasör iskeletinin `Proje/Codes/` altında oluşturulması (`src/`, `configs/default.yaml`, `docs/`, `colab-notebooks/`, `data/dev/`, `data/test_25/`, `outputs/`, `requirements.txt`, `.gitignore`, `README.md`):
  ```text
  Proje/Codes/
  ├── docs/             # Proje dokümanları (roadmap.md, tools-and-reasons.md, dataset/, phases/)
  ├── experiments/      # Lokal .py kıyaslama, benchmark ve parametre deney scriptleri
  ├── colab-notebooks/  # Yalnızca Jupyter / Colab .ipynb defterleri (push öncesi Clear All Outputs!)
  ├── src/              # Yalnızca final projede kullanılacak modüller (preprocess, detect_track, kinematics, roi, anomalies, eval)
  ├── configs/          # Parametre, tracker ve ROI JSON/YAML dosyaları (default.yaml)
  ├── data/
  │   ├── dev/          # Geliştirme ve ayar için 4–6 kliplik mini-set
  │   └── test_25/      # Mühürlü 25+ orijinal test videosu (yalnızca Faz 7'de kullanılır)
  ├── outputs/          # Çıktı videoları, olay JSON/CSV logları, grafikler
  ├── .gitignore
  ├── README.md
  ├── requirements.txt
  └── smoke_test.py
  ```

### Bitti Kriteri (Definition of Done)
✅ `dip-project` ortamında `smoke_test.py` (`device: "auto"` ile hem GPU/CUDA hem CPU uyumlu; `yolo26s.pt` + tüm paketler + 3 tracker konfigürasyonu) hatasız doğrulandı.

---

## Faz 1 — Veri Toplama (Dev + Mühürlü Test Seti) & Veri Hijyeni (Katman 0) — ✅ Tamamlandı

### Neden Bu Fazı Yapıyoruz?
Bu fazda hem geliştirme setini (`data/dev/` — 6 video) hem de final test setini (`data/test_25/` — 25 orijinal video) **tek seferde** toplayıp doğrulayarak ilerleriz. Bunun 4 kritik sebebi vardır:
1. **Zaman tasarrufu:** Video araştırması tek seferde yapılıp `dev` / `test_25` ayrımı baştan kilitlenir; aynı araştırma iki kez tekrarlanmaz.
2. **Erken kalite güvencesi:** `src/preprocess.py` doğrulayıcısı ile tüm test videolarının **≥ 512×512 çözünürlük**, **≥ 15 sn süre** ve **donmuş kare** kontrolü ilk fazdan garantiye alınır (son günde bozuk/kısa video krizi yaşanmaz).
3. **Faz 7 yükünü hafifletme:** Videolar toplanırken olay türü ve yaklaşık saniyesi erken `ground_truth.csv` tablosuna işlenir; böylece Faz 7'de sıfırdan video toplama ve baştan etiketleme yapılmaz.
4. **CCTV donmuş kare tuzağını önlemek:** Gerçek güvenlik kameraları kodlama hataları nedeniyle sıkça 1–2 kare boyunca aynı görüntüyü tekrarlar. Bu tekrarlı kareler temizlenmezse, hızla ilerleyen bir araç iki aynı kare arasında 0 piksel hareket etmiş görünür ve sistem her donmada *"tüm araçlar aniden sert fren yaptı!"* şeklinde sahte alarm üretir (`ACCIDENT` makalesi bulgusu).

> **Altın Kural (Data Leakage Önlemi — Değişmez):**  
> `data/test_25/` videoları Faz 1'de toplanıp yalnızca teknik doğrulamadan (çözünürlük, süre, donmuş kare) geçirildikten sonra **mühürlenir**. Tüm geliştirme, tracker seçimi (Faz 2) ve eşik/kural ayarı (Faz 3–6) **yalnızca `data/dev/` üzerinde** yapılır.

### Yapılacaklar
- [x] Geliştirme için **6 sabit CCTV kavşak klibi** seçildi ve `Proje/Codes/download_dev_videos.py` ile `Proje/Codes/data/dev/` altına indirilebilir hale getirildi (`dev_01_normal` – `dev_06_dark`).
- [x] **25 orijinal test videosu** (`data/dev/` ile **0 ortak ID**) belirlendi, manuel olarak incelenip gerçek olay etiketlerine göre adlandırıldı ([dataset/test_25_ground_truth.md](dataset/test_25_ground_truth.md)) ve `Proje/Codes/download_test25_videos.py` ile `Proje/Codes/data/test_25/` altına indirilebilir hale getirildi (`test_05`, `test_21`, `test_22`, `test_23`, `test_24`, `test_25` otomatik başlangıç kesiti kırpmalı; `<512p` inen 3 kaynak otomatik Lanczos `576p` normalizasyonlu).
- [x] Video okuyucu + metadata doğrulama modülü (`src/preprocess.py` + `configs/default.yaml`: çözünürlük ≥ 512×512, süre ≥ 15 sn, FPS, kare sayısı) ve klasör bazlı toplu denetim komutu (`python -m src.preprocess --dir data/dev --check-duplicates`); tasarım gerekçeleri [phases/phase1-preprocess/design.md](phases/phase1-preprocess/design.md) içinde belgelendi.
- [x] **Donmuş/tekrarlı kare filtresi (`cv2.absdiff`)** ve atlanan kareleri hesaba katan gerçek zaman adımı `(frame_idx, timestamp_sec, dt, frame)` generator mekanizması; yalnızca `data/dev/` üzerinde kalibre edilen **`duplicate_diff_thresh: 0.02`** eşiği ile doğrulandı ([phases/phase1-preprocess/report.md](phases/phase1-preprocess/report.md): `dev_05_decel` içindeki %12.06 gerçek donmuş kare temizlendi, gece/normal kliplerde %98.54+ kare korundu).
- [x] `data/dev/` (6/6) `src/preprocess.py` ile doğrulandı; `data/test_25/ground_truth.csv` (32 olay satırı, 25/25 disk eşleşmesi) oluşturulup `.gitignore` istisnası (`!data/test_25/ground_truth.csv`) eklendi ve `data/test_25/` klasörü Faz 7'ye kadar **mühürlendi**.

### Video Seçim Kuralları (4 Kırmızı Çizgi — Olası Yedekleme/Değişimler İçin)
1. **Sabit CCTV kamerası:** Araç içi kamera (**dashcam**) veya elde çekilmiş hareketli/sallanan video **olmamalı**.
2. **Kesintisiz tek kamera açısı:** Haber montajı, slow-motion tekrar (*replay*), ekran bölme veya görüntüyü kapatan büyük yazılar **olmamalı** (kesintisiz ≥ 15 sn sabit açı; ideal aralık 15–45 sn).
3. **Ders teknik alt sınırları:** Çözünürlük **≥ 512×512** (tercihen 720p / 1080p) ve süre **≥ 15 saniye**.
4. **Sıfır çakışma:** Tüm test videoları birbirinden **farklı orijinal videolar** olmalı ve `data/dev/` ile hiçbir ortak klip bulunmamalı.

### Kesinleşmiş Video Dağılım Planı (25 Test + 6 Dev)

> **Doğrulama:** 25 test videosu ile 6 dev videosu arasında **sıfır örtüşme (0 ortak ID)** vardır ve 25 test videosunun tamamı birbirinden farklı orijinal kayıtlardır (`≥ 25` ders şartını karşılar).

| Kategori / Etiket Kombinasyonu | `data/test_25/` (25 Video) | `data/dev/` (6 Video) | Değerlendirmedeki Rolü |
|---|---:|---:|---|
| **Çarpışma (`collision` — tekil)** | **8** (`test_01–03`, `05–06`, `09–10`, `15`) | **1** (`dev_02_collision.mp4`) | Çarpışma tespiti (Recall / $\mathcal{T}, \mathcal{S}$) |
| **Ani Yavaşlama + Çarpışma (`sudden_decel + collision`)** | **5** (`test_04`, `07`, `16–18`) | **1** (`dev_05_decel.mp4`) | Çarpışma öncesi ani sert fren + çarpışma ayrımı |
| **Ters Yön + Çarpışma (`wrong_way + collision`)** | **1** (`test_08`) | — | Çoklu anomali (ters yön kaynaklı çarpışma) |
| **Kıl Payı Atlatma (`near_miss`)** | **4** (`test_11–14`) | **1** (`dev_03_nearmiss.mp4`) | Fiziksel temas olmadan tehlikeli yaklaşma ayrımı |
| **Normal Kavşak Trafiği (`normal`)** | **4** (`test_19–22`) | **1** (`dev_01_normal.mp4`) | Yanlış alarm oranı (**FAR**) ölçümü |
| **Ters Yön (`wrong_way` — tekil)** | **3** (`test_23–25`) | **1** (`dev_04_wrongway.mp4`) | Şerit/akış yönü ihlali tespiti |
| **Gece / Zorlu Açı (`dark_stress`)** | *(yukarıdaki 25 videonun içinde gece/farklı açılar dahil)* | **1** (`dev_06_dark.mp4`) | Dedektör/tracker stres testi |
| **TOPLAM** | **25** *(14 collision, 5 sudden_decel, 4 near_miss, 4 wrong_way, 4 normal kapsama)* | **6** | *(0 ortak ID)* |

### Kesinleşmiş 25 Test Videosu Listesi (`Proje/Codes/data/test_25/`)

> Detaylı olay saniyeleri, olay bazlı düz çizelge ve teknik ölçüm tablosu için bkz. [dataset/test_25_ground_truth.md](dataset/test_25_ground_truth.md).

| # | Dosya Adı | Kategori | Kaynak Linki | Not |
|---:|---|---|---|---|
| 1 | `test_01_collision.mp4` | `collision` | https://www.youtube.com/watch?v=jbV7Wqewr6I | Olay: `0:07` |
| 2 | `test_02_collision.mp4` | `collision` | https://www.youtube.com/watch?v=AZnTbfEl6kc | Gece (`0:06–0:09`) |
| 3 | `test_03_collision.mp4` | `collision` | https://www.youtube.com/watch?v=R41ZDs9YUBQ | Olay: `0:10–0:12` |
| 4 | `test_04_collision_sudden_decel.mp4` | `collision+sudden_decel` | https://www.youtube.com/watch?v=o11NqqF5_yc | UK soldan trafik (`0:13–0:15–0:18`) |
| 5 | `test_05_collision.mp4` | `collision` | https://www.youtube.com/watch?v=pLtgToWhgX0 | Otomatik kırpma (`*0:00-0:16`) |
| 6 | `test_06_collision.mp4` | `collision` | https://www.youtube.com/watch?v=qDio9AYOH7I | Gece MOBESE, ikili çarpışma (`0:11`, `0:13–0:15`) |
| 7 | `test_07_sudden_decel_collision.mp4` | `sudden_decel+collision` | https://www.youtube.com/watch?v=iIFMqjbmpBE | Multiple collision (`0:06–0:07` / `0:07–0:12`) |
| 8 | `test_08_wrong_way_collision.mp4` | `wrong_way+collision` | https://www.youtube.com/watch?v=F_a10LdsGXU | MOBESE (480p → 576p Lanczos; `0:00–0:04` / `0:04–0:10`) |
| 9 | `test_09_collision.mp4` | `collision` | https://www.youtube.com/watch?v=hbjg2Caqm3U | Multiple collision (`0:03–0:11`) |
| 10 | `test_10_collision.mp4` | `collision` | https://www.youtube.com/watch?v=tCGJlcT81EI | KGYS MOBESE (`0:14–0:16`) |
| 11 | `test_11_near_miss.mp4` | `near_miss` | https://www.youtube.com/watch?v=wS-9fpw406U | Olay: `0:11–0:13` |
| 12 | `test_12_near_miss.mp4` | `near_miss` | https://www.youtube.com/watch?v=_-vcyti4-44 | Olay: `0:16–0:18` |
| 13 | `test_13_near_miss.mp4` | `near_miss` | https://www.youtube.com/watch?v=H5k5mwo8uf8 | Looped; 480p → 576p Lanczos (`0:04–0:07`) |
| 14 | `test_14_near_miss.mp4` | `near_miss` | https://www.youtube.com/watch?v=gSMKleL-2KQ | Olay: `0:13–0:14` |
| 15 | `test_15_collision.mp4` | `collision` | https://www.youtube.com/watch?v=y7BAle_aSdY | MOBESE (`14.4 sn`; `0:04–0:07`) |
| 16 | `test_16_sudden_decel_collision.mp4` | `sudden_decel+collision` | https://www.youtube.com/watch?v=GWJQwP95CcA | KGYS MOBESE (`0:03–0:08` / `0:12–0:14`) |
| 17 | `test_17_sudden_decel_collision.mp4` | `sudden_decel+collision` | https://www.youtube.com/watch?v=ZDmUXC3S880 | KGYS MOBESE (`0:03–0:05` / `0:05–0:09`) |
| 18 | `test_18_sudden_decel_collision.mp4` | `sudden_decel+collision` | https://www.youtube.com/watch?v=_ys2bis_FBo | KGYS MOBESE (`0:02–0:05` / `0:05–0:09`) |
| 19 | `test_19_normal.mp4` | `normal` | https://www.youtube.com/watch?v=z8EwY3Slsws | Hard-negative normal (yakın geçişler) |
| 20 | `test_20_normal.mp4` | `normal` | https://www.youtube.com/watch?v=Gr0HpDM8Ki8 | — |
| 21 | `test_21_normal.mp4` | `normal` | https://www.youtube.com/watch?v=KBsqQez-O4w | Otomatik kırpma (`*0:00-0:17`); yavaş hareketli kamera |
| 22 | `test_22_normal.mp4` | `normal` | https://www.youtube.com/watch?v=QuUxHIVUoaY | Otomatik kırpma (`*0:00-0:17`) |
| 23 | `test_23_wrong_way.mp4` | `wrong_way` | https://www.youtube.com/watch?v=Hl348UJhMxc | Otomatik kırpma (`*0:00-0:20`); `0:00–0:04` |
| 24 | `test_24_wrong_way.mp4` | `wrong_way` | https://www.youtube.com/watch?v=YEeze1m4yts | Otomatik kırpma (`*0:00-0:17`); 480p → 576p Lanczos; gece |
| 25 | `test_25_wrong_way.mp4` | `wrong_way` | https://www.youtube.com/watch?v=_TGqBc-HCp0 | Otomatik kırpma (`*0:00-0:18`); `0:03–0:18` |

### Erken Etiketleme Şablonu (`data/test_25/ground_truth.csv`)
Faz 7'de baştan etiketleme yapmamak için [dataset/test_25_ground_truth.md](dataset/test_25_ground_truth.md) içindeki kesinleşmiş 32 olay satırı şu 6 sütunlu şablona kaydedilmiştir (`video_labels` videodaki tüm sınıfları, `event_type` ise ilgili zaman aralığındaki tekil olayı belirtir):

```csv
video_name,video_labels,event_type,start_sec,end_sec,notes
test_01_collision.mp4,collision,collision,7.0,7.0,collision
test_07_sudden_decel_collision.mp4,sudden_decel+collision,sudden_decel,6.0,7.0,sudden_decel
test_07_sudden_decel_collision.mp4,sudden_decel+collision,collision,7.0,12.0,multiple_collision
test_11_near_miss.mp4,near_miss,near_miss,11.0,13.0,near_miss
test_19_normal.mp4,normal,normal,,,normal
```

### Bitti Kriteri
✅ `data/dev/` (6/6) `src/preprocess.py` ile doğrulandı ve `duplicate_diff_thresh: 0.02` kalibrasyonuyla donmuş/tekrarlı kare filtresi + gerçek `(frame_idx, timestamp_sec, dt, frame)` akışı test edildi ([phases/phase1-preprocess/report.md](phases/phase1-preprocess/report.md)); `data/test_25/` (25 video) + `data/test_25/ground_truth.csv` (32 olay satırı) hazırlandı ve Faz 7'ye kadar mühürlendi.

---

## Faz 2 — Dedektör (`YOLO26`) & Tracker Kıyaslamalı Seçimi (Katman 1 & Katman 2)

> **Tasarım & Deney Protokolü:** [phases/phase2-detect-track/design.md](phases/phase2-detect-track/design.md) *(Sınıf kapsamı: yalnızca motorlu araçlar `[2, 3, 5, 7]`; kıyaslama ortamı: lokal `data/dev/`)*

### Neden Bu Fazı Yapıyoruz?
Sonraki tüm anomali kuralları iki temel soruya dayanır: *"Araç bu karede nerede?"* (**Detection**) ve *"Bu karedeki araç, bir önceki karedeki hangi araç?"* (**Tracking / ID koruma**). İki araç kavşakta üst üste bindiğinde veya çarpıştığında takipçi ID'leri karıştırır ya da koparırsa, sonraki fazlarda hesaplayacağımız hız, ivme ve çarpışma analizi baştan çöker. Bu yüzden sistemin geri kalanını yazmadan önce en sağlam dedektör + takipçi temelini gerçek kliplerde ölçüp kilitleriz.

### Yapılacaklar
- [x] **Aşama 2A — Dedektör (`YOLO26s` vs `YOLO26m`, `640` vs `960`) & NMS/End-to-End Kıyaslaması (`experiments/phase2a_detector_benchmark.py`):** Yalnızca `data/dev/` üzerinde tamamlandı; kazanan **`yolo26m.pt @ imgsz=960, iou=0.70, nms=None`** (`34.3 FPS`, `166 MB` VRAM, gece `+%43.2`, motosiklet `2.77×`) belirlendi ([phases/phase2-detect-track/benchmark-report.md](phases/phase2-detect-track/benchmark-report.md)) ve `colab-notebooks/01_preprocess_demo.ipynb` + `02_phase2_detector_demo.ipynb` ile görsel olarak doğrulandı.
- [ ] **Aşama 2B — Tracker Kıyaslaması (`experiments/`):** Kazanan `yolo26m @ 960` ile 3 takipçi adayının (+ `agnostic_nms=True` kontrolü) aynı `data/dev/` kliplerinde yan yana çalıştırılması:
  1. **`ByteTrack`** (`bytetrack.yaml`)
  2. **`TrackTrack`** (`tracktrack.yaml`)
  3. **`BoT-SORT`** (`botsort.yaml` — yedek aday)
- [ ] **Aşama 2C — Final Modül (`src/detect_track.py`):** Kazanan `YOLO26 + Tracker` ikilisi netleştikten sonra `configs/default.yaml` kilidi ve **İki Katmanlı Sınıf Tasarımı**:
  - Üst-sınıf (`entity_group`): `vehicle` (`car, motorcycle, bus, truck` — yalnızca motorlu araç kapsamı) — sınıf titremesinde ID/kural kopmasını önler.
  - Sabitlenmiş alt-sınıf (`dominant_class`): Her Track ID boyunca çoğunluk oylamasıyla (*majority voting*) belirlenen gerçek araç sınıfı.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- 3 objektif kritere göre (**ID switch sayısı**, **çarpışma/örtüşmede her iki ID'nin korunması**, **iz parçalanma oranı**) kazanan tracker'ın seçilmesi.
- Local için `yolo26s` vs `yolo26m` seçimi ve `YOLO26` standart vs `nms=False` örtüşme davranışı.
- Yaya ve bisikletlilerin (`person, bicycle` — V2P/V2B) kapsama alınıp alınmayacağı.

### Bitti Kriteri
Kazanan `YOLO26 + Tracker` ikilisi kilitlendi; her video için temiz `(frame_idx, t, track_id, bbox, conf, entity_group, dominant_class)` zaman-serisi tablosu/akışı üretiliyor.

---

## Faz 3 — Yörünge Temizleme & Ölçek-Normalize Kinematik (Katman 3)

### Neden Bu Fazı Yapıyoruz?
Dedektörün ürettiği kutular her karede doğal olarak 2–4 piksel titrer. Ham kutu merkezlerinden doğrudan hız (1. türev) ve ivme (2. türev) alırsak, bu ufak titreme matematiksel olarak büyüyüp sürekli sahte ani fren alarmları üretir. Ayrıca kamera perspektifi nedeniyle kameraya yakın bir araç saniyede 200 piksel ilerlerken, uzaktaki aynı hızdaki araç 20 piksel ilerler. Bu fazda üç temel sorunu çözüyoruz:
- Kutu merkezi yerine **zemin temas noktası (`x_c, y_bottom - 0.1*h`)** kullanarak konumu yol düzlemine oturtmak (`Landmark-Based` makalesi),
- **Kısa boşluk enterpolasyonu + medyan & Savitzky-Golay filtresi** ile titremeyi temizleyip düzgün 1. ve 2. türev elde etmek,
- **Kutu boyutuna bölerek (ölçek normalizasyonu)** yakın ve uzak araçları aynı birimle (`body-lengths/s`, `body-lengths/s²`) adil kıyaslamak.

### Yapılacaklar
- [ ] Her araç ID'si için zemin temas noktası yörüngesinin çıkarılması.
- [ ] Kısa örtüşme kopmalarının (`≤ 5–8 kare`) enterpolasyonla yamalanması.
- [ ] 5-kare medyan filtre + `scipy.signal.savgol_filter` ile yumuşatılmış konum, hız vektörü $\mathbf{v}(t)$, yön açısı $\psi(t)$ ve boylamasına ivme $a_{\parallel}(t)$ hesabı.
- [ ] Kutu ölçeğine ($s = \sqrt{w \cdot h}$) göre hız/ivme normalizasyonu.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- `savgol_filter` pencere uzunluğu ve enterpolasyon üst sınırı.
- `dominant_class` bilgisini kullanarak `motorcycle` ile `bus/truck` arasındaki ölçek farkı için düzeltme katsayısı gerekip gerekmediği.

### Bitti Kriteri
Dev kliplerdeki araçların yörünge çizimleri ile hız/ivme zaman serisi grafikleri gürültüsüz ve fiziksel olarak tutarlı biçimde üretiliyor.

---

## Faz 4 — Hibrit ROI & Akış Yönü Haritası (Katman 4)

### Neden Bu Fazı Yapıyoruz?
Sistemin bir aracın *"ters yöne girdiğini"* anlayabilmesi için önce *"o şeritte normal akış yönü hangi taraf?"* sorusunun cevabını bilmesi gerekir. Ayrıca yol kenarındaki park halindeki araçlar veya yol dışındaki alakasız hareketler filtrelenmezse gereksiz yanlış alarmlar doğar. ROI (ilgi bölgesi) ve baskın akış haritası, sisteme kavşağın fiziksel sınırlarını ve normal trafik akışını öğretir.

### Yapılacaklar
- [ ] Hafif **JSON çokgen ROI** mekanizması (`OpenCV`: kavşak çakışma bölgesi + isteğe bağlı şerit yön vektörleri) ve aktif-yol/park filtresi.
- [ ] Manuel şerit çizimi olmayan videolar için **otomatik uzamsal ızgara ($G \times G$) baskın akış yönü haritası** (düz otoyoldaki 2 yönlü Otsu fikrinin çok kollu kavşaklara genellenmiş hali).

### Bu Aşamada Birlikte Tartışılacak Kararlar
- 25 test videosunun kaç farklı kameradan geldiğine göre: manuel JSON ROI mi, otomatik akış haritası mı, yoksa hibrit yaklaşım mı ağırlıklı kullanılacak?

### Bitti Kriteri
Her aracın kavşak/şerit ROI içinde olup olmadığı ve bulunduğu bölgenin beklenen normal trafik yönüyle yaptığı açı farkı hesaplanabiliyor.

---

## Faz 5 — Tekil Araç Anomalileri: Ters Yön & Ani Yavaşlama (Katman 5A)

### Neden Bu Fazı Yapıyoruz?
Hedeflenen 4 anomaliden ikisi (**ters yön** ve **ani yavaşlama**) başka bir araçla etkileşim gerektirmeden, **tek bir aracın kendi hareket geçmişinden** yakalanabilir. Daha karmaşık iki-araçlı etkileşim kurallarına geçmeden önce bu iki tekil kuralı kurup doğrulamak, Faz 3–4'teki kinematik ve yön hesabının sahada gerçekten güvenilir çalıştığını kanıtlar ve hata ayıklamayı kolaylaştırır.

### Yapılacaklar
- [ ] **Ters Yön (Wrong-Way Driving):** Araç yön vektörü ile şerit/ızgara baskın yönü arasında kosinüs benzerliği ($\cos\phi < -0.5$) + ardışık $K$ kare süreklilik + çoğunluk oylaması + minimum yer değiştirme filtresi (duran/park eden araç jitter'ını eler).
- [ ] **Ani Yavaşlama (Sudden Deceleration):** Başlangıçta hareketli olma şartı ($v_{\text{prev}} > v_{\min}$) + ölçek-normalize negatif boylamasına ivme ($a_{\parallel} < -\tau_a$) + kısa pencere bağıl hız düşüş oranı ($\Delta v / v_{\text{prev}} > \tau_{\text{drop}}$).

### Bu Aşamada Birlikte Tartışılacak Kararlar
- Kırmızı ışıkta normal yavaşlayıp duran kuyruk ile ani sert freni en temiz ayıran eşik değerleri.
- Ters yön için minimum süreklilik süresi ($K$ kare / saniye).

### Bitti Kriteri
Dev kliplerdeki normal trafikte yanlış alarm minimumda; ters yön ve ani fren örneklerinde doğru zaman damgalı olay kaydı üretiliyor.

---

## Faz 6 — Etkileşimli Anomaliler + Lokal Optical Flow & OSD: Near-Miss & Çarpışma (Katman 5B)

### Neden Bu Fazı Yapıyoruz?
**Near-miss** ve **çarpışma**, en az iki aracın birbirine göre hareketini anlamayı gerektirir. Sadece *"iki araç kutusu birbirine yakın"* kuralı perspektif bozulması yüzünden sıkça yanılır (`ACCIDENT` makalesi). Bu yüzden çift bazlı kinematiğe (**yakınsama + TTC / CPA + olay sonrası takip**) klasik dijital görüntü işleme katmanını (**yalnızca aday etkileşim bölgesinde lokal Farnebäck Optical Flow + kutu şekil bozulması/OSD**) ekliyoruz. Böylece:
- İki araç tehlikeli biçimde yaklaşıp fren/manevra yapıp yoluna devam ettiyse → **Near-Miss**,
- Fiziksel örtüşme + ani ivme/yön şoku + lokal piksel akışı/şekil bozulması + savrulma/duruş varsa → **Collision** ayrımı (yan, arka, kafa kafaya tüm açılarda) güvenilir biçimde yapılır; ayrıca tüm kare yerine sadece aday bölgede Optical Flow çalıştığı için hem hızlı hem gürültüsüzdür.

### Yapılacaklar
- [ ] **Çift Bazlı Kinematik:** Yakınsayan bağıl hız, **TTC (Time-to-Collision)**, ölçek-normalize en yakın yaklaşma mesafesi (**CPA**) ve **olay sonrası takip** (*post-conflict tracking*).
- [ ] **Lokal DIP Doğrulama Katmanı:** Yalnızca aday etkileşim bölgesinde (*union bbox + %20 marj*) `cv2.calcOpticalFlowFarneback` (akış şiddeti + yön entropisi) + **Lokal OSD** (kutu alan/en-boy ani sapması) + lokal gradyan/kenar enerjisi değişimi.
- [ ] **Birleşik Olay Motoru:** 4 anomali türünün tamamını ortak şemada (`video_id, event_type, start_sec, peak_sec, end_sec, track_ids, dominant_classes, bbox, score`) ve zaman birleştirmeli (*temporal cooldown / NMS*) biçimde üretme.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- Çoklu ipucu füzyon ağırlıkları ve `Near-Miss` ↔ `Collision` karar sınırı.
- `bus/truck` alt-sınıfı için yan şerit perspektif IoU toleransı.
- Tek araçlık kazaların (bariyere/direğe çarpma) kural kapsamı.

### Bitti Kriteri
4 hedef anomalinin tamamı (ters yön, ani yavaşlama, near-miss, çarpışma) tek bir birleşik olay motorundan zaman damgalı JSON/CSV çıktısı olarak üretiliyor.

---

## Faz 7 — 25 Test Videosu Değerlendirme, Görselleştirme & Raporlama (Katman 6)

### Neden Bu Fazı Yapıyoruz?
Bir sistemin gerçekten işe yaradığını geliştirme sırasında gördüğü 6 videoyla değil, **hiç görmediği 25 orijinal test videosu** üzerinde ölçerek kanıtlayabiliriz. Test seti (`data/test_25/`) ve `ground_truth.csv` Faz 1'de toplanıp doğrulandığı ve mühürlendiği için bu fazda sıfırdan video toplama veya baştan etiketleme yapılmaz; doğrudan mühürlü set üzerinde tek seferlik değerlendirme yapılır. Böylece hem ders şartı (≥ 25 test-only video, ≥ 512×512, ≥ 15 sn) eksiksiz yerine getirilir, hem de trafik anomalisi gibi dengesiz verilerde yanıltıcı olmayan metriklerle (**Precision, Recall, F1, PR-AUC, FAR, Gaussian $\mathcal{T}/\mathcal{S}$, FPS**) performansı dürüstçe raporlayıp sunum için görsel demo videoları ve hata analizi çıkarırız.

### Yapılacaklar
- [ ] Mühürlü `Proje/Codes/data/test_25/` (25 video) ve hazır `ground_truth.csv` üzerinde **tek seferlik** toplu çalıştırma (`device: "auto"` — local GPU/CPU veya toplu hız için Google Colab T4/A100).
- [ ] Metrik ve grafik üretimi (`scikit-learn`, `Matplotlib`, `Pandas`): sınıf bazlı & genel Precision, Recall, F1, PR-AUC, FAR, FPS, Gaussian $\mathcal{T}$ / $\mathcal{S}$.
- [ ] Demo çıktı videoları (`supervision` + OpenCV uyarı bandı + olay anı lokal flow görselleştirmesi) ve False Positive / False Negative hata analizi.

### Bitti Kriteri
25 test videosu için eksiksiz metrik tablosu, grafikler, hata analizi ve sunuma hazır işaretlenmiş demo videoları tamamlandı.
