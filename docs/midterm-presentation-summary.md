# SWE 417 — Project-9: Ara Sunum Özet ve Hazırlık Dokümanı

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Kapsam (Ara Sunum Noktası):** Faz 0 (Altyapı) + Faz 1 (Veri Seti & Katman 0 Ön İşleme) + Faz 2A (Dedektör & NMS Kıyaslaması)  
> **Çalışma Prensibimiz:** Varsayımlara göre değil, **deneysel doğrulama döngüsüyle** (*hipotez → `data/dev/` ölçümü → bulguya göre revizyon*) ilerliyoruz.  
> **Data Leakage Güvencesi:** Tüm kalibrasyon ve kıyaslamalar **yalnızca 6 `dev` videosu** üzerinde yapılmıştır; 25 orijinal test videosu (`data/test_25/`) Faz 7 final değerlendirmesine kadar mühürlüdür.

---

## 1. Proje Amacı ve Problem Tanımı

Sabit **CCTV / MOBESE** kavşak kamerası görüntülerinden, herhangi bir kamera GPS kalibrasyonu veya araç içi sensör (*dashcam*) gerektirmeden, **4 trafik anomalisini** otomatik tespit etmek:

1. **Çarpışma (`collision`):** Yan, arka, kafa kafaya ve çoklu araç çarpışmaları.
2. **Kıl Payı Atlatma (`near_miss`):** Fiziksel temas olmadan tehlikeli yaklaşma ve son anda fren/manevra.
3. **Ters Yön (`wrong_way`):** Şerit/kavşak baskın akış yönüne aykırı sürüş.
4. **Ani Yavaşlama (`sudden_decel`):** Normal seyir halindeyken beklenmedik sert fren.

### Neden Zor Bir Problem? (Sabit CCTV Kısıtları)
- **Kalibrasyonsuz farklı kameralar:** 25 test videosu farklı açı, yükseklik, çözünürlük ve **6 farklı FPS (`10–30 fps`)** içerir; mutlak piksel eşikleri (`px/kare`) çalışmaz.
- **Zorlu görüntü koşulları:** Gece/far parlaması, sıkıştırma artıkları, küçük/uzak araçlar, yoğun örtüşmeler ve kodlama kaynaklı donmuş kareler.
- **Ders & sınıf kapsamı:** Klasik Dijital Görüntü İşleme (DIP) yöntemleri ile modern derin öğrenmeyi hibrit birleştirmek; sınıf kapsamımız yalnızca motorlu araçlardır (**`car`, `motorcycle`, `bus`, `truck`**).
- **Donanım uyumluluğu:** Tüm kodlar `device: "auto"` (`cuda → mps → cpu`) ile hem lokal **RTX 3050 Ti (4 GB VRAM, FP16)** hem de GPU'suz CPU ekip bilgisayarlarında çalışacak şekilde tasarlanmıştır.

---

## 2. İncelenen 4 Akademik Makale (Ne Aldık, Neyi Neden Eledik?)

Proje kararlarımızı rastgele değil, `Proje/Project-related-docs/` altındaki 4 güncel akademik çalışmanın karşılaştırmalı analizine ([tools-and-reasons.md](tools-and-reasons.md)) dayandırdık:

| # | Makale | Projemize Aldıklarımız | Neden Elediklerimiz |
|---|---|---|---|
| **1** | **Ghahremannezhad et al. (2022)** *Real-Time Accident Detection in Traffic* | 3 aşamalı modüler akış (`Detect → Track → Kinematics`), hız yumuşatma, **olay sonrası takip** (*post-conflict tracking*: `near_miss` vs `collision` ayrımı için kritik). | `YOLOv4` (eski), Google Maps GPS homografi (25 farklı kamerada GPS yok), sadece yan darbe kuralı (arka/kafa kafaya çarpma ve ters yönü kaçırır). |
| **2** | **Picek et al. (CVPRW 2025)** *ACCIDENT Benchmark Dataset* | Sabit CCTV'de **YOLO + ByteTrack (`NMS IoU=0.7`)**, kodlama hatası kaynaklı **donmuş kare temizliği (`Frame deduplication`)**, **Farnebäck Optical Flow + OSD** çoklu ipucu füzyonu ve Gaussian $\mathcal{T}/\mathcal{S}$ metrikleri. | `YOLO11x` & `7B VLM`'ler (4 GB VRAM'e sığmaz, VLM'ler çarpışma sınıflandırmasında zayıf), tüm kare global Optical Flow (kalabalık kavşakta yanlış alarm üretir). |
| **3** | **Tan et al. (ICTTE 2025)** *ITS-TrafAno* | Minimum iz uzunluğu ve ortalama güven filtresi, yön kararında **çoğunluk oylaması** (*majority voting*), gözetimsiz yön kümeleme fikrinin kavşak ızgarasına genellenmesi. | Sadece gündüz eğitilmiş `YOLOX`, ham piksel eşikleri (`<10 px/frame` kamera açısına bağımlı), sade `SORT` (örtüşmede ID koparır). |
| **4** | **Cleju & Catargiu (Sensors 2026)** *TrafAlert* | **Zemin temas noktası** (`x_c, y_bottom - 0.1*h`), kısa örtüşme boşluğu enterpolasyonu, dengesiz veride ROC-AUC yerine **PR-AUC / Precision / Recall / F1** disiplini. | Linux/DeepStream altyapısı, zaman damgasız uzamsal öznitelikler (çarpışma/ani fren/ters yönü göremez), tam giriş-çıkış ROI kırpması (kavşak ortasında kaza yapıp duran aracı siler!). |

---

## 3. Veri Seti Stratejisi (`dev` vs. Mühürlü `test_25`)

Veri sızıntısını (*Data Leakage*) kesin olarak engellemek için veri setimizi en baştan **iki ayrı ve sıfır örtüşmeli (`0 ortak video ID`)** havuza ayırdık:

| Özellik | Geliştirme Seti (`data/dev/`) | Mühürlü Test Seti (`data/test_25/`) |
|---|---|---|
| **Video Sayısı** | **6** benzersiz sabit CCTV klibi | **25** benzersiz orijinal sabit CCTV klibi |
| **Kullanım Amacı** | Eşik kalibrasyonu, dedektör/tracker kıyaslaması, kural ayarı ve görsel demolar | **Yalnızca Faz 7 final değerlendirmesi** (ve 26 Kasım dataset teslimi) |
| **Teknik Standartlar** | 6/6 video `≥ 512×512`, `≥ 15 sn` | `≥ 512×512` (`<512p` 3 video Lanczos `576p`), 6 videoda otomatik temiz kesit (`test_05`, `21–25`), `10–30 fps` çeşitliliği |
| **Kategori / Olay Kapsamı** | `normal`, `collision`, `near_miss`, `wrong_way`, `sudden_decel`, `dark_stress` (gece) | 25 video / **32 olay satırı**: `14` collision, `5` sudden_decel, `4` near_miss, `4` wrong_way, `4` normal *(6 video çoklu olay içerir)* |
| **Ground Truth** | Geliştirme ve görsel doğrulama odaklı | Manuel izlenip etiketlenmiş 6 sütunlu standart [ground_truth.csv](../data/test_25/ground_truth.csv) ve [test_25_ground_truth.md](dataset/test_25_ground_truth.md) |

---

## 4. Alınan Temel Tasarım Kararları ve Deneysel Gerekçeleri

Ara sunuma kadar aldığımız her kritik karar, **önce hipotez kurulup ardından `data/dev/` üzerinde ölçülerek** doğrulanmış veya revize edilmiştir:

### Karar 1 — Klasik `MOG2 + Saf IoU` Yerine Hibrit Mimari (`YOLO26 + Modern Tracker` + Klasik DIP)
- **Neden?** Kavşaklarda gölgeler, gece farları ve özellikle çarpışma anında temas eden iki araç `MOG2`'de **tek bir lekeye (blob)** birleşir; kimlikler kaybolur.
- **Çözüm:** Tespit ve kimlik korumasını `YOLO26 + Modern Tracker` üstlenir; klasik DIP gücü en yüksek etkiyi verdiği yerlerde (**Katman 0 `cv2.absdiff`**, **Savitzky-Golay sinyal işleme**, **ROI maskeleme**, **aday bölgede lokal Farnebäck Optical Flow & OSD**) kullanılır.

### Karar 2 — Katman 0: Çalışma Zamanı Donmuş Kare Filtresi (`cv2.absdiff` + Gerçek `dt`)
- **Literatür Dayanağı:** `ACCIDENT-DATASEt.pdf` (PDF s. 3, `Frame deduplication`), CCTV'lerde kodlama hatalarından kaynaklı tekrarlı/donmuş kareler oluştuğunu belirtir. Makale bunu çevrimdışı `ffmpeg` ile silip klipleri kısaltırken, biz **orijinal `.mp4` dosyalarını bozmadan/kısaltmadan** ve **canlı CCTV akışına uyumlu** olacak şekilde çalışma zamanında `cv2.absdiff` + gerçek zaman adımı **`dt = t_k - t_{k-1}`** tasarladık ([phase1-preprocess/design.md](phases/phase1-preprocess/design.md)).
- **Deneysel Revizyon (`0.50 → 0.02`):** Başlangıçta tahmin edilen `0.50` eşiği `data/dev/` üzerinde test edildiğinde, sabit CCTV arka planı (%90–98 hareketsiz) yüzünden gece videosu `dev_06_dark.mp4`'te karelerin **`%85.6`'sını yanlışlıkla sildiği** tespit edildi. Ham fark dağılımıyla eşik **`0.02`** olarak kalibre edildi ([phase1-preprocess/report.md](phases/phase1-preprocess/report.md)):
  - `dev_05_decel.mp4` içindeki **58 gerçek donmuş karenin tamamı (`%12.06`)** ayıklandı (her 3 karede 1 tekrarlı kare).
  - Gece (`dev_06_dark`) ve normal videolarda geçerli karelerin **`%98.54+`** kısmı korundu; tüm videolarda `max_dt <= 2 / FPS` sağlandı.
- **Gerçek `YOLO26s + ByteTrack` Üzerindeki Etki Kanıtı (`02_phase2_detector_demo.ipynb`):**
  - `dev_05_decel.mp4` ham vs. Katman 0 karşılaştırmasında, 1 karelik donmalarda tracker ID'yi korusa da ham hız eğrisinde sert testere dişi zikzakları oluştuğu görüldü.
  - Katman 0 + gerçek `dt` ile ortalama ani hız zikzağı (`|Δv|`) **`86.5 → 55.8 px/s` (`-%35.5` azalma)** düştü ve `%12` daha az kare işlendi!

### Karar 3 — Dedektör Seçimi: `yolo26m.pt @ imgsz=960` (`nms=None, iou=0.70`)
`data/dev/` (4.271 temiz kare) üzerinde `RTX 3050 Ti (4 GB VRAM, FP16)` donanımında **4 model/çözünürlük** (`yolo26s`/`m` × `640`/`960`) ve **7 NMS/End-to-End** modu kıyaslandı ([phase2-detect-track/benchmark-report.md](phases/phase2-detect-track/benchmark-report.md)):

| Konfigürasyon | Hız (`e2e FPS`) | Peak VRAM | Gece (`dev_06_dark`) | Motosiklet | Ort. Güven | Sınıf Titreyen İz |
|---|---:|---:|---:|---:|---:|---:|
| `yolo26s @ 640` *(Default)* | 48.0 FPS | 74 MB | 3.00 araç/kare | 174 | 0.607 | %37.0 |
| `yolo26s @ 960` | 42.3 FPS | 94 MB | 3.61 araç/kare | 295 | 0.636 | %35.1 |
| `yolo26m @ 640` | 45.0 FPS | 124 MB | 3.65 araç/kare | 201 | 0.643 | %35.8 |
| **`yolo26m @ 960` *(🏆 Kazanan)*** | **34.3 FPS** | **166 MB** | **4.29 araç/kare** | **482** | **0.669** | **%28.9** |

- **Neden `yolo26m @ 960`?** 4 GB VRAM'in yalnızca **`%4`'ünü (`166 MB`)** harcar, gerçek zamanlı CCTV'den hızlıdır (`34.3 FPS`), gece tespitini **`+%43.2`** artırır (üstelik `yolo26s@640`'ın benzin istasyonunu `truck` sanması gibi yanlış alarmları giderir!), küçük motosiklet tespitini **`2.77×`** yükseltir ve en kararlı güven/sınıf skorlarını verir.
- **`nms=False` (`end2end=True`) Tuzağının Yakalanması:** Deneyde `nms=False` açıldığında IoU bastırması kalktığı için aynı araç üzerinde komşu anchor kutularının patladığı (`dev_03_nearmiss`'te aynı-sınıf örtüşme `14 → 912`, `Kare #825`'te 6 sahte çift kutu) kanıtlandı. Bu yüzden varsayılan **`nms=None, iou=0.70`** (ve Aşama 2B'de tracker ile doğrulanmak üzere sahte `car+truck` ikiz kutularını `202 → 0` sıfırlayan **`agnostic_nms=True`**) benimsendi.

### Karar 4 — İki Katmanlı Sınıf Tasarımı (`entity_group` + `dominant_class`)
- En iyi dedektör olan `yolo26m @ 960` bile yoğun/uzak trafikte (`dev_04_wrongway`) izlerin **`%43.8`'inde** yaşam boyunca en az 1 kez `car ↔ truck` titremesi yaşamaktadır.
- **Çözüm:** Takip ve genel akışta tüm motorlu araçlar tek ortak **`entity_group = "vehicle"`** çatısında toplanır (ID/kural kopmaz); her `track_id` için yaşam süresi boyunca çoğunluk oylamasıyla sabit bir **`dominant_class`** atanır (Faz 3 ölçek normalizasyonu ve Faz 6 büyük araç IoU toleransı için).

---

## 5. Esnek ve Deneysel Yol Haritası (`Faz 0 – Faz 7`)

> **Önemli İlke:** Yol haritamız ([04_TASK_BOARD.md](agent/04_TASK_BOARD.md) | eski arşiv: [legacy/roadmap.md](agent/archive/legacy/roadmap.md)) katı bir şablon değil, **deneysel ve iteratif** bir mühendislik planıdır. Nasıl ki Faz 1'de `duplicate_diff_thresh` değerini `0.50 → 0.02`, Faz 2A'da ise dedektörü `yolo26s@640 → yolo26m@960` olarak veriye dayanarak güncellediysek, sonraki fazlardaki eşik ve yöntem seçimleri de `data/dev/` deneylerine göre esnek biçimde revize edilecektir.

| Faz | Kapsam | Durum | Ara Sunum / Sonraki Adım Özeti |
|---|---|---|---|
| **Faz 0** | `dip-project` Conda Ortamı, `device: "auto"` & Proje İskeleti | ✅ Tamamlandı | GPU (CUDA FP16) + CPU uyumlu altyapı ve `smoke_test.py` doğrulandı. |
| **Faz 1** | Veri Toplama (`6 dev` + `25 test_25`), `ground_truth.csv` & Katman 0 (`src/preprocess.py`) | ✅ Tamamlandı | 25 test videosu + 32 olaylık GT mühürlendi; `0.02` kalibrasyonu tamamlandı. |
| **Faz 2A** | Dedektör (`YOLO26s` vs `m`, `640` vs `960`) & NMS/End-to-End Kıyaslaması | ✅ Tamamlandı | Kazanan **`yolo26m @ 960 (iou=0.70)`** belirlendi ve görsel olarak doğrulandı. |
| **Faz 2B–2C** | Tracker Kıyaslaması (`ByteTrack` / `TrackTrack` / `BoT-SORT` + `agnostic_nms`) & Final `src/detect_track.py` | 🔜 Sırada | Ara sunum sonrası hemen başlayacak; kazanan ikili `configs/default.yaml`'a kilitlenecek. |
| **Faz 3** | Yörünge Temizleme (Zemin Noktası + Savitzky-Golay) & Ölçek-Normalize Kinematik | ⏳ Planlandı | `body-lengths/s` hız ve boylamasına ivme ($a_{\parallel}$) zaman serisi. |
| **Faz 4** | Hibrit ROI (JSON Çokgen) & Otomatik Uzamsal Izgara Akış Yönü Haritası | ⏳ Planlandı | Kavşak şerit yönleri ve park halindeki araçların filtrelenmesi. |
| **Faz 5** | Tekil Araç Anomalileri: `wrong_way` & `sudden_decel` | ⏳ Planlandı | Kosinüs açı farkı + çoğunluk oylaması; ivme şoku + bağıl hız düşüşü. |
| **Faz 6** | Etkileşimli Anomaliler (`near_miss` & `collision`) + Lokal Farnebäck Optical Flow & OSD | ⏳ Planlandı | TTC/CPA + olay sonrası takip + aday bölgede klasik DIP doğrulaması. |
| **Faz 7** | Mühürlü `data/test_25/` Tek Seferlik Değerlendirme & Final Rapor | ⏳ Planlandı | Precision, Recall, F1, PR-AUC, FAR, Gaussian $\mathcal{T}/\mathcal{S}$, FPS ve demo videoları. |

---

## 6. Proje Envanteri: Scriptler, `docs/` Yapısı ve Demo Notebook'lar

### 6.1. Kod ve Yardımcı Scriptler (`Proje/Codes/`)
| Dosya | Rolü (Kısa Özet) |
|---|---|
| `configs/default.yaml` | Tüm dedektör, sınıf, tracker ve Katman 0 (`preprocess`) parametrelerinin tek merkezi ayar dosyası. |
| `smoke_test.py` | Yeni bilgisayarda GPU/CPU (`device: "auto"`), PyTorch, `YOLO26` ve 3 tracker YAML'ının tek komutla kurulum doğrulaması. |
| `download_dev_videos.py` | 6 geliştirme videosunu (`data/dev/`) otomatik indirip OpenCV ile teknik şartlara göre doğrular. |
| `download_test25_videos.py` | 25 orijinal test videosunu (`data/test_25/`) `0` dev örtüşmesi kontrolü, 6 otomatik başlangıç kesiti kırpması ve `<512p` Lanczos `576p` normalizasyonuyla indirir. |
| `src/preprocess.py` | **Kalıcı Katman 0 modülü:** Video teknik hijyen denetçisi (`inspect_video`), çalışma zamanı donmuş kare filtresi (`iter_clean_frames` generator + gerçek `dt`) ve toplu CLI denetim aracı. |
| `experiments/phase2a_detector_benchmark.py` | **Deneysel benchmark scripti:** `src/` dışında tutulur; 4 dedektör konfigürasyonunu + 7 NMS/end2end modunu `data/dev/` üzerinde ölçüp FPS, VRAM, flicker ve örtüşme metriklerini üretir. |

> **Klasör Hijyeni Kuralı:** Final sistem kodları yalnızca `src/` içindedir; lokal `.py` deneyleri `experiments/`, görsel/interaktif `.ipynb` demoları `colab-notebooks/` altında tutulur.

### 6.2. Dokümantasyon Hiyerarşisi (`Proje/Codes/docs/`)
Her fazın **"neden ve nasıl tasarladık (`design.md`)"** belgesi ile **"deneyde gerçekte ne çıktı (`report.md` / `benchmark-report.md`)"** belgesini yan yana tutarak şeffaf ve deneysel bir mühendislik geçmişi oluşturduk:

```text
docs/
├── midterm-presentation-summary.md    # Bu dosya (Ara sunum ana özeti)
├── roadmap.md                         # Faz 0–7 esnek/deneysel yol haritası
├── tools-and-reasons.md               # 4 akademik makale analizi ve mimari kararlar
├── dataset/
│   └── test_25_ground_truth.md        # 25 test videosu etiket, zaman aralığı ve dağılım tablosu
└── phases/
    ├── phase1-preprocess/
    │   ├── design.md                  # Katman 0 tasarım & birebir ACCIDENT makale atıfları
    │   └── report.md                  # data/dev/ 0.50 -> 0.02 kalibrasyon & generator raporu
    └── phase2-detect-track/
        ├── design.md                  # Faz 2 kıyaslama protokolü & iki katmanlı sınıf sözleşmesi
        └── benchmark-report.md        # Aşama 2A dedektör & NMS deney raporu (RTX 3050 Ti)
```

### 6.3. Demo Notebook'lar (`colab-notebooks/`) ve Hazır Ara Sunum Görselleri (`outputs/figures/`)
Karmaşık benchmark kodları yerine sunumda kolayca anlatılabilen, giriş seviyesi Türkçe açıklamalı iki görsel demo defteri oluşturduk:

| Notebook | Ne Test Eder ve Neyi Kanıtlar? | Hazır Sunum Görselleri (`outputs/figures/`) |
|---|---|---|
| **[01_preprocess_demo.ipynb](../colab-notebooks/01_preprocess_demo.ipynb)** | `src/preprocess.py`'yi 6 `dev` videosunda test eder; `0.50` vs `0.02` eşik farkını, donmuş vs. hareketli kare `cv2.absdiff` haritasını ve gerçek `dt` telafisini gösterir. | 1. `phase1_threshold_calibration.png` *(Eski `0.50` vs yeni `0.02` eşik grafiği)*<br>2. `phase1_absdiff_frozen_vs_motion.png` *(Donmuş simsiyah kare vs. parlak hareketli SUV)*<br>3. `phase1_clean_frames_dt.png` *(`0.0333s → 0.0667s` gerçek `dt` basamak grafiği)* |
| **[02_phase2_detector_demo.ipynb](../colab-notebooks/02_phase2_detector_demo.ipynb)** | `dev_05_decel` üzerinde Katman 0'ın gerçek `YOLO26s + ByteTrack` hız eğrisine etkisini (`-%35.5` zikzak azalması) ve `Default` / `Worst` / `Best` dedektör farkını gece ve yakınlaşma karelerinde gözle kanıtlar. | 4. `phase2_raw_vs_clean_speed.png` *(Ham testere dişi `86.5 px/s` vs Katman 0 `55.8 px/s`, `-%35.5`)*<br>5. `phase2_night_default_vs_best.png` *(Gece: Default 2 tespit + bina yanlış alarmı vs Best 5 gerçek araç)*<br>6. `phase2_nms_default_worst_best.png` *(Near-miss: Default 7 vs Worst `nms=False` 6 sahte çift kutu vs Best 8 temiz araç)*<br>7. `phase2_benchmark_summary.png` *(4 dedektör konfigürasyonu özet bar grafiği)* |
| **[yolo_byte_track.ipynb](../colab-notebooks/yolo_byte_track.ipynb)** | Faz 0 başlangıcında `YOLO26` ve `ByteTrack`/`TrackTrack` fizibilitesini test etmek için kullanılan ilk Colab/lokal ön keşif defteri. | — *(Push öncesi tüm notebook'larda **Clear All Outputs** uygulanır.)* |
