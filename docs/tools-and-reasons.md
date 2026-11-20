# SWE 417 — Project-9: Araç Seçimi ve Teknik Gerekçeler (`tools-and-reasons.md`)

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Kaynaklar:** `Proje/Projeler_ 2026-2027.pdf`, `Proje/Notlar.txt`, `Proje/proje-yol-haritası.txt`, `Proje/Codes/colab-notebooks/yolo_byte_track.ipynb` ve `Proje/Project-related-docs` altındaki 4 akademik makale  
> **Hedef Donanım & Ortam:** Tüm kodlar **`device: "auto"` (`cuda → mps → cpu`)** ile hem **GPU'lu** (örn. RTX 3050 Ti 4 GB VRAM, FP16) hem **GPU'suz CPU** ekip bilgisayarlarında (FP32) sorunsuz çalışacak şekilde tasarlanmıştır | Opsiyonel ağır inference / B planı fine-tuning: **Google Colab T4 / A100 GPU**

---

## 1. Proje Kısıtları ve Tasarım İlkeleri

Araç seçiminin yalnızca teorik olarak "en iyi" değil, **projenin gerçek kısıtları altında en güvenilir ve uygulanabilir** olması gerekir:

| Kısıt / Gereksinim | Detay | Mimari Etkisi |
|---|---|---|
| **Hedef Anomaliler (4 sınıf)** | 1) **Çarpışma (Collision)**, 2) **Kıl payı atlatma (Near-miss)**, 3) **Ters yön (Wrong-way driving)**, 4) **Ani yavaşlama (Sudden deceleration)** | Sadece uzamsal (*spatial*) veya sadece çarpışma odaklı yöntemler yetmez; hem **tekil araç kinematiği** hem **araç çifti etkileşimi** hem de **lokal görüntü hareketi** gerekir. |
| **Test Veri Seti Kuralı** | En az **25 farklı orijinal CCTV videosu** (≥ 512×512, ≥ 15 sn) ve **yalnızca test için** kullanılacak. | Test videoları üzerinde eğitim/overfitting yapılmayacak. Sıfırdan özel model eğitimi gerektirmeyen (**pre-trained detector + fiziksel/DIP kural & sinyal motoru**) bir yapı şart. |
| **Kalibrasyonsuz Farklı Kameralar** | 25 farklı CCTV sahnesinde kamera GPS konumu, lens parametreleri veya Google Maps eşleşmesi garanti değil. | Mutlak piksel eşikleri (`px/frame`) veya manuel GPS homografi zorunluluğu yerine **araç boyutuyla ölçek-normalize kinematik** kullanılmalı. |
| **Donanım & Çalışma Stratejisi** | **GPU şart değildir:** Tüm kodlar `device: "auto"` ile NVIDIA GPU (`cuda`), Apple Silicon (`mps`) veya **sadece CPU** üzerinde çalışır.<br>GPU'lu local referans: **RTX 3050 Ti (4 GB VRAM)**<br>Bulut: **Colab T4 / A100 GPU** (opsiyonel toplu ağır inference / B planı fine-tuning) | 6 katmandan 5'i zaten CPU'da çalışır; yalnızca `YOLO26` GPU'dan ciddi hız kazanır ama CPU'da da sorunsuz çalışır. Local 4 GB VRAM sınırı bir **sürüm sınırı değildir**; yalnızca GPU inference sırasında model ölçeğini (`n/s/m` vs `x` @ 1280px) ve 7B VLM'leri sınırlar. |
| **Ders Kapsamı (SWE 417 DIP)** | Klasik görüntü işleme (filtreleme, morfoloji, optical flow, kenar/yapısal analiz) + ML/DL entegrasyonu | Derin öğrenme (tespit) ile klasik DIP (lokal optical flow, sinyal filtreleme, ROI maskeleme, yapısal bozulma analizi) hibrit biçimde birleştirilmelidir. |

---

## 2. İncelenen 4 Makalenin Karşılaştırmalı Analizi

`Proje/Project-related-docs` altındaki tüm makaleler uçtan uca incelenmiş ve projemize doğrudan girdi sağlayan bulgular çıkarılmıştır:

| # | Makale | Temel Pipeline | Bize Katkısı (Benimsenecekler) | Projemize Uymayan / Elenen Kısımlar |
|---|---|---|---|---|
| **1** | **Ghahremannezhad et al. (2022)** *Real-Time Accident Detection in Traffic* | `YOLOv4` → `Kalman + Hungarian (4-cue cost)` → `Google Maps H⁻¹ + Haversine hız` → `Yaklaşma açısı + ani hız düşüşü` | • **3 aşamalı modüler mimari** (Detect → Track → Kinematics)<br>• **$f$-kare pencereli hız yumuşatma** ve durağan araç filtresi<br>• **Olay sonrası takip** (*post-conflict tracking*): near-miss ile çarpışmayı ayırmak için kritik<br>• V2V / V2P / V2B kapsama yaklaşımı | • **YOLOv4** (güncelliğini yitirdi)<br>• **Özel 4-ipuçlu takipçi** (RGB histogram gece/far parlamasında bozulur; makaledeki Denk. 3, 6, 8'de formül hataları var)<br>• **Google Maps $\mathbf{H}^{-1}$** (25 farklı kamerada GPS noktası yok)<br>• **Sadece yan darbe (*side-impact*) kuralı** ve ilk-son nokta eğimiyle açı hesabı (Denk. 11: arkadan çarpma, kafa kafaya çarpma, dönüşlü yol, ters yön ve tekil freni kaçırır) |
| **2** | **Picek et al. (CVPRW 2025)** *ACCIDENT Benchmark Dataset* (`accidentbench.github.io`) | `YOLO11x` + `ByteTrack` → `OpenCV Farnebäck Optical Flow (OF)` + `Object Size Dynamics (OSD)` + `5-frame median + z-score + KernelCPD`; ayrıca `Qwen2.5-VL-7B`, `Molmo-7B`, `DINOv2`/`SigLIP2` | • **YOLO11 + ByteTrack** kombinasyonunun sabit CCTV'de doğrulanmış olması<br>• **`ffmpeg` / kare-farkı ile donmuş tekrarlı kare temizliği** (*frame deduplication* — ani yavaşlama yanlış alarmlarını önler!)<br>• **Farnebäck OF + OSD çoklu ipucu füzyonu** (tekil ipuçlarından deneysel olarak daha iyi: $\mathcal{T}$ `0.259`/`0.266` → `0.287`)<br>• **Belirsizliğe duyarlı değerlendirme metrikleri** ($\mathcal{T}$ ve $\mathcal{S}$)<br>• **$\text{ACCIDENT}^R$** veri setinin çarpışma test videoları için kaynak olabilmesi | • **YOLO11x** (4 GB VRAM için ağır)<br>• **Zero-shot 7B VLM'ler** (`Qwen2.5-VL-7B`, `Molmo-7B`): 4 GB VRAM'e sığmaz, çok yavaş ve çarpışma sınıflandırmasında çoğunluk sınıfının bile altında (`0.115`–`0.271` vs `0.335`)<br>• **Tüm kare ortalamalı global OF/OSD** (kalabalık kavşakta tek araçlık fren/ters yön/near-miss'i ayıramaz)<br>• **Naif en yakın 2D kutu çifti** (perspektif nedeniyle kör görüntü merkezini bile zar zor geçiyor: `0.273` vs `0.250`) |
| **3** | **Tan et al. (ICTTE 2025)** *Integrated Framework for Detection & Geolocation* (`ITS-TrafAno`) | `YOLOX (BDD100K gündüz)` → `SORT` → `Piksel eşikli kural motoru` (Duran araç, Tıkanıklık, Yaya) → `4-nokta DLT Homografi + GIS yol ekseni` | • **Minimum iz uzunluğu ($L_{\min}$) ve ortalama güven ($ave_{\text{conf}}$) filtrelemesi** ile takipçi gürültüsünü bastırma<br>• **Çift segment doğrulaması** (tam iz + alt segment)<br>• **Yön kararında çoğunluk oylaması** (*majority voting*)<br>• **Gözetimsiz yön kümeleme fikri** (otoyoldaki 2 yönlü Otsu fikrinin kavşak için uzamsal ızgara yön histogramına genellenmesi) | • **Yalnızca gündüz BDD100K YOLOX** (gece CCTV'de düşer)<br>• **Sade SORT** (örtüşmede yüksek ID değişimi)<br>• **Ham piksel eşikleri** (`<10 px/frame`, `<5000 px²` — çözünürlük ve kamera açısına bağımlı)<br>• **Sadece otoyol anomalileri** (kavşakta kırmızı ışıkta duran araçlar "duran araç" kuralında sürekli yanlış alarm üretir)<br>• **9.04 m coğrafi konum hatası** (near-miss ve şerit analizi için çok kaba) |
| **4** | **Cleju & Catargiu (Sensors 2026)** *Landmark-Based Features for Vehicle Trajectory Anomaly Detection* (`TrafAlert`) | `Savant-AI / NVIDIA DeepStream` + `YOLOv7x` + `NvDCF` → `QGIS + cameratransform` → `Kalman + Kuadratik Enterpolasyon` → `ROI Kırpma` → `LDF / Fixed-MiPo` → `PyOD (GMM, ABOD, KNN, LOF)` | • **Zemin temas noktası yaklaşımı** (*ground-contact proxy*): bbox merkezi yerine **`(x_center, y_bottom - 0.1*h)`** kullanımı eğimli CCTV kameralarda çok daha kararlıdır<br>• **Sabit hızlı Kalman yumuşatma + kısa boşluk enterpolasyonu** (örtüşme kaynaklı 1–8 karelik kopmaları yamalar)<br>• **Dengesiz veri değerlendirme disiplini:** ROC-AUC yanıltıcı şekilde `~0.95` çıkabilir; mutlaka **PR-AUC, Precision, Recall, F1** raporlanmalı | • **DeepStream / Savant-AI + YOLOv7x** (ağır Linux/kurumsal altyapı, Windows + kısa takvim için uygun değil)<br>• **Zaman damgasız uzamsal LDF / Fixed-MiPo:** Hız/ivme/etkileşim olmadığı için çarpışma, ani fren ve near-miss'i **hiç tespit edemez**; en iyi çıkan *unsigned LDF* **yön körü** olduğu için ters yönü bile göremez<br>• **Tam giriş-çıkış ROI kırpması:** İzlerin %53.5'ini atar; kavşak ortasında kaza yapıp duran aracı siler!<br>• **PyOD (GMM/ABOD):** Aynı kameradan 500–5.000 normal iz gerektirir; 15 sn'lik test klibinde sadece ~5–30 araç vardır |

---

## 3. Proje PDF'indeki Önerilere Karşı Tasarım Kararlarımız

`Projeler_ 2026-2027.pdf` dosyasındaki teknik maddelere birebir bağlı kalmak yerine, makalelerden elde edilen ampirik bulgularla her maddeyi modernize ediyoruz:

1. **`Background Extraction (MOG2) + IoU Mapping` → YERİNE `YOLO26 + İncelenecek Modern Tracker (ByteTrack / TrackTrack / BoT-SORT)` (+ isteğe bağlı hareket maskesiyle yol ROI yardımı)**
   - **Neden:** Kavşaklarda gölgeler, gece araç farları ve özellikle çarpışma anında birbirine değen iki araç MOG2'de **tek bir ön plan lekesine (blob)** birleşir. Tam da iki ayrı aracın hızını ve etkileşimini ölçmemiz gereken anda kimlikler kaybolur. Saf IoU eşleştirme ise hızlı hareket veya 2–3 karelik örtüşmede ID koparır.
   - **Klasik DIP katkısı:** MOG2 veya kümülatif kare-farkı maskesi, takip yerine yalnızca **aktif yol bölgesini (motion heatmap)** ve park halindeki hareketsiz araçları ayırmakta hafif destek aracı olarak kullanılabilir.

2. **`Centroid Coordinates + Second Derivative` → GELİŞTİRİLEREK `Ground-Contact Proxy + Savitzky-Golay / Kalman + Ölçek-Normalize 1. & 2. Türev`**
   - **Neden:** Ham bbox merkezlerinden ardışık kare farkıyla 2. türev almak, dedektörün ±2–4 piksellik doğal titremesini kare farkında patlatarak sürekli sahte ivme zirveleri üretir. Ayrıca eğimli CCTV'de bbox merkezi araç boyut değiştirdikçe kayar; kamera uzaklığı değiştikçe piksel hızı yanıltıcı olur.
   - **Çözüm:** Paper 4'ün zemin noktası (`0.5w, y_bottom - 0.1h`) + Paper 1/2'nin pencere yumuşatması + **Savitzky-Golay polinom türev filtresi** + **araç boyutuna göre ölçek normalizasyonu** (`body-lengths/s` ve `body-lengths/s²`).

3. **`Optical Flow Magnitude Spikes + Structural Deformation` → LOKALİZE EDİLEREK `Aday Bölge Odaklı Farnebäck Optical Flow + Lokal OSD & Kenar/Gradyan Değişimi`**
   - **Neden:** Paper 2, Farnebäck Optical Flow ile OSD'nin birleşiminin tekil sinyallerden daha başarılı olduğunu gösterdi; ancak tüm görüntüye global olarak uygulandığında normal yoğun trafik dalgalarından yanlış alarm ürettiğini de kanıtladı.
   - **Çözüm:** Farnebäck Optical Flow'u tüm karede körlemesine değil, **aday çakışma/çarpışma bölgesinde (lokal ROI / araç çifti çevresi)** hesaplayarak hem hız kazanıyor hem de arka plan gürültüsünü sıfırlıyoruz. Yapısal bozulmayı (*structural deformation*) ise **bbox alan/en-boy oranı ani sapması (lokal OSD)** ve **lokal gradyan/kenar enerjisi değişimi** ile ölçüyoruz.

---

## 4. Seçilen Araçlar ve Kullanım Nedenleri (Katman Katman Mimari)

### Katman 0: Video Okuma ve Ön İşleme (Veri Hijyeni)
- **Seçilen Araçlar:** `OpenCV (cv2)` + `FFmpeg` (opsiyonel toplu ön hazırlık) + **Donmuş/Tekrarlı Kare Filtresi (`cv2.absdiff`)**
- **Neden:** Paper 2 (`ACCIDENT`) gerçek CCTV kayıtlarında kodlama hatasından kaynaklı donmuş/tekrarlı karelerin çok sık görüldüğünü ortaya koydu. Ardışık iki kare birebir aynıysa, takip edilen tüm araçların anlık hızı 0'a düşer ve **ani yavaşlama (sudden deceleration)** modülü her araç için sahte alarm üretir. Ortalama piksel farkı eşik altındaki donmuş karelerin atlanması (ve gerçek zaman farkı $\Delta t$'nin güncellenmesi) bu hatayı kökten engeller.

### Katman 1: Nesne Tespiti (Object Detection)
- **Seçilen Araç:** **`Ultralytics YOLO26`** (`ultralytics >= 8.4.0`)
  - **Cihaz Politikası (`device: "auto"`):** Tüm kodlar GPU zorunluluğu olmadan `auto` (`cuda → mps → cpu`) çalışır. NVIDIA GPU varsa otomatik `cuda` + FP16 (`half=True`), Apple Silicon varsa `mps` + FP32, GPU olmayan ekip bilgisayarlarında ise otomatik `cpu` + FP32 (`half=False`) kullanılır.
  - **Local geliştirme & inference:** **`yolo26s.pt`** (varsayılan) veya **`yolo26m.pt`** (`imgsz=640/960`; GPU'suz CPU bilgisayarlarda hızlı deneme için geçici olarak `yolo26n.pt` seçilebilir).
  - **Colab T4 / A100 (Opsiyonel / B Planı):** 25 test videosunda nihai toplu çıkarım için gerekirse `yolo26m.pt` / `yolo26l.pt` (ve Paper 2'deki gibi adaptif `1280px` ölçekleme). Pre-trained model gece veya uzak CCTV açılarında bariz kaçırma yaparsa, **25 test videosu kesinlikle eğitime sokulmadan** harici trafik verisiyle (`ACCIDENT^S` veya `BDD100K`) Colab A100 üzerinde fine-tuning B planı olarak tutulur.
- **İki Katmanlı Sınıf Tasarımı (`entity_group` + `dominant_class`):**
  - **Hedef Ham Sınıflar (MS COCO):** Öncelikli motorlu araçlar (`car=2`, `motorcycle=3`, `bus=5`, `truck=7`); kavşak V2P/V2B çakışmaları kapsama alınırsa `person=0`, `bicycle=1`.
  - **Katman A — Üst-Sınıf (`entity_group`):** Takip ve genel anomali akışında `car, motorcycle, bus, truck` sınıfları ortak **`vehicle`** üst-sınıfında değerlendirilir. Böylece `yolo_byte_track.ipynb` test loglarında da gözlenen `truck ↔ bus ↔ car` titremesi (class flickering) gereksiz ID kopmasına veya kural kesintisine yol açmaz.
  - **Katman B — Sabitlenmiş Alt-Sınıf (`dominant_class`):** Ham sınıf bilgisi silinmez; her Track ID boyunca gelen ham YOLO sınıfları saklanarak **çoğunluk oylamasıyla** (*majority voting*) aracın baskın gerçek türü (`car`, `bus`, `truck`, `motorcycle`) belirlenir. Bu sayede:
    - `bus`/`truck` gibi büyük araçların yan şeritleri perspektifle örtmesinden doğan sahte IoU çakışmalarına tolerans uygulanabilir,
    - `motorcycle` ile `bus/truck` arasındaki gerçek boyut farkının ölçek-normalize hız/ivme (`body-lengths/s`) eşiklerini bozması önlenebilir,
    - Yayalar dahil edilirse motosiklet üzerindeki sürücünün (`motorcycle` + `person` çift kutusu) sahte V2P alarmı üretmesi filtrelenebilir,
    - Hata ayıklama ve değerlendirme raporlarında olay türü araç sınıfına göre analiz edilebilir.
- **Neden `YOLO26` (`s`/`m`)?**
  1. **Güncel ve küçük nesnelerde güçlü mimari:** `YOLO26`, Distribution Focal Loss (DFL) katmanını kaldırarak daha hafif ve kararlı bir tespit başlığı sunar; **ProgLoss + STAL** kayıp fonksiyonları sayesinde yüksek açılı CCTV'lerdeki küçük/uzak araçlarda güçlüdür ve `yolo_byte_track.ipynb` ile Colab'de ilk doğrulaması yapılmıştır.
  2. **Neden `yolo26n` yerine `yolo26s` / `yolo26m`?** `yolo26n` (~2.6M param) çok hızlıdır ancak `yolo_byte_track.ipynb` çıktılarında zorlu/uzak karelerde tespit boşlukları ve `truck ↔ bus` sınıf titremesi göstermiştir. `yolo26s` ve `yolo26m`, 4 GB VRAM üzerinde FP16 inference'ta (~0.6–1.5 GB VRAM) rahatça gerçek zamanlı çalışırken tespit kararlılığını belirgin biçimde artırır.
  3. **Örtüşme ve `NMS` notu:** `YOLO26` çift başlıklı (*dual-head*) yapısı sayesinde hem standart yüksek doğruluklu modda hem `nms=False` (NMS-free) modunda çalışabilir. Çarpışma ve near-miss anlarında üst üste binen araç kutularının erken bastırılmaması için düşük güven eşiği (`conf=0.15–0.20`) ile standart vs. `nms=False` davranışı tracker incelemesi sırasında birlikte test edilecektir.
  4. **Gece ve farklı hava koşullarına dayanıklılık:** MS COCO ön-eğitimli ağırlıklar, Paper 3'teki yalnızca gündüz BDD100K ile eğitilmiş YOLOX'a kıyasla gece/yağmur sahnelerinde ek eğitim gerektirmeden daha genelleyici çalışır.
- **Elenen / İkincil Alternatifler:**
  - `YOLO11` (Paper 2 baseline) ve `YOLOv10` (eski notlar): Aynı `ultralytics` arayüzünde yer aldıkları için kıyaslanabilir olsalar da `YOLO26` daha güncel nesil ve küçük nesne avantajıyla birincil seçilmiştir.
  - `YOLO26x` / `YOLO11x` @ `1280px` (local): 4 GB VRAM'de Windows bellek payıyla birlikte OOM riski taşır (yalnızca Colab A100'de gerekirse opsiyonel).
  - `YOLOv4` (Paper 1) / `YOLOv7x` (Paper 4) / `YOLOX` (Paper 3): Daha eski nesil, daha zahmetli kurulum ve daha düşük doğruluk/hız oranı.
  - `Zero-Shot VLM'ler` (`Qwen2.5-VL-7B`, `Molmo-7B` — Paper 2): 4 GB VRAM'e sığmaz, kare başına saniyeler sürer ve Paper 2'de çarpışma sınıflandırmasında naif baseline'ın bile altında kalmıştır.

### Katman 2: Çoklu Nesne Takibi (Multi-Object Tracking) — *Durum: İncelenecek*
- **Karar Durumu:** **Henüz tek bir takipçiye kilitlenmemiştir — kıyaslamalı test ile seçilecektir.** Tüm adaylar `ultralytics` içinde tek parametreyle (`tracker=...`) değiştirilebildiği için ek geliştirme maliyeti oluşturmaz.
- **İncelenecek Adaylar:**
  1. **`ByteTrack` (`bytetrack.yaml`):** İki aşamalı (high-conf → low-conf) veri ilişkilendirme sayesinde çarpışma ve yoğun örtüşme anlarında düşük güvenli kutuları kurtarmada çok etkilidir. Paper 2'de sabit CCTV üzerinde doğrulanmıştır (`IoU=0.7`, `track_buffer=30`).
  2. **`TrackTrack` (`tracktrack.yaml`):** Güncel `ultralytics` varsayılan takipçisidir ve `yolo_byte_track.ipynb` içinde ön testi yapılmıştır. Kutu şekli, güven skoru ve hareket açısını birlikte kullanan çoklu ipucu maliyeti sayesinde daha muhafazakâr ve düşük ID-switch'li izler üretir; özellikle ters yön ve ani yavaşlama gibi kesintisiz uzun yörünge gerektiren anomalilerde güçlü adaydır.
  3. **`BoT-SORT` (`botsort.yaml` — Yedek Aday):** Kamera hareketi telafisi (GMC) ve geliştirilmiş Kalman filtresi sayesinde rüzgâr/direk titreşimi olan CCTV görüntülerinde ek dayanıklılık sunar.
- **Takipçi Seçim Kriterleri (3–4 temsili kavşak klibi üzerinde):**
  1. Kavşak geçişi boyunca **ID switch** sayısı,
  2. **Çarpışma ve near-miss örtüşmesi** sırasında her iki aracın ID'sinin eşzamanlı korunabilmesi,
  3. **İz parçalanma** (kısa kopuk parçalara bölünme) oranı.
- **Ortak Donanım Avantajı:** Üç aday da ağır bir derin ReID ağı (`DeepSORT` gibi) çalıştırmadığı için 4 GB VRAM bütçesini zorlamaz ve CPU'da milisaniyeler içinde çalışır.
- **Elenen Alternatifler:**
  - `Saf IoU` (PDF önerisi) ve `Sade SORT` (Paper 3): Düşük güvenli kutuları attığı için çarpışma anında iz kopar.
  - `4-ipuçlu özel tracker` (Paper 1): RGB histogram tabanlı görünüm maliyeti gece/far parlamasında ve gölgede bozulur.
  - `NvDCF / DeepStream` (Paper 4): Linux + NVIDIA DeepStream bağımlılığı nedeniyle Windows geliştirme ortamına ve kısa takvime uygun değil.

### Katman 3: Yörünge Temizleme, Sinyal İşleme ve Ölçek Normalizasyonu
- **Seçilen Araçlar:** **`NumPy`** + **`SciPy` (`scipy.signal.savgol_filter`, `scipy.signal.medfilt`, `scipy.interpolate`)**
- **Neden bu araçlar ve teknikler?**
  1. **Zemin temas noktası (`(x_c, y_bottom - 0.1*h)`):** Paper 4'te doğrulandığı üzere, perspektifli sabit CCTV'de aracın yol düzlemindeki konumunu bbox merkezinden çok daha istikrarlı temsil eder.
  2. **Kısa boşluk enterpolasyonu (`≤ 5–8 kare`):** Paper 4'teki yaklaşımla kısa örtüşme kopmalarını doldurarak hız/ivme türevinde yapay sıçramaları önler.
  3. **5-kare Medyan Filtre + Savitzky-Golay Filtresi (`savgol_filter`):** Paper 2'deki 5-kare medyan filtre ile tek karelik aykırı sıçramalar temizlenir; ardından `savgol_filter(..., deriv=0/1/2)` ile konum, hız (1. türev) ve ivme (2. türev) gürültüyü patlatmadan analitik olarak hesaplanır.
  4. **Araç-boyutu ölçek normalizasyonu:** Kamera GPS kalibrasyonu (Paper 1/3/4) olmadan, her aracın hız ve ivmesi kendi yumuşatılmış kutu ölçeğine ($s = \sqrt{w \cdot h}$) bölünerek **perspektif bozulması büyük ölçüde giderilir** (yakındaki büyük araç ile uzaktaki küçük araç aynı "araç boyu / saniye" biriminde kıyaslanır).
  5. **İsteğe bağlı homografi (`cv2.findHomography`):** Aynı kameradan çekilmiş ve şerit ölçüleri bilinen bir sahne varsa modüler olarak eklenebilir, ancak zorunlu bağımlılık değildir.

### Katman 4: ROI ve Şerit/Akış Yönü Modelleme
- **Seçilen Araçlar:** **`OpenCV` (`cv2.fillPoly`, `cv2.pointPolygonTest`)** + **JSON Konfigürasyon** + **Otomatik Uzamsal Izgara Akış Histogramı (`NumPy`)**
- **Neden hibrit ROI + akış yaklaşımı?**
  - Proje PDF'i trafik şeritleri, yaya geçitleri ve kavşak çakışma bölgeleri için dijital ROI tanımlanmasını bekliyor.
  - **JSON tabanlı hafif ROI tanımlayıcı:** Her kamera için birkaç saniyede çizilebilen çokgenler (kavşak çakışma alanı + beklenen şerit yön vektörleri) yüksek doğruluk sağlar ve park halindeki araçları dışlar.
  - **Otomatik baskın yön haritası (yedek/tamamlayıcı):** Paper 3'teki Otsu yön kümelemesi yalnızca 2 yönlü düz otoyollar için geçerlidir. Kavşaklar çok yönlü olduğundan, görüntüyü kaba bir uzamsal ızgaraya ($G \times G$) bölüp her hücredeki hareketli araçların baskın yön vektörünü hesaplamak, manuel şerit çizimi olmayan videolarda bile ters yön tespitini mümkün kılar.

### Katman 5: Lokal Hareket (Optical Flow) ve Yapısal Bozulma Analizi (Klasik DIP Katmanı)
- **Seçilen Araçlar:** **`OpenCV` (`cv2.calcOpticalFlowFarneback`, `cv2.Sobel` / `cv2.Canny`)** + **`NumPy` / `SciPy`**
- **Neden `Farnebäck` (ve neden tüm karede değil, lokal ROI'de)?**
  1. **Doğrudan OpenCV desteği ve sıfır eğitim:** Paper 2'de `cv2.calcOpticalFlowFarneback` sabit CCTV çarpışmalarında test edilmiş, ek GPU modeli gerektirmeyen sağlam bir klasik DIP yöntemidir.
  2. **Lokal hesaplama avantajı:** Yalnızca aday çarpışma/yakınlaşma kutusunun birleşim bölgesi (*union bbox* + %20 marj) üzerinde çalıştırıldığında:
     - Tüm kareye göre **5–10× daha hızlı** çalışır.
     - Kavşağın diğer köşesindeki normal akan araçların gürültüsü sinyale karışmaz (Paper 2'deki global OF yanlış alarm sorununu çözer).
  3. **Yapısal bozulma (*Structural Deformation*) vekil metrikleri:**
     - **Lokal OSD (Object Size Dynamics — Paper 2):** Çarpışma anında araçların kutu alanı $w \cdot h$ ve en-boy oranı $w/h$ ani sıçrama/büzülme gösterir (araç dönmesi, iç içe geçme, devrilme).
     - **Lokal Gradyan / Kenar Enerjisi ve Akış Varyansı:** Çarpışma ve enkaz/ani savrulma anında lokal bölgedeki optical flow yön entropisi (kaotik vektör dağılımı) ve kenar/yoğunluk farkı belirgin biçimde artar.

### Katman 6: Görselleştirme, Loglama ve Değerlendirme
- **Seçilen Araçlar:**
  - **Görselleştirme:** **`supervision`** (temiz bbox, track ID, yörünge izi, ROI çokgenleri) + **`OpenCV`** (zaman damgalı anomali uyarı bandı ve olay anı lokal akış görselleştirmesi).
  - **Kayıt & Raporlama:** **`Pandas`** + **`JSON`/`CSV`** (her olay için `video_id, event_type, start_sec, peak_sec, end_sec, track_ids, bbox, score`).
  - **Metrik & Grafik:** **`scikit-learn`** (`precision_recall_curve`, `average_precision_score`, `f1_score`) + **`Matplotlib`**.
- **Neden bu değerlendirme seti?**
  - Paper 4, dengesiz trafik verisinde `ROC-AUC`'nin yanıltıcı biçimde `~0.95` çıktığını kanıtlayarak **PR-AUC, Precision, Recall ve F1** raporlamasını önermiştir.
  - Paper 2'nin **Gaussian Temporal Similarity ($\mathcal{T}$, $\sigma_t \in \{0.5, 1, 2\}\text{ s}$)** ve **Spatial Similarity ($\mathcal{S}$)** metrikleri, zaman damgası ve konum hassasiyetini objektif ölçer.
  - Paper 1'deki **DR (Detection Rate), FAR (False Alarm Rate) ve FPS** ile sunumda karşılaştırılabilir somut mühendislik metrikleri elde edilir.

---

## 5. Dört Hedef Anomali İçin Sinyal & Araç Eşleştirmesi

| Hedef Anomali | Birincil Araçlar / Sinyaller | Yanlış Alarm (False Positive) Önlemi |
|---|---|---|
| **1. Ters Yön (Wrong-Way Driving)** | `YOLO26 + Seçilecek Tracker` → Zemin noktası yön vektörü $\hat{\mathbf{v}}_i(t)$ ↔ Şerit ROI vektörü (veya uzamsal ızgara baskın yönü) arasında kosinüs benzerliği ($\cos\phi < -0.5$) | En az $K$ ardışık kare süreklilik + **çoğunluk oylaması** (Paper 3) + minimum yer değiştirme eşiği (duran/park eden araçların jitter kaynaklı yön terslemesini eler). |
| **2. Ani Yavaşlama (Sudden Deceleration)** | `Donmuş kare filtresi` + `Savitzky-Golay` → Boylamasına ivme $a_{\parallel}(t) = \frac{\mathbf{a}\cdot\mathbf{v}}{\|\mathbf{v}\|}$ (ölçek-normalize) + bağıl hız düşüş oranı $\Delta v / v_{\text{prev}}$ | Yalnızca başlangıçta hareketli araçlarda ($v_{\text{prev}} > v_{\min}$) tetiklenir; kırmızı ışıkta zaten yavaşlayarak duran kuyruk hareketinden ayrılması için hem **ivme şiddeti** hem **kısa pencere hız düşüş oranı** birlikte aranır. |
| **3. Kıl Payı Atlatma (Near-Miss)** | `Çift bazlı kinematik`: Yakınsayan bağıl hız vektörleri + **TTC (Time-to-Collision)** / **CPA (En Yakın Yaklaşma Mesafesi)** (ölçek-normalize) + taraflardan birinde ani fren veya ani yön sapması ($\Delta\psi$) | Paper 2'nin kanıtladığı gibi yalnızca 2D yakınlığa bakılmaz; **yakınsama (birbirine doğru hareket)** şartı aranır. Fiziksel örtüşme şoku **yoktur** ve **olay sonrası takipte** (Paper 1) araçlar yoluna devam eder. |
| **4. Araç Çarpışması (Collision)** | **Çoklu ipucu füzyonu:** (a) Çift örtüşmesi (IoU / sıfıra yakın normalize mesafe — yan, arka, kafa kafaya tüm açılar) + (b) Aşırı ivme şoku veya ani yön kırılması + (c) **Lokal Farnebäck Optical Flow** patlaması/kaotik yön dağılımı + (d) **Lokal OSD** (kutu alan/oran bozulması) + (e) Olay sonrası ani duruş/savrulma | Tek bir sinyale güvenilmez; en az iki bağımsız katmanın (kinematik şok + yakın etkileşim/lokal flow-OSD) aynı zaman penceresinde çakışması gerekir. Kaza sonrası duran izler **asla silinmez** (Paper 4'ün aksine). |

---

## 6. Önerilen Python Teknoloji Yığını ve Ortam Durumu

İzole **`dip-project`** Conda ortamı (**Python 3.12**) hem GPU'lu (CUDA) hem GPU'suz (CPU) bilgisayarlarla uyumlu olacak şekilde tasarlanmıştır:

| Paket | Rolü | Kurulum Notu |
|---|---|---|
| `opencv-python` (`cv2`) | Video I/O, donmuş kare filtresi, Farnebäck Optical Flow, ROI, çizim | `requirements.txt` (CPU) |
| `numpy` | Vektör/matris kinematiği, TTC/CPA, yön histogramı | `requirements.txt` (CPU) |
| `scipy` | `savgol_filter` (1./2. türev), medyan filtre, enterpolasyon, Hungarian | `requirements.txt` (CPU) |
| `scikit-learn` | PR-AUC, Precision/Recall/F1, opsiyonel kümeleme | `requirements.txt` (CPU) |
| `matplotlib`, `pandas` | Raporlama, zaman serisi grafikleri, CSV/JSON çıktı | `requirements.txt` (CPU) |
| `torch` + `torchvision` | `YOLO26` çıkarım motoru (`device: "auto"`) | **NVIDIA GPU varsa:** CUDA sürümü (`cu126`)<br>**GPU yoksa:** Standart CPU sürümü |
| `ultralytics` (`>= 8.4.0`) | `YOLO26` (`yolo26s`/`yolo26m`, CPU'da opsiyonel `yolo26n`, A100'de opsiyonel `yolo26l`) + yerleşik `ByteTrack` / `TrackTrack` / `BoT-SORT` | `requirements.txt` |
| `supervision` | Temiz takipçi/ROI/yörünge görselleştirme yardımcıları | `requirements.txt` |
| `lap` (veya `lapx`) | Tracker doğrusal atama hızlandırıcısı | `requirements.txt` |

---

## 7. 25 Test Videosu İçin Veri Kaynağı Boşluk Uyarısı (Makalelerden Kritik Not)

İncelenen 4 makaledeki veri setleri incelendiğinde önemli bir dağılım boşluğu ortaya çıkmıştır:
- **`ACCIDENT^R` (Paper 2)** ve **`AccidentDetection` (Paper 1):** Gerçek sabit CCTV **çarpışma** videoları için çok güçlüdür; ancak **normal trafik, near-miss, ters yön ve tekil ani yavaşlama** videoları **içermez** (hatta Paper 2 sentetik üretimde near-miss'leri özellikle çıkarmıştır).
- **`TrafAlert / Podu Roș` (Paper 4):** Sabit kavşak CCTV'sinde **normal trafik** ve **uzamsal anomaliler (ters yön, yasak dönüş, şerit ihlali)** için referans sağlar.
- **Sonuç:** 25 test videomuzun tümü sadece çarpışma olursa, yanlış alarm oranı (FAR) ve diğer 3 anomali sınıfı ölçülemez. 25 videoluk test setini dengeli biçimde (ör. çarpışma + near-miss + ters yön + ani yavaşlama + tamamen normal trafik klipleri) oluşturmamız değerlendirmeyi çok güçlendirecektir.

---

## 8. Özet: Neden Bu Mimari?

Önerilen **`FFmpeg/OpenCV Ön İşleme` → `YOLO26s/m` (İki Katmanlı Sınıf: `entity_group` + `dominant_class`) → `İncelenecek Tracker (ByteTrack / TrackTrack / BoT-SORT)` → `Zemin Noktası + Savitzky-Golay + Ölçek-Normalize Kinematik` → `Hibrit ROI / Akış Haritası` → `Lokal Farnebäck Optical Flow + Lokal OSD` → `Çoklu İpucu Olay Motoru`** mimarisi:
1. **4 hedef anomalinin tamamını** tek bir tutarlı çerçevede kapsar (incelenen 4 makalenin hiçbiri tek başına dördünü birden kapsamıyor).
2. **Sıfırdan eğitim gerektirmez**, 25 test videosunun tamamında test-only kuralına %100 uyar (gerekirse yalnızca harici veriyle Colab A100 fine-tune B planı mevcuttur).
3. **`device: "auto"` ile donanım bağımsızdır:** NVIDIA GPU'lu makinelerde (örn. 4 GB VRAM RTX 3050 Ti) CUDA+FP16 ile gerçek zamana yakın, GPU olmayan ekip bilgisayarlarında ise CPU+FP32 ile sorunsuz çalışır; ağır toplu çıkarım için Colab T4/A100 ile uyumludur.
4. Hem **modern derin öğrenmeyi** hem de **klasik dijital görüntü işlemeyi (SWE 417 çekirdeği)** anlamlı, gerekçeli ve savunulabilir biçimde birleştirir.
