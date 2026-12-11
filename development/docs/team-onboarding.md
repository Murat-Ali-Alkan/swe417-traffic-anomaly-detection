# SWE 417 — Project-9: Ekip Arkadaşları İçin Hızlı Başlangıç ve Kavrama Rehberi (`team-onboarding.md`)

> **Hoş geldin!** Bu dosya, projeye şu ana kadar hiç bakamamış bir ekip arkadaşının **10–15 dakikada** tüm hikâyeyi, her dosyanın neden var olduğunu ve ara sunumda neler anlatacağımızı eksiksiz kavraması için sıfırdan, sade bir dille hazırlanmıştır.

---

## 1. 60 Saniyede: Biz Ne Yapıyoruz?

**Projemiz:** Sabit kavşak güvenlik kamerası (CCTV / MOBESE) videolarından **4 trafik anomalisini** otomatik olarak tespit eden hibrit (Derin Öğrenme + Klasik Görüntü İşleme) bir sistem kuruyoruz:

1. **Çarpışma (`collision`)**
2. **Kıl Payı Atlatma (`near_miss`)**
3. **Ters Yön (`wrong_way`)**
4. **Ani Yavaşlama (`sudden_decel`)**

*Kapsamımız yalnızca motorlu araçlardır (`car`, `motorcycle`, `bus`, `truck`).*

### Sistemin Büyük Resmi (Şu An Neredeyiz?)

```mermaid
flowchart LR
    A["Ham CCTV Video\n(6 dev / 25 test)"] --> B["✅ Katman 0 (Faz 1)\nsrc/preprocess.py\nDonmuş Kare Filtresi + dt"]
    B --> C["✅ Katman 1 (Faz 2A)\nYOLO26m @ 960\nAraç Tespiti"]
    C --> D["🔜 Katman 2 (Faz 2B-2C)\nTracker Seçimi +\nsrc/detect_track.py"]
    D --> E["⏳ Faz 3–4\nKinematik (Hız/İvme)\n+ Şerit ROI / Akış"]
    E --> F["⏳ Faz 5–6\n4 Anomali + Lokal\nFarnebäck Optical Flow"]
    F --> G["⏳ Faz 7\nMühürlü 25 Test Videosu\nFinal Değerlendirme"]
```

- **Ara sunuma kadar bitirdiğimiz yer:** **Faz 0 + Faz 1 + Faz 2A** (Veri seti + Katman 0 + Dedektör & NMS kıyaslaması + 2 görsel demo notebook + 7 sunum grafiği!).
- **Ara sunum sonrası sıradaki adım:** Faz 2B (`ByteTrack` vs `TrackTrack` vs `BoT-SORT`) → Faz 2C (`src/detect_track.py`) → Faz 3–7.

---

## 2. Koda Dokunmadan Önce Bilmen Gereken 3 Altın Kural

1. **🚫 Data Leakage Yasağı (`data/test_25/` Mühürlüdür!):**
   - Elimizde **6 geliştirme (`data/dev/`)** ve **25 test (`data/test_25/`)** videosu var.
   - Tüm denemeler, eşik ayarları ve kıyaslamalar **YALNIZCA `data/dev/`** üzerinde yapılır. `data/test_25/` videolarına Faz 7 final testine kadar **asla dokunulmaz** (ders şartı: *"use these only for test"*).
2. **📁 Klasör Hijyeni (Neyi Nereye Koyuyoruz?):**
   - **`src/`** → Yalnızca kesinleşmiş, test edilmiş **final** Python modülleri (`src/preprocess.py`, yakında `src/detect_track.py`...).
   - **`experiments/`** → Lokal Python (`.py`) kıyaslama ve benchmark deneyleri.
   - **`colab-notebooks/`** → Görsel inceleme ve sunum grafiği üreten `.ipynb` defterleri.
3. **🧹 GitHub Kuralı (`Clear All Outputs`):**
   - `.mp4` videoları, `.pt` model dosyaları ve `outputs/` klasörü `.gitignore` ile otomatik gizlenir.
   - **Ama** `.ipynb` notebook dosyalarını GitHub'a pushlamadan önce mutlaka **Clear All Outputs** (Tüm Çıktıları Temizle) yap; yoksa gömülü resimler repoyu şişirir!

---

## 3. 10 Dakikada Kendi Bilgisayarında Çalıştır (GPU Şart Değil!)

Tüm kodlar **`device: "auto"`** ile yazıldı: NVIDIA GPU varsa otomatik **CUDA (FP16)**, Mac varsa **MPS**, ekran kartı yoksa otomatik **CPU** kullanır.

```powershell
# 1) Repoyu çek ve Proje/Codes klasörüne gir
cd Proje\Codes

# 2) İzole Python 3.12 ortamını kur (ilk kez yapıyorsan)
conda create -n dip-project python=3.12 -y
conda activate dip-project
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate dip-project

# 3) Paketleri kur
# -> NVIDIA GPU'n varsa ÖNCE: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# -> GPU'n yoksa:             pip install torch torchvision
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt

# 4) Her şey çalışıyor mu tek komutla kontrol et
python smoke_test.py

# 5) 6 geliştirme videosunu indir (hemen notebook'ları çalıştırmak için bu yeterli!)
python download_dev_videos.py
```

*(25 test videosunu da indirmek istersen `python download_test25_videos.py` çalıştırabilirsin — hepsi otomatik kırpılıp doğrulanır; ama unutma, `test_25` üzerinde geliştirme/ayar yapmıyoruz!)*

Ardından VS Code'da şu iki notebook'u **`dip-project`** kernel'iyle açıp `Run All` dediğinde bütün projeyi gözünle göreceksin:
1. [`colab-notebooks/01_preprocess_demo.ipynb`](../colab-notebooks/01_preprocess_demo.ipynb)
2. [`colab-notebooks/02_phase2_detector_demo.ipynb`](../colab-notebooks/02_phase2_detector_demo.ipynb)

---

## 4. Dosya Dosya: "Bu Dosya Neden Var?" Rehberi

### A) Kök Klasör (`Proje/Codes/`)
| Dosya | Ne İşe Yarar? | Neden Var? |
|---|---|---|
| [`README.md`](../README.md) | Projenin giriş ve kurulum rehberi. | Ekip içi ortak başlangıç sayfası. |
| [`configs/default.yaml`](../configs/default.yaml) | Tüm ayarların (`model`, `imgsz`, `conf`, `iou`, `preprocess`) tutulduğu tek dosya. | Ayar değiştirmek için Python kodlarının içine girip satır aramayalım diye. |
| [`requirements.txt`](../requirements.txt) | Gerekli tüm Python kütüphanelerinin listesi. | Herkesin bilgisayarında birebir aynı paketler tek komutla kurulsun diye. |
| [`smoke_test.py`](../smoke_test.py) | Kurulum ve donanım (GPU/CPU) doğrulama testi. | "Bende çalışıyor, sende neden hata veriyor?" krizini ilk 1 dakikada çözmek için. |
| [`download_dev_videos.py`](../download_dev_videos.py) | 6 geliştirme videosunu `data/dev/` altına indirir. | Büyük `.mp4` dosyaları GitHub'a konmaz; herkes aynı 6 videoyu tek komutla indirir. |
| [`download_test25_videos.py`](../download_test25_videos.py) | 25 orijinal test videosunu (6'sı otomatik temiz kesitli, 3'ü Lanczos `576p`) `data/test_25/` altına indirir. | Tüm ekip ve değerlendirme ortamı birebir aynı 25 videoya sahip olsun, `dev` ile `0` çakışma garantilensin diye. |

### B) Final Kod (`src/`) ve Deneyler (`experiments/`)
| Dosya | Ne İşe Yarar? | Neden Var? |
|---|---|---|
| [`src/preprocess.py`](../src/preprocess.py) | **Katman 0:** Video şartlarını (`≥ 512×512`, `≥ 15 sn`) denetler ve çalışma zamanında donmuş CCTV karelerini (`cv2.absdiff < 0.02`) atlayarak gerçek zaman adımı `dt` ile temiz kareler üretir. | Gerçek CCTV kayıtları sık sık aynı kareyi 2 kez tekrarlar (`dev_05_decel` içinde `%12.06`!). Temizlenmezse araç durmuş gibi görünür ve hız grafiği testere dişi gibi bozulur. |
| [`experiments/phase2a_detector_benchmark.py`](../experiments/phase2a_detector_benchmark.py) | `yolo26s` vs `yolo26m`, `640` vs `960` ve 7 farklı NMS/End-to-End modunu `data/dev/` üzerinde kıyaslayan toplu ölçüm scripti. | Dedektörü ezbere seçmek yerine RTX 3050 Ti (4 GB VRAM) üzerinde FPS, VRAM, gece tespiti ve sınıf kararlılığını ölçerek bilimsel karar vermek için (`src/` dışında tutulur). |

### C) Veri Seti (`data/`)
| Dosya / Klasör | Ne İşe Yarar? | Neden Var? |
|---|---|---|
| `data/dev/` | 6 geliştirme videosu (`normal`, `collision`, `near_miss`, `wrong_way`, `decel`, `dark`). | Tüm deney, kalibrasyon ve demo notebook'ları burada çalışır. |
| `data/test_25/` + [`ground_truth.csv`](../data/test_25/ground_truth.csv) | 25 orijinal CCTV test videosu + elle izlenip etiketlenmiş 32 olay satırlık standart CSV (`video_name, video_labels, event_type, start_sec, end_sec, notes`). | Ders şartı (`≥ 25` benzersiz video, kendi orijinal etiketlerimiz) ve Faz 7 tarafsız final testi için. |

### D) Demo Notebook'lar (`colab-notebooks/`)
| Dosya | İçinde Ne Var? | Ne Zaman Açmalısın? |
|---|---|---|
| [`01_preprocess_demo.ipynb`](../colab-notebooks/01_preprocess_demo.ipynb) | Giriş seviyesi Türkçe anlatımla `src/preprocess.py` testi + 3 grafik (`0.50 vs 0.02` eşik, `cv2.absdiff` donmuş vs. hareketli SUV, gerçek `dt`). *(Kodsuz hızlı rehber: [`docs/notebooks/01_preprocess_demo.md`](notebooks/01_preprocess_demo.md))* | **İlk açacağın notebook!** Katman 0'ı 5 dakikada gözünle kavrarsın. |
| [`02_phase2_detector_demo.ipynb`](../colab-notebooks/02_phase2_detector_demo.ipynb) | `dev_05_decel` Ham vs. Katman 0 hız testi (`-%35.5` zikzak azalması!) + Gece ve Near-Miss karelerinde **Default vs. Worst vs. Best** görsel karşılaştırması (4 grafik). *(Kodsuz hızlı rehber: [`docs/notebooks/02_phase2_detector_demo.md`](notebooks/02_phase2_detector_demo.md))* | **İkinci açacağın notebook!** Faz 2A'da neden `yolo26m @ 960` seçtiğimizi gözünle görürsün. |
| [`yolo_byte_track.ipynb`](../colab-notebooks/yolo_byte_track.ipynb) | En başta `YOLO26` ve tracker fizibilitesini denediğimiz ilk keşif defteri. *(Hızlı rehber: [`docs/notebooks/yolo_byte_track.md`](notebooks/yolo_byte_track.md))* | Tarihsel/yedek; şu an ilk iki demo notebook çok daha güncel. |

### E) Dokümanlar (`docs/`) — **Önerilen Okuma Sırası**
Tüm belgeleri okumak zorunda değilsin; şu sırayla 15 dakikada her şeye hâkim olursun:
1. **[`midterm-presentation-summary.md`](midterm-presentation-summary.md)** ← **Önce bunu oku!** (Şu ana kadar yapılan her şeyin tek sayfalık ara sunum özeti.)
2. **[`00_NEREDE_KALDIK.md`](human/00_NEREDE_KALDIK.md)** & **[`04_TASK_BOARD.md`](agent/04_TASK_BOARD.md)** ← Ortak ekip panosu ve aktif Faz 2B–7 görev/Scope panosu *(eski tam yol haritası arşivi: [`legacy/roadmap.md`](agent/archive/legacy/roadmap.md))*.
3. **[`tools-and-reasons.md`](tools-and-reasons.md)** ← İncelediğimiz 4 akademik makaleden neyi alıp neyi elediğimiz.
4. **[`paper-reading-guide.md`](paper-reading-guide.md)** ← 4 PDF'in içinde kaybolmadan hangi makalenin hangi sayfasını okuyup hangilerini atlayacağın (~30 dk hedef okuma haritası).
5. **Detaya inmek istersen:**
   - Veri seti tablosu: [`dataset/test_25_ground_truth.md`](dataset/test_25_ground_truth.md)
   - Faz 1 (Katman 0) tasarım, görsel kod rehberi + kalibrasyon raporu: [`phases/phase1-preprocess/design.md`](phases/phase1-preprocess/design.md), [`code-walkthrough.md`](phases/phase1-preprocess/code-walkthrough.md) & [`report.md`](phases/phase1-preprocess/report.md)
   - Faz 2 (Dedektör & Tracker) protokol + deney raporu: [`phases/phase2-detect-track/design.md`](phases/phase2-detect-track/design.md) & [`benchmark-report.md`](phases/phase2-detect-track/benchmark-report.md)

---

## 5. Projeyi Anlatırken Bilmen Gereken 3 "Vay Be!" Deneysel Bulgumuz

Biz projede *"ezbere ayar seçtik"* demiyoruz; **her adımı deneyip veriye göre düzelttik**. Ara sunumda en çok puan getirecek 3 somut bulgumuz şunlar:

1. **Katman 0 Eşik Kalibrasyonu (`0.50 → 0.02`) & `-%35.5` Hız Zikzağı Azalması:**
   - Başta `0.50` koyduğumuz donmuş kare eşiği, gece videosunda (`dev_06_dark`) normal akan karelerin **`%85.6`'sını** yanlışlıkla siliyordu (çünkü sabit CCTV'nin %95'i hareketsiz asfalt!).
   - `data/dev/` ölçümüyle eşiği **`0.02`** yaptık → `dev_05_decel` içindeki **58 gerçek donmuş kare (`%12.06`)** temizlenirken gece/normal karelerin **`%98.54+`** kısmı korundu.
   - Gerçek `YOLO26s + ByteTrack` hız testinde Katman 0 + gerçek `dt`, aracın ortalama ani hız zikzağını **`86.5 → 55.8 px/s` (`-%35.5`)** düşürdü!
2. **`yolo26m @ 960` — Küçük VRAM ile Büyük Kalite Sıçraması:**
   - `yolo26m @ 960` (FP16) kulağa ağır gelse de 4 GB VRAM'in yalnızca **`%4`'ünü (`166 MB`)** kullanıyor ve **`34.3 FPS`** ile gerçek zamandan hızlı çalışıyor!
   - `yolo26s @ 640`'a göre gece tespitinde **`+%43.2`** artış (`dev_06_dark` Kare `#100`'de Default model benzin istasyonu binasını `truck` sanıp 3 hareketli arabayı kaçırırken, `yolo26m @ 960` binaya kanmadan **5 gerçek aracın tamamını** yakalıyor!) ve motosiklet tespitinde **`2.77×`** artış (`174 → 482`) sağladı.
3. **`nms=False` Tuzağı ve İki Katmanlı Sınıf Zorunluluğu:**
   - `YOLO26`'nın `nms=False` (`end2end=True`) modunu test ettiğimizde, IoU bastırması olmadığı için aynı aracın üstünde **6'ya kadar sahte çift kutu** patladığını gördük (`dev_03_nearmiss`'te `14 → 912` örtüşme!). Bu yüzden standart **`nms=None, iou=0.70`** (ve Aşama 2B'de doğrulanacak `agnostic_nms=True`) seçildi.
   - En iyi modelde bile yoğun trafikte (`dev_04_wrongway`) izlerin **`%43.8`'i** `car ↔ truck` gidip geldiği için **`entity_group = "vehicle"` + `dominant_class` (çoğunluk oylaması)** tasarımımız deneysel olarak kanıtlandı.

---

## 6. Ara Sunumda Hocadan Gelebilecek 6 Klasik Soru & Hazır Cevaplar

| Hoca Ne Sorabilir? | Kısa ve Net Cevabımız |
|---|---|
| **"PDF'te MOG2 + IoU önerilmiş, neden YOLO26 + modern tracker seçtiniz?"** | Çarpışma anında iki araç temas edince `MOG2` onları tek bir ön plan lekesine (blob) birleştirir ve kimlikler kaybolur; gölge/gece farı da `MOG2`'yi bozar. Biz tespitte `YOLO26`, klasik DIP'i ise en güçlü olduğu yerlerde kullanıyoruz. |
| **"Peki klasik Digital Image Processing (DIP) bu projenin neresinde?"** | 4 katmanda doğrudan klasik DIP var: (1) Katman 0'da gri dönüşüm + downsampling + `cv2.absdiff` donmuş kare filtresi, (2) Faz 3'te medyan & Savitzky-Golay sinyal filtreleme, (3) Faz 4'te OpenCV çokgen ROI & yön haritası, (4) Faz 6'da aday çarpışma bölgesinde lokal `Farnebäck Optical Flow` + OSD/kenar analizi. |
| **"25 test videosunu eğitimde veya ayarlamada kullandınız mı?"** | Hayır, kesinlikle kullanmadık. Tüm eşik (`0.02`) ve dedektör (`yolo26m @ 960`) kararları yalnızca 6 `dev` videosu üzerinde alındı; 25 test videosu (`0` ortak ID) Faz 7'ye kadar mühürlüdür. |
| **"Test setinin ground truth etiketlerini hazır bir datasetten mi aldınız?"** | Hayır; 25 videonun tamamı YouTube'dan seçilmiş ham sabit CCTV kayıtlarıdır. Ekipçe tek tek izleyip olay türlerini ve saniye aralıklarını kendi orijinal `ground_truth.csv` (32 olay satırı) dosyamıza işledik. |
| **"Donmuş kareleri neden makaledeki gibi `ffmpeg` ile silmediniz?"** | `ACCIDENT` makalesi (PDF s. 3) `ffmpeg` temizliğinin klipleri kısalttığını belirtiyor. Biz hem dersin `≥ 15 sn` ve orijinal video şartını korumak, hem GT saniyelerini kaydırmamak, hem de canlı CCTV akışında çalışabilmek için çalışma zamanında `cv2.absdiff` + gerçek `dt` tasarladık. |
| **"Ara sunumdan sonra (Faz 2B–7) sırada ne var?"** | Kazanan `yolo26m @ 960` ile 3 tracker'ı (`ByteTrack`, `TrackTrack`, `BoT-SORT` + `agnostic_nms`) kıyaslayıp `src/detect_track.py`'yi kilitleyeceğiz; ardından Faz 3 kinematik, Faz 4 ROI, Faz 5–6 dört anomali + lokal Optical Flow ve Faz 7 mühürlü 25 test videosu değerlendirmesiyle bitireceğiz. |
