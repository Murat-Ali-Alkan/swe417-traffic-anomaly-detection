# SWE 417 Digital Image Processing — Project-9

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Amaç:** Sabit CCTV kavşak kamerası görüntülerinden **çarpışma**, **near-miss (kıl payı atlatma)**, **ters yön (wrong-way driving)** ve **ani yavaşlama (sudden deceleration)** anomalilerini otomatik tespit etmek.  
> **Donanım Uyumluluğu:** **GPU şart değildir.** Tüm kodlar `device: "auto"` (`cuda → mps → cpu`) ile hazırlanır; NVIDIA GPU varsa otomatik CUDA (FP16), Apple Silicon varsa MPS, GPU yoksa otomatik CPU (FP32) kullanılır.  
> **Not:** Bu dosya hem projenin giriş sayfası hem de yeni başlayan ekip arkadaşları için temel dosya/klasör rehberidir.

---

## Proje Dokümantasyonu (`docs/`)

Projenin tüm teknik kararlarını, ekip panosunu ve adım adım uygulama planını `docs/` klasöründe bulabilirsiniz:
- **[docs/human/00_NEREDE_KALDIK.md](docs/human/00_NEREDE_KALDIK.md)** — Ekip üyelerinin 1 dakikada son durumu, aktif fazı ve kimin ne üzerinde çalıştığını görebileceği tek sayfalık ortak pano.
- **[docs/human/01_PROJE_TASARIMI.md](docs/human/01_PROJE_TASARIMI.md)** — Ortak proje vizyonu, 4 hedef anomali ve katmanlı sistem akışı.
- **[docs/human/02_KARAR_GUNLUGU.md](docs/human/02_KARAR_GUNLUGU.md)** — Mimari ve tasarım karar günlüğü ("kim, ne zaman, neden seçti?").
- **[docs/human/03_KURULUM_VE_CALISTIRMA.md](docs/human/03_KURULUM_VE_CALISTIRMA.md)** — Yeni bilgisayarda 5 dakikalık kurulum, yerel `.agent-me` ayarı ve günlük ekip ritmi.
- **[docs/agent/04_TASK_BOARD.md](docs/agent/04_TASK_BOARD.md)** — Aktif fazlar (Faz 2B–7) için ortak görev, branch ve `Scope` kilit panosu *(Faz 0–2A arşivi: [docs/agent/archive/legacy/roadmap.md](docs/agent/archive/legacy/roadmap.md))*.
- **[AGENTS.md](AGENTS.md)** & **[docs/agent/00_START_HERE.md](docs/agent/00_START_HERE.md)** — AI agent'lar için İngilizce giriş noktası, ekip listesi (`@mur`, `@cey`, `@sud`) ve kişi bazlı çakışmasız handoff yönlendiricisi.
- **[docs/team-onboarding.md](docs/team-onboarding.md)** — Projeye yeni katılan/henüz bakamamış ekip arkadaşları için 10 dakikalık hızlı başlangıç, dosya rehberi ve sunum soru-cevap kılavuzu.
- **[docs/paper-reading-guide.md](docs/paper-reading-guide.md)** — 4 akademik makalede (54 sayfa) kaybolmadan yalnızca projeyi ilgilendiren ~14 kritik sayfayı okuma rehberi (kesin PDF sayfa/bölüm/tablo haritası).
- **[docs/midterm-presentation-summary.md](docs/midterm-presentation-summary.md)** — Ara sunuma kadar tamamlanan Faz 0–1–2A özeti, makale analizi, deneysel kararlar ve hazır 7 sunum görselinin haritası.
- **[docs/tools-and-reasons.md](docs/tools-and-reasons.md)** — İncelenen 4 akademik makalenin özeti, seçilen araçlar (`YOLO26`, `ByteTrack`/`TrackTrack`, lokal `Farnebäck Optical Flow`, `Savitzky-Golay` vb.) ve teknik gerekçeleri.
- **[docs/dataset/test_25_ground_truth.md](docs/dataset/test_25_ground_truth.md)** — Mühürlü 25 test videosunun olay etiketleri, başlangıç–bitiş zaman aralıkları, teknik ölçümleri ve dağılım özeti.
- **[docs/phases/phase1-preprocess/](docs/phases/phase1-preprocess/)** — Katman 0 (`src/preprocess.py`) tasarım gerekçeleri ([design.md](docs/phases/phase1-preprocess/design.md)), görsel kod anlatımı ([code-walkthrough.md](docs/phases/phase1-preprocess/code-walkthrough.md)) ve `data/dev/` eşik kalibrasyon raporu ([report.md](docs/phases/phase1-preprocess/report.md)).
- **[docs/phases/phase2-detect-track/](docs/phases/phase2-detect-track/)** — Faz 2 (`YOLO26` + Tracker) kıyaslama protokolü ([design.md](docs/phases/phase2-detect-track/design.md)) ve Aşama 2A dedektör/NMS deney raporu ([benchmark-report.md](docs/phases/phase2-detect-track/benchmark-report.md)).
- **[docs/notebooks/](docs/notebooks/)** — 3 `.ipynb` defteri için kod kalabalığına boğulmadan görsel anlatım rehberleri ([01_preprocess_demo.md](docs/notebooks/01_preprocess_demo.md), [02_phase2_detector_demo.md](docs/notebooks/02_phase2_detector_demo.md), [yolo_byte_track.md](docs/notebooks/yolo_byte_track.md)).

---

## Klasör Yapısına Hızlı Bakış

```text
Codes/
├── AGENTS.md                       # AI agent'lar için kısa giriş ve okuma sırası
├── docs/
│   ├── agent/                      # İngilizce agent SSOT (00_START_HERE, 04_TASK_BOARD, handoffs/, archive/)
│   ├── human/                      # Türkçe ekip panosu (00_NEREDE_KALDIK, tasarım, karar günlüğü, kurulum)
│   ├── team-onboarding.md          # Yeni ekip arkadaşları için 10 dk hızlı başlangıç & soru-cevap
│   ├── paper-reading-guide.md      # 4 makale için sayfa/bölüm bazlı hedef okuma rehberi
│   ├── midterm-presentation-summary.md # Ara sunum özeti (Faz 0–1–2A) & 7 görsel haritası
│   ├── tools-and-reasons.md        # Araç seçimi, makale analizi ve mimari gerekçeler
│   ├── dataset/
│   │   └── test_25_ground_truth.md # 25 test videosu olay etiketleri ve zaman aralıkları
│   ├── notebooks/                  # 3 .ipynb defterinin görsel & giriş seviyesi anlatım rehberleri
│   └── phases/
│       ├── phase1-preprocess/      # Katman 0 tasarım, görsel kod rehberi ve kalibrasyon raporu
│       └── phase2-detect-track/    # Faz 2 protokol (design.md) ve Aşama 2A raporu (benchmark-report.md)
├── configs/
│   └── default.yaml                # Projenin merkezi ayarlar dosyası (detector, tracker, preprocess)
├── src/
│   ├── __init__.py                 # Yalnızca final projede kullanılacak doğrulanmış modüller
│   └── preprocess.py               # Katman 0: video hijyen denetçisi ve donmuş kare filtresi
├── experiments/                    # Lokal .py kıyaslama, benchmark ve parametre deney scriptleri
├── data/
│   ├── dev/                        # Geliştirme ve ayar için 6 kliplik küçük set
│   └── test_25/                    # Yalnızca Faz 7 final testi için mühürlü 25 orijinal video + ground_truth.csv
├── outputs/                        # İşlenmiş videolar, olay JSON/CSV logları ve grafikler
├── colab-notebooks/                # Yalnızca Jupyter / Google Colab .ipynb defterleri (push öncesi Clear All Outputs!)
├── .gitignore                # GitHub'a yüklenmeyecek büyük/geçici dosya kuralları
├── requirements.txt          # Projenin Python kütüphane listesi
├── smoke_test.py             # Ortam ve donanım (GPU/CPU) doğrulama scripti
├── download_dev_videos.py    # 6 geliştirme videosunu (data/dev/) otomatik indirir ve doğrular
├── download_test25_videos.py # 25 mühürlü test videosunu (data/test_25/) otomatik indirir ve doğrular
└── README.md                 # Bu dosya (proje giriş ve yapı rehberi)
```

---

## Temel Dosyalar ve Klasörler Ne İşe Yarar?

### 1) `docs/` — Projenin Beyni (Kararlar & Yol Haritası)
- **[human/00_NEREDE_KALDIK.md](docs/human/00_NEREDE_KALDIK.md)** & **[human/02_KARAR_GUNLUGU.md](docs/human/02_KARAR_GUNLUGU.md):** Ortak ekip panosu ve kronolojik mimari karar günlüğü.
- **[agent/04_TASK_BOARD.md](docs/agent/04_TASK_BOARD.md):** Aktif fazlar (Faz 2B–7), görev sahipleri, branch'ler ve `Scope` kilitleri *(biten Faz 0–2A arşivi: [agent/archive/legacy/roadmap.md](docs/agent/archive/legacy/roadmap.md))*.
- **[tools-and-reasons.md](docs/tools-and-reasons.md):** Hangi aracı neden seçtiğimizi, neleri neden elediğimizi (ör. `YOLO26` + iki katmanlı sınıf tasarımı, tracker adayları, lokal Optical Flow) belgeler.
- **[dataset/test_25_ground_truth.md](docs/dataset/test_25_ground_truth.md):** 25 orijinal test videosunun etiketlerini, olay zaman aralıklarını, teknik ölçümlerini ve `data/test_25/ground_truth.csv` kaynağı olan düz olay çizelgesini tutar.
- **[phases/phase1-preprocess/](docs/phases/phase1-preprocess/):** Katman 0 donmuş kare filtresinin literatür gerekçelerini ([design.md](docs/phases/phase1-preprocess/design.md)) ve `data/dev/` üzerindeki `duplicate_diff_thresh: 0.02` kalibrasyon sonuçlarını ([report.md](docs/phases/phase1-preprocess/report.md)) belgeler.
- **[phases/phase2-detect-track/](docs/phases/phase2-detect-track/):** Faz 2 (`YOLO26` + Tracker) kıyaslama protokolü, iki katmanlı sınıf tasarımı ve benchmark raporlarını tutar.

---

### 2) `configs/default.yaml` — Projenin "Ayarlar Menüsü"
Bir uygulamada veya oyundaki **Ayarlar** ekranı neyse, `.yaml` dosyası da kod projesinin ayarlar sayfasıdır.

- **Neden var?** Yarın `yolo26s.pt` yerine `yolo26m.pt` denemek, güven eşiğini (`conf`) değiştirmek ya da takipçiyi `bytetrack.yaml` yerine `tracktrack.yaml` yapmak istediğimizde Python kodlarının içine girip satır aramayız — sadece bu dosyada **1 satırı değiştiririz**.
- **İçindeki satırların anlamı:**
  - `model: "yolo26s.pt"` → Kullanılacak nesne tespit modeli.
  - `imgsz: 640` → Videodaki karelerin modele girmeden önce ölçekleneceği boyut.
  - `conf: 0.20` → Güven eşiği (model *"bu %20'den fazla ihtimalle araç"* derse kabul et).
  - `iou: 0.70` → Aynı araç üzerinde üst üste binen fazladan kutuları temizleme eşiği.
  - `half: true` → GPU'da yarım hassasiyet (FP16) modu: neredeyse hiç doğruluk kaybetmeden **daha az VRAM ve daha yüksek hız** sağlar (CPU modunda otomatik devre dışı kalır).
  - `device: "auto"` → Hesaplama donanımını otomatik seçer: NVIDIA GPU varsa `cuda`, Apple Silicon Mac varsa `mps`, ekran kartı yoksa `cpu` kullanır.
  - `vehicle_ids: [2, 3, 5, 7]` → Modelin tanıdığı 80 nesne içinden sadece araçların numarası (`2=araba`, `3=motosiklet`, `5=otobüs`, `7=kamyon`).
  - `optional_vru_ids: [0, 1]` → İleride eklenirse yaya (`0`) ve bisiklet (`1`) sınıf numaraları.
  - `tracker.candidate` → Araçları kareler boyunca takip edecek algoritma dosyası (`bytetrack.yaml`, `tracktrack.yaml` veya `botsort.yaml`).
  - `preprocess` → Katman 0 video hijyen şartları (`min_width/min_height: 512`, `min_duration_sec: 15.0`) ve `data/dev/` üzerinde kalibre edilen donmuş kare filtresi ayarları (`duplicate_diff_thresh: 0.02`, `diff_resize_width: 320`).

---

### 3) `.gitkeep` — Boş Klasör "Yer Tutucusu"
- Git ve GitHub, **içi tamamen boş klasörleri kaydetmez** (görmezden gelir).
- `data/dev/.gitkeep`, `data/test_25/.gitkeep` ve `outputs/.gitkeep` içi tamamen boş, hiçbir kod çalıştırmayan küçük "yer tutucu" dosyalardır.
- Tek görevleri Git'e *"bu klasör bilerek açıldı, boş diye yok sayma"* demektir.
- Python kodlarımızı hiç etkilemez; klasöre videoları koyduktan sonra orada durmasının hiçbir zararı yoktur.

---

### 4) `.gitignore` — GitHub'a "Bunları Yükleme" Listesi
- GitHub kod saklamak içindir; yüzlerce MB'lık video dosyaları (`.mp4`, `.avi`), otomatik indirilen yapay zeka ağırlık dosyaları (`.pt`, `.onnx`), üretim çıktıları (`outputs/`), Python önbellekleri (`__pycache__/`) ve kişisel editör ayarları (`.vscode/`) GitHub'a atılmamalıdır (GitHub 100 MB üstü dosyaları zaten reddeder).
- `.gitignore` dosyası bu tür büyük veya geçici dosyaları otomatik olarak gizler; böylece `git add .` yapıldığında repoya yalnızca temiz kodlar ve dokümanlar gider.
- Videolar repoya atılmaz; herkes kendi bilgisayarında `download_dev_videos.py` ve `download_test25_videos.py` scriptleriyle aynı seti tek komutla otomatik indirir, `.pt` modelleri ise kod ilk çalıştığında otomatik indirilir.

---

### 5) `src/` ve `src/__init__.py` — Final Proje Kodları (Python Paketi)
- `src/` klasörü **yalnızca final projede kullanılacak**, doğrulanmış ve kalıcı modüller (`src/preprocess.py`, `src/kinematics.py`, `src/anomalies.py` vb.) için ayrılmıştır. Deneysel araç/model testleri buraya konulmaz.
- `src/` içinde `__init__.py` bulunması, Python'a *"burası sıradan bir klasör değil, içinden `from src.preprocess import ...` şeklinde kod çağırabileceğin bir **Python paketi**"* mesajını verir (içinin boş veya kısa bir yorum olması tamamen normaldir).

---

### 6) `experiments/` ve `colab-notebooks/` — Deney ve Tool Test Alanları
- **`experiments/`:** Lokal ortamda çalıştırılan tüm Python (`.py`) kıyaslama, benchmark ve eşik/parametre deney scriptleri (`phase2a_detector_benchmark.py`, `phase2b_tracker_benchmark.py` vb.) `src/` yerine burada tutulur.
- **`colab-notebooks/`:** Yalnızca Jupyter / Google Colab (`.ipynb`) deney defterleri içindir.
- **ÖNEMLİ GitHub Kuralı:** `colab-notebooks/` altındaki `.ipynb` dosyalarını GitHub'a pushlamadan önce mutlaka **Clear All Outputs** (Tüm Çıktıları Temizle) yapın. Aksi halde gömülü video/görsel çıktıları notebook boyutunu onlarca MB'a şişirir ve repoyu bozar.

---

### 7) `requirements.txt` — Projenin "Alışveriş Listesi"
- Projenin çalışması için gereken tüm dış Python kütüphanelerinin (`ultralytics`, `opencv-python`, `scipy`, `supervision` vb.) standart listesidir.
- **Ne işe yarar?** Ekip arkadaşları projeyi kendi bilgisayarına aldığında veya Google Colab'de açtığında, paket isimlerini tek tek hatırlamak yerine tek komutla (`pip install -r requirements.txt`) tüm kütüphaneleri eksiksiz kurabilmeyi sağlar.

---

### 8) `smoke_test.py` — Hızlı "Her Şey Çalışıyor mu?" Testi
- Yeni bir bilgisayarda veya ortamda kurulum bittikten sonra çalıştırılan tek komutluk kontrol scriptidir.
- Kullanılabilir donanımı (NVIDIA GPU / Apple MPS / CPU) otomatik algılar; tüm gerekli kütüphanelerin hatasız yüklendiğini, `yolo26s.pt` modelinin çalışabildiğini ve takipçi ayar dosyalarının erişilebilir olduğunu doğrular.

---

### 9) `download_dev_videos.py` & `download_test25_videos.py` — Otomatik Video İndirme
- **`download_dev_videos.py`:** Geliştirme ve eşik/tracker ayarları için kesinleşmiş **6 CCTV videosunu** `data/dev/` klasörüne indirir ve OpenCV ile doğrular.
- **`download_test25_videos.py`:** Final değerlendirmesi için kesinleşmiş **25 orijinal CCTV test videosunu** `data/test_25/` klasörüne indirir (`test_05`, `test_21`, `test_22`, `test_23`, `test_24`, `test_25` otomatik başlangıç kesiti kırpmalı ve `<512p` gelen 3 video için otomatik Lanczos `576p` normalizasyonu dahil).
- **Önemli (Data Leakage Kuralı):** `data/test_25/` klasörü yalnızca Faz 7 final testinde kullanılır; geliştirme ve ayar boyunca **yalnızca `data/dev/`** kullanılır.

---

## Ekip Arkadaşları İçin Hızlı Kurulum

### Adım 1 — İzole Conda Ortamını Oluştur (Herkes İçin Ortak)

```powershell
# Python 3.12 ile izole dip-project ortamı oluştur ve aktive et
conda create -n dip-project python=3.12 -y
conda activate dip-project

# (Windows'ta önerilir) Global kullanıcı paketlerinin bu ortama sızmasını kapat
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate
conda activate dip-project
```

### Adım 2 — Paketleri Kur (Bilgisayarına Uygun Seçeneği Kullan)

#### Seçenek A: NVIDIA GPU'su Olan Bilgisayarlar (CUDA — Hızlı)
```powershell
# ÖNCE CUDA destekli PyTorch'u kur (sürücüne göre cu126 / cu124)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Video kırpma ve çözünürlük normalizasyonu için ffmpeg'i kur
conda install -c conda-forge ffmpeg -y

# Ardından projenin geri kalan kütüphanelerini kur
pip install -r requirements.txt
```

#### Seçenek B: NVIDIA GPU Olmayan Bilgisayarlar (Sadece CPU veya Mac)
GPU olmadan da projenin tamamı çalışır (sadece `YOLO26` video işleme süresi biraz daha uzun olur: 15 sn'lik klip CPU'da ortalama ~30–90 sn sürer).
```powershell
# Standart PyTorch (~200 MB), ffmpeg ve proje kütüphanelerini kur
pip install torch torchvision
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```
> **CPU İpucu:** Geliştirme sırasında daha hızlı deneme yapmak istersen `configs/default.yaml` içinde geçici olarak `model: "yolo26n.pt"` seçebilirsin. 25 videoluk toplu final testi ise GPU'lu makinede veya ücretsiz Google Colab T4 üzerinde çalıştırılabilir.

### Adım 3 — Kurulumu Doğrula (Herkes İçin Ortak)

```powershell
# Donanımı otomatik algılar (GPU varsa CUDA, yoksa CPU)
python smoke_test.py

# İstenirse CPU modu elle de test edilebilir
python smoke_test.py --device cpu
```
Çıktının sonunda **`FAZ 0 SMOKE TEST BASARILI`** görüyorsan ortamın geliştirme için hazırdır.

### Adım 4 — Geliştirme ve Mühürlü Test Videolarını İndir

```powershell
# 6 geliştirme videosunu data/dev/ altına indirir ve doğrular
python download_dev_videos.py

# 25 mühürlü test videosunu data/test_25/ altına indirir ve doğrular (Faz 7'ye kadar dokunulmaz!)
python download_test25_videos.py
```
