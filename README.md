# SWE 417 Digital Image Processing — Project-9

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Amaç:** Sabit CCTV kavşak görüntülerinden **çarpışma (`collision`)**, **kıl payı atlatma (`near_miss`)**, **ters yön (`wrong_way`)** ve **ani yavaşlama (`sudden_decel`)** anomalilerini otomatik tespit etmek.  
> **Donanım:** `device: "auto"` (`cuda → mps → cpu`) ile NVIDIA GPU'da FP16, GPU yoksa otomatik CPU (FP32) çalışır.

---

## Ekip & Sunum Rehberi (`sunum_rehberi/`)

Projeyi ilk kez açan ekip arkadaşları veya canlı sunum sırasındaki sorular için 4 kısa rehber:
- **[00_hap_bilgiler.md](sunum_rehberi/00_hap_bilgiler.md)** — 10 satırda *"Ne için ne kullandık?"* (en kritik teknolojilerin ezber kartı).
- **[01_kod_haritasi.md](sunum_rehberi/01_kod_haritasi.md)** — Canlı sunumda hoca sorusuna göre **1 tıkla tam kod satırına** zıplama tablosu.
- **[02_algoritma_anlatimi.md](sunum_rehberi/02_algoritma_anlatimi.md)** — Günlük hayat benzetmeleri ve Mermaid şemalarıyla sıfırdan tüm katmanların anlatımı.
- **[03_hoca_soru_cevap.md](sunum_rehberi/03_hoca_soru_cevap.md)** — Savunmada gelmesi en olası 15 soru, kısa net cevapları ve doğrudan kod kanıtları.

---

## Klasör Yapısı (`Proje/Codes/`)

```text
Proje/Codes/
├── src/                        # Final çalışan pipeline kodları (~1.500 satır, ders-seviyesinde sade)
│   ├── default.yaml            # Tüm model, tracker, kinematik, ROI ve anomali eşikleri (tek kaynak)
│   ├── preprocess.py           # Katman 0: YAML okuyucu ve donmuş kare filtresi (cv2.absdiff)
│   ├── detect_track.py         # Katman 1–2: YOLO26m (@960) + ByteTrack (agnostic_nms)
│   ├── kinematics.py           # Katman 3: Zemin noktası, Medyan + Savitzky-Golay hız/ivme (bl/s)
│   ├── roi.py                  # Katman 4: Park filtresi, DIP Morfoloji yol maskesi + LOTO akış yönü
│   ├── local_dip.py            # Katman 5-DIP: Lokal Farnebäck Optical Flow, Sobel & gece enkaz kurtarma
│   ├── anomalies.py            # Katman 5: 4-sınıf anomali kuralları + zaman-konum NMS
│   ├── visualizer.py           # Uçtan uca RAM pipeline + sunum kalitesinde HUD/ok/PiP video çizici
│   └── eval.py                 # Ground Truth vs. 6 sütunlu system_truth.csv değerlendirme & PNG grafikler
├── data/                       # Ham giriş videoları (.gitignore'da: dev/ ve test_25/ + ground_truth.csv)
├── outputs/                    # Üretilen tüm çıktılar (.gitignore'da: videos/ ve evaluation/)
├── sunum_rehberi/              # Ekip çalışma ve canlı sunum rehberleri (4 kısa .md)
├── development/                # Legacy geliştirme arşivi (eski faz dokümanları, benchmarklar ve indirme betikleri)
├── demo_dev.ipynb              # data/dev/ için tek/toplu interaktif sunum defteri
├── demo_test25.ipynb           # data/test_25/ için canlı demo, 25 video koşusu + 1 sn sunum panosu
├── requirements.txt            # Python bağımlılıkları
└── README.md                   # Bu dosya
```

---

## Hızlı Başlangıç

### 1) Ortam Kurulumu (`dip-project`)
```powershell
conda create -n dip-project python=3.12 -y
conda activate dip-project
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # GPU yoksa: pip install torch torchvision
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```

### 2) Videoları İndir *(lokalde yoksa)*
```powershell
python development/scripts/download_dev_videos.py
python development/scripts/download_test25_videos.py
```

### 3) İnteraktif Sunum Defterlerini Çalıştır
- **[demo_dev.ipynb](demo_dev.ipynb):** 6 geliştirme videosunu tek tek veya topluca çalıştırıp `outputs/videos/dev/` altına sunum MP4'leri üretir.
- **[demo_test25.ipynb](demo_test25.ipynb):**
  - *Adım 2:* Tek bir `test_25` videosunu canlı çalıştırıp GT karşılaştırmalı MP4 üretir.
  - *Adım 3:* Tüm 25 test videosunu koşturur; 25 sunum MP4'ünü (`outputs/videos/test_25/`), birebir 6 sütunlu `system_truth.csv` dosyasını, karşılaştırma tablosunu ve 2 PNG grafiği (`outputs/evaluation/`) üretir.
  - *Adım 4:* Kaydedilmiş `outputs/evaluation/` raporlarını ve grafikleri yeniden model koşturmadan **1 saniyede** ekrana basar.

> **GitHub Kuralı:** `outputs/`, `data/*/*.mp4` ve `*.pt` dosyaları `.gitignore` ile hariç tutulur. Notebook'ları commit/push etmeden önce **Clear All Outputs** uygulayın.
