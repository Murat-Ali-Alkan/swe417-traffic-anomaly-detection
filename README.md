# SWE 417 Digital Image Processing — Project-9

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Amaç:** Sabit CCTV kavşak görüntülerinden **çarpışma (`collision`)**, **kıl payı atlatma (`near_miss`)**, **ters yön (`wrong_way`)** ve **ani yavaşlama (`sudden_decel`)** anomalilerini otomatik tespit etmek.  
> **Donanım:** `device: "auto"` (`cuda → mps → cpu`) ile NVIDIA GPU'da FP16, GPU yoksa otomatik CPU (FP32) çalışır.

---

## Güncel Ekip İş Bölümü (Önce Görev 1, Sonra Paralel Görev 2 & 3)

| Görev | Sorumlu | Görev Dokümanı | Branch |
|---|---|---|---|
| **Görev 1 — İlk Adım / Ön Koşul (Öğrenme Koçu & Savunma)** | Tüm Ekip (`@mur`, `@cey`, `@sud`) | **[04_ogrenme_kocu_agent.md](sunum_rehberi/04_ogrenme_kocu_agent.md)** | *(yalnızca yerel `local-deneme/`)* |
| **Görev 2 — `data/dev/` Genişletme & v2 İyileştirme** | Takım Üyesi A | **[V2_IMPROVEMENT_TASK.md](V2_IMPROVEMENT_TASK.md)** | `feat/<isim>/v2-improvement` |
| **Görev 3 — 3 Literatür Baseline Kıyaslaması** | Takım Üyesi B | **[BASELINE_TASK.md](BASELINE_TASK.md)** | `feat/<isim>/baselines` |

> Önce herkes **Görev 1** ile `src/` akışına hâkim olur. Ardından Görev 2 ve Görev 3 **0 ortak `.py`/`.ipynb` dosyası** ile tamamen paralel yürür; ikisi `main`'e birleştiğinde final `demo_test25.ipynb` koşusu alınır.

### AI Agent ile 10 Saniyede Başla (Kopyala-Yapıştır Prompt)

Repoyu yeni çektiysen kendi AI agent'ına doğrudan şu mesajı yapıştır:

```text
Bu projeye yeni katılan bir takım üyesiyim ve önce sisteme gerçekten hâkim olmak istiyorum.
Önce yalnızca şu 4 dosyayı oku (development/ klasörüne dokunma):
- Proje/Codes/AGENTS.md
- Proje/Codes/README.md
- Proje/Codes/sunum_rehberi/00_hap_bilgiler.md
- Proje/Codes/sunum_rehberi/04_ogrenme_kocu_agent.md

Ardından bana DIP/CV dersini ilk kez alan bir öğrenciye anlatır gibi, teknik terimleri parantez içinde günlük dille açarak çok kısa ve samimi bir Türkçe ile:
1) Projenin ne yaptığını ve src/ akışını en fazla 5 kısa maddede özetle,
2) Takım iş bölümünü tek bakışta göster (Önce herkes Görev 1: Öğrenme Koçu; ardından paralel Görev 2: v2 İyileştirme veya Görev 3: 3 Literatür Baseline),
3) Bilgisayarımda dip-project ortamı ile data/dev/ videolarının hazır olup olmadığını tek satırda kontrol et,
4) Görev 1 (04_ogrenme_kocu_agent.md) ile nasıl başlamak istediğimi sor:
   - A) Mod 1: Kodlayarak Mini-Lab (local-deneme/ içinde adım adım)
   - B) Mod 2: Hızlı Dosya Dosya Kod Turu
   - C) Görev 1'i zaten bitirdim, artık Görev 2 veya Görev 3'e geçmek istiyorum
Cevabımı bekle; seçtiğimde yalnızca o görevin .md kurallarına, izinli dosya sınırına ve sıfır data/test_25/ sızıntısı kuralına uyarak adım adım ilerle.
```

---

## Ekip & Sunum Rehberi (`sunum_rehberi/`)

Projeyi ilk kez açan ekip arkadaşları veya canlı sunum sırasındaki sorular için 5 kısa rehber:
- **[00_hap_bilgiler.md](sunum_rehberi/00_hap_bilgiler.md)** — 10 satırda *"Ne için ne kullandık?"* (en kritik teknolojilerin ezber kartı).
- **[01_kod_haritasi.md](sunum_rehberi/01_kod_haritasi.md)** — Canlı sunumda hoca sorusuna göre **1 tıkla tam kod satırına** zıplama tablosu.
- **[02_algoritma_anlatimi.md](sunum_rehberi/02_algoritma_anlatimi.md)** — Günlük hayat benzetmeleri ve Mermaid şemalarıyla sıfırdan tüm katmanların anlatımı.
- **[03_hoca_soru_cevap.md](sunum_rehberi/03_hoca_soru_cevap.md)** — Savunmada gelmesi en olası 16 soru, kısa net cevapları ve doğrudan kod kanıtları.
- **[04_ogrenme_kocu_agent.md](sunum_rehberi/04_ogrenme_kocu_agent.md)** — Ekip üyeleri ve AI agent'ları için 3 modlu etkileşimli öğrenme koçu (Mini-Lab, Kod Turu ve Canlı Hoca Provası).

---

## Klasör Yapısı (`Proje/Codes/`)

```text
Proje/Codes/
├── src/                        # Final çalışan pipeline kodları (~1.500 satır, ders-seviyesinde sade)
│   ├── default.yaml            # Varsayılan v2.1 konfigürasyonu (tüm model, tracker, ROI ve anomali eşikleri)
│   ├── v1.yaml                 # Birebir v1.0 (6 kliplik ilk dev) profili (`config_path="src/v1.yaml"`)
│   ├── preprocess.py           # Katman 0: YAML okuyucu ve donmuş kare filtresi (cv2.absdiff)
│   ├── detect_track.py         # Katman 1–2: YOLO26m (@960) + ByteTrack (agnostic_nms)
│   ├── kinematics.py           # Katman 3: Zemin noktası, Medyan + Savitzky-Golay hız/ivme (bl/s)
│   ├── roi.py                  # Katman 4: Park filtresi, DIP Morfoloji yol maskesi + LOTO akış yönü
│   ├── local_dip.py            # Katman 5-DIP: Lokal Farnebäck Optical Flow, Sobel & gece enkaz kurtarma
│   ├── anomalies.py            # Katman 5: 4-sınıf anomali kuralları + zaman-konum NMS
│   ├── visualizer.py           # Uçtan uca RAM pipeline + sunum kalitesinde HUD/ok/PiP video çizici
│   ├── baselines.py            # MOG2 + Blob, Isolation Forest ve Basit YOLO + IoU
│   ├── baseline_viz.py         # Dört yöntemin eşzamanlı 2×2 MP4 karşılaştırması
│   └── eval.py                 # Ground Truth karşılaştırması, 6 sütunlu system_truth.csv, baseline tabloları ve grafikler
├── data/                       # Ham giriş videoları (.gitignore'da: dev/ ve test_25/ + ground_truth.csv)
├── outputs/                    # Üretilen tüm çıktılar (.gitignore'da: videos/ ve evaluation/)
├── sunum_rehberi/              # Ekip çalışma, canlı kod haritası ve AI öğrenme koçu (5 kısa .md)
├── V2_IMPROVEMENT_TASK.md      # Görev 2 devri: data/dev/ genişletme + 3 yeni fizik kuralı + v2 rehberi
├── BASELINE_TASK.md            # Görev 3 devri: 3 bağımsız literatür baseline kıyaslama planı
├── development/                # Legacy geliştirme arşivi (eski faz dokümanları, benchmarklar ve indirme betikleri)
├── demo_dev.ipynb              # data/dev/ için tek/toplu interaktif sunum defteri
├── demo_baselines.ipynb        # Tek video veya seçili videolar için 2×2 karşılaştırma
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
- **[demo_dev.ipynb](demo_dev.ipynb):** `PROFIL = "v2" / "v1"` seçicisiyle 25 geliştirme videosunu tek tek, topluca veya `ground_truth.csv` üzerinde değerlendirir.
- **[demo_baselines.ipynb](demo_baselines.ipynb)** — Adım 1'de `VERI_SETI` (`"test_25"` veya `"dev"`) ve `PROFIL` (`"v2"` veya `"v1"`) seçin. Adım 2 tek videoyu, Adım 3 seçili tüm videoları işler. H.264 çıktısı için PyAV gerekir (`pip install av`).
  - Her video için `outputs/videos/baselines_<PROFIL>/<video_stem>_4way.mp4` üretilir. Üst sırada MOG2 ve Isolation Forest, alt sırada Basit YOLO + IoU ve seçilen sistem profili (`v2` veya `v1`) aynı kareyi gösterir; üç yöntem tek YOLO26m + ByteTrack geçişini paylaşır.
  - Alt şeritte ortak zaman ve varsa camgöbeği Ground Truth aralıkları görünür. `test_25` yalnızca final sunumu ve doğrulama içindir.
- **[demo_test25.ipynb](demo_test25.ipynb):**
  - *Adım 1:* `PROFIL = "v2"` (`src/default.yaml` → `outputs/test_v2/`) veya `PROFIL = "v1"` (`src/v1.yaml` → `outputs/test_v1/`) seçilir; mevcut çıktılar birbirini ezmez.
  - *Adım 2:* Tek bir `test_25` videosunu canlı çalıştırıp GT karşılaştırmalı MP4 üretir.
  - *Adım 3:* 25 test videosunu değerlendirir; 25 sunum MP4'ünü, 6 sütunlu `system_truth.csv` dosyasını, karşılaştırma tablosunu ve PNG grafikleri üretir.
    - `BASELINE_KIYASLA = True` (varsayılan) ile tek YOLO26m + ByteTrack geçişinde **5 yöntem** (`MOG2`, `Isolation Forest`, `Simple YOLO+IoU`, `Proposed v1`, `Proposed v2`) birlikte değerlendirilir; standart F1/FAR tablolarına ek olarak sunuma özel `anomaly_counts_summary.csv`, `anomaly_counts_per_video.csv` ve GT çizgili yığılı `anomaly_counts_chart.png` kaydedilir.
  - *Adım 4:* Kaydedilmiş `metrics_report.md`, `comparison_table.csv`, Confusion Matrisi ve grafikleri yeniden model koşturmadan **1 saniyede** ekrana basar.
  - *Adım 5 — Anlık 5'li Kıyaslama & Anomali Sayım Panosu:* Modeli yeniden çalıştırmadan `anomaly_counts_summary.csv`, `anomaly_counts_chart.png`, `anomaly_counts_per_video.csv`, `baseline_comparison.md`, `baseline_table1_common.csv`, `baseline_table2_multiclass.csv` ve `baseline_comparison_chart.png` dosyalarını gösterir.

> **GitHub Kuralı:** `outputs/`, `data/*/*.mp4` ve `*.pt` dosyaları `.gitignore` ile hariç tutulur. Notebook'ları commit/push etmeden önce **Clear All Outputs** uygulayın.
