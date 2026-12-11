# Görev Devri (Work Order) — Görev 2: `data/dev/` Genişletme & v2 Başarı İyileştirme

> **Hedef:** Sistemin 6 kliplik küçük `data/dev/` setine aşırı uyum (overfitting) yapmasından kaynaklanan düşük genelleme skorlarını, **`data/test_25/` setine HİÇ DOKUNMADAN** genişletilmiş ~22 kliplik `data/dev/` üzerinde 3 sade fizik kuralı + eşik kalibrasyonuyla iyileştirmek ve yeni kuralları hem ekibe hem ajanlara eksiksiz belgelemek.  
> **Durum:** `OPEN` *(Takım üyesi A — Görev 3'ü yapandan farklı kişi — ve AI agent'ı için hazır devir dokümanı; `main`'e merge edilince silinebilir.)*

---

## 0. AI Agent İçin Hazır Başlatma Cümlesi (Kopyala-Yapıştır)

> **Ön Koşul:** Bu göreve geçmeden önce **Görev 1** (`sunum_rehberi/04_ogrenme_kocu_agent.md`) üzerinden `src/` akışını kısaca tanımış olman önerilir.

Kendi AI agent'ına şu cümleyle başla:
> `"AGENTS.md ve V2_IMPROVEMENT_TASK.md dosyalarını oku. Ben Görev 2'yi (v2 iyileştirme) üstlendim. Sadece izinli dosya sınırında kalarak ve data/test_25/'e asla bakmadan adım adım ilerleyelim."`

---

## 1. Neden v2 Yapıyoruz? (v1 Özeti & Kök Neden Teşhisi)

İlk çalışan sürüm (**v1**), yalnızca 6 geliştirme videosunda kalibre edildi ve mühürlü `data/test_25/` üzerinde ilk kez çalıştırıldığında şu genel sonuçları verdi *(25 video, `±2.0s` tolerans, Ort. `30.91 FPS`)*:

| Seviye / Sınıf | v1 Özeti (`test_25`) | Fiziksel Kök Neden (`test_25`'e bakmadan) |
|---|---|---|
| **Video Seviyesi** | `DR=0.71 · Prec=0.94 · F1=0.81 · FAR=0.25` | Anomalili videoyu yakalıyor ama olay zamanı/sınıfında fazla alarm üretiyor. |
| **`collision`** | `GT=15 · Pred=10 · TP=4 · FP=6 · FN=11` (`F1=0.32`) | İlk `data/dev/` setinde **0 gündüz çiftli çarpışma** vardı (sadece 1 gece parlamalı `blind_dip`); ayrıca **tek araçlı çarpışma** kuralı yok. |
| **`sudden_decel`** | `GT=5 · Pred=30 · TP=2 · FP=28 · FN=3` (`F1=0.11`) | İlk `dev` setinde **kalabalık/kırmızı ışıklı normal kavşak** yoktu; ayrıca kaza/near-miss sırasında frene basan araçlara ikinci kez `sudden_decel` yazılıyor. |
| **`near_miss`** | `GT=4 · Pred=13 · TP=0 · FP=13 · FN=4` (`F1=0.00`) | Tek kamera açısına (`dev_03`) kalibre edilmiş eşikler yoğun kavşaklarda yakın geçen araçlara fazla alarm veriyor. |
| **`wrong_way`** | `GT=4 · Pred=7 · TP=1 · FP=6 · FN=3` (`F1=0.18`) | Tek kavşak örneğine (`dev_04`) göre ayarlı eşikler farklı kamera geometrilerinde zayıf kalıyor. |

> **Bilimsel Not:** Bu v1 sonuçları final raporda **"İterasyon 1 (6 kliplik mini-dev) → İterasyon 2 (~22 kliplik genişletilmiş dev)"** gelişim tablosu olarak saklanacaktır.

---

## 2. Adım 1 — `data/dev/` Setini Genişletme (~22 Klip + `ground_truth.csv`)

Mevcut 6 klip (`dev_01`–`dev_06`) korunur; aynı **`data/dev/`** klasörüne **~16–18 yeni sabit CCTV kavşak klibi** eklenir:

| Kategori | Hedef Yeni Klip | Önerilen Kaynak | Etiketleme Yükü |
|---|---|---|---|
| **`collision`** *(gündüz + gece; t-bone, rear-end, sideswipe, tek araçlı)* | **6–8 klip** | **Kaggle `picekl/accident`** (`ACCIDENT`, CVPR 2025) — tamamını indirme; tekil `.mp4` + `labels.csv` satırlarını çek (~20–30 MB) | **Çok düşük** *(zaman damgaları `labels.csv`'de hazır)* |
| **Kalabalık `normal` kavşak** *(kırmızı ışık dur-kalk, yoğun dönüş)* | **4 klip** | YouTube sabit CCTV kavşak kanalları (`yt-dlp`) veya HF `thundarstrom/traffic-surveillance-video-corpus` | **Sıfır** *(anomali yok)* |
| **`near_miss`** | **2 klip** | YouTube sabit CCTV kanalları (`yt-dlp`) | Düşük *(başlangıç–bitiş sn)* |
| **`wrong_way`** | **2 klip** | YouTube sabit CCTV kanalları (`yt-dlp`) | Düşük *(başlangıç–bitiş sn)* |
| **`sudden_decel`** | **2 klip** | YouTube sabit CCTV kanalları (`yt-dlp`) | Düşük *(başlangıç–bitiş sn)* |

### Veri Kalitesi & Çakışma Kuralları
1. **İlk 6 Klibi İndir:** Yerelde yoksa önce `python development/scripts/download_dev_videos.py` çalıştırarak mevcut 6 klibi (`dev_01`–`dev_06`) indir *(referans içerikler: `dev_01` normal, `dev_02` collision ~18–23s, `dev_03` near_miss ~11–12s, `dev_04` wrong_way, `dev_05` ve `dev_06` sudden_decel + near_miss — kesin saniyeleri izleyerek doğrula)*.
2. **Çözünürlük ve Süre:** Sabit kamera (dashcam/hareketli kamera yasak), en az `512×512` ve `>= 15 sn`.
3. **Sıfır Çakışma Kontrolü:** YouTube'dan seçilen yeni URL'lerin `development/scripts/download_test25_videos.py` içindeki YouTube video ID'leriyle çakışmadığını **sadece URL ID karşılaştırmasıyla** doğrula (`data/test_25/` videolarını ve `test_25/ground_truth.csv` dosyasını **ASLA açma**!).
4. **2 Küçük CSV Oluştur (`data/dev/` altında, `.gitignore`'da izinli):**
   - **`data/dev/ground_truth.csv`** — `src/eval.py` (`TRUTH_COLUMNS`) ile birebir uyumlu 6 sütunlu şema:
     `video_name,video_labels,event_type,start_sec,end_sec,notes` *(normal videolar için `video_labels=normal`, `event_type=normal`, `start_sec` ve `end_sec` boş)*.
   - **`data/dev/sources.csv`** — Ekip arkadaşlarının aynı klipleri tekrar indirebilmesi için:
     `filename,category,source,url_or_id,notes`.
5. **Nicel Kalibrasyon:** `demo_dev.ipynb` içine `src/eval.py`'den `run_dataset_evaluation(..., dataset_tag="dev", outputs_root=PROJECT_ROOT / "outputs" / "dev_eval", render_videos=False)` (veya `load_ground_truth_csv` + `build_system_truth_df` + `evaluate_predictions`) çağrısı ekleyerek her kural/eşik değişimini doğrudan ~22 kliplik `data/dev/` üzerindeki **Precision / Recall / F1** ile ölç.

---

## 3. Adım 2 — 3 Yapısal Fizik Kuralı & Eşik Kalibrasyonu

Kodun **ilk kez DIP/CV gören bir öğrencinin 2 dakikada okuyup sunabileceği sadelikte** kalması şarttır (her yeni kural hedef **~15–25 satır**, tüm eşikler yalnızca `src/default.yaml` içinde):

1. **Çapraz-Sınıf Baskılama (`sudden_decel` vs `collision` / `near_miss`):**
   - *Yer:* `src/anomalies.py` → `detect_all_anomalies()` (`#L348` civarı).
   - *Mantık:* Bir araç zaten aynı zaman penceresinde (`±suppress_window_sec`, ör. `1.5–2.0s`) bir `collision` veya `near_miss` olayının `track_ids` listesindeyse (veya olay kutusuyla belirgin örtüşüyorsa), o aracın aynı andaki ayrı `sudden_decel` alarmını bastır *(kaza/ramak kala freni ayrı bir `sudden_decel` olayı değildir)*.
2. **Tek Araçlı Çarpışma (`single-vehicle collision`):**
   - *Yer:* `src/anomalies.py` + `src/local_dip.py` → `run_local_dip_checks()` (`#L70` civarı, mevcut tek-geçişli `specs` listesini yeniden kullan).
   - *Mantık:* Başka bir araca çarpmadan direğe/bariyere/kaldırıma vurup `in_roi` içinde aniden duran (`pre_speed` yüksek → `post_speed` çöküşü) tek bir araçta güçlü lokal `Farnebäck` + `Sobel` darbe patlaması (veya yüksek OSD şekil bozulması) varsa `collision` (`source="single_vehicle"`) üret.
3. **Kırmızı Işık / Toplu Yavaşlama Filtresi (Normal Kuyruk vs Acil Fren):**
   - *Yer:* `src/anomalies.py` → `detect_sudden_decel_events()` (`#L123` civarı).
   - *Mantık:* Önce `in_roi` şartını ekle (yol dışı/otopark araçları elensin); ardından aday fren anında aynı sahnede/yönde birden fazla başka araç (`>= min_group_decel_count`, ör. 2–3 araç) eşzamanlı yavaşlıyorsa bunu acil fren değil **normal kırmızı ışık / trafik kuyruğu yavaşlaması** sayıp ele.
4. **4-Sınıf `src/default.yaml` Kalibrasyonu:**
   - Genişletilmiş ~22 kliplik `data/dev/` üzerinde `wrong_way`, `sudden_decel`, `near_miss`, `collision` ve `blind_collision` eşiklerini dengeli Precision/Recall verecek şekilde ayarla (`dev`'de sıfır normal-video FP hedefle).

---

## 4. Adım 3 — Zorunlu Dokümantasyon Teslimatı (`05_v2_iyilestirmeler_ve_kurallar.md`)

Eklediğin 3 kuralı hem **takım arkadaşlarının sunumda savunabilmesi** hem de **diğer AI agent'ların** (özellikle Öğrenme Koçu'nun) hatasız öğretebilmesi için **`sunum_rehberi/05_v2_iyilestirmeler_ve_kurallar.md`** dosyasını şu 3 bölümle oluştur:

1. **Bölüm 1 — Neden v2 Yaptık? (Bilimsel Hikâye):** 6 kliplik ilk `dev` kör noktaları → ~22 kliplik `data/dev/` kurgusu ve `dev` üzerindeki v1 vs v2 nicel gelişim tablosu.
2. **Bölüm 2 — 3 Yeni Kuralın Sade Anlatımı (Takım Arkadaşları İçin):** Her bir kural için 4 sabit alt başlık:
   - *Hangi problemi çözer?* (günlük hayat benzetmesiyle)
   - *Nasıl çalışır?* (3 maddede sade mantık)
   - *Kodda nerede?* (tıklanabilir `src/anomalies.py#Lxx`, `src/local_dip.py#Lxx`, `src/default.yaml#Lxx` linkleri)
   - *Silsek ne bozulur & Hoca sorarsa 30 sn cevap?*
3. **Bölüm 3 — AI Agent'lar İçin Teknik Bağlam (Agent Brief):** Yeni `default.yaml` anahtarları, fonksiyon giriş/çıkışları, hangi satırlara dokunulmayacağı ve `04_ogrenme_kocu_agent.md` koçunun öğrenciye soracağı **+3 kısa savunma sorusu**.

> Ayrıca `sunum_rehberi/04_ogrenme_kocu_agent.md` içine bu yeni rehbere 1 satırlık referans ekle.

---

## 5. Teknik Sözleşme (Sıfır Çakışma & Kırmızı Çizgiler)

### A) Git Başlangıç Akışı
```powershell
git checkout main
git pull origin main
git checkout -b feat/<isim>/v2-improvement
```

### B) İzinli Dosyalar (Allowed Scope — Görev 3 ile 0 `.py`/`.ipynb` Çakışması!)
- `src/anomalies.py`
- `src/local_dip.py`
- `src/default.yaml`
- `demo_dev.ipynb` *(genişletilmiş `data/dev/` + `run_dataset_evaluation` / `evaluate_predictions` hücresi)*
- `data/dev/ground_truth.csv` *(YENİ)* ve `data/dev/sources.csv` *(YENİ)*
- `sunum_rehberi/05_v2_iyilestirmeler_ve_kurallar.md` *(YENİ)*
- `sunum_rehberi/04_ogrenme_kocu_agent.md` *(v2 kural referansı ekleme)*
- *(Merge sonrası veya ilk merge eden olarak)* `sunum_rehberi/01_kod_haritasi.md`, `02_algoritma_anlatimi.md`, `03_hoca_soru_cevap.md` içindeki kayan `#Lxx` satır linklerini güncelle.

### C) KİLİTLİ / DOKUNULMAYACAK Dosyalar (Red Lines)
- **Görev 3 alanı (DOKUNMA):** `src/baselines.py`, `src/eval.py`, `demo_test25.ipynb`, `BASELINE_TASK.md`.
- **Sabit çekirdek katmanlar (DOKUNMA):** `src/preprocess.py`, `src/detect_track.py`, `src/kinematics.py`, `src/roi.py`, `src/visualizer.py`, `development/` *(legacy arşiv)*.
- **KESİN VERİ SIZINTISI YASAĞI (Zero Data Leakage):** `data/test_25/` videolarını, `data/test_25/ground_truth.csv` dosyasını veya `outputs/evaluation/` içindeki eski `test_25` çıktılarını **ASLA açma, inceleme ve bunlara göre eşik ayarlama!** Tüm kalibrasyon yalnızca `data/dev/` üzerinde biter; PR `main`'e merge edildikten sonra **`@mur` tek seferlik final `demo_test25.ipynb` koşusunu** (v2 + 3 Baseline birlikte) alır.
- **Kod Sadeliği:** `argparse` CLI, disk CSV önbelleği veya yeni harici ML modeli ekleme; `# [...]` yönlendirici yorum etiketlerini koru.

---

## 6. Bitirme Kontrol Listesi (Definition of Done)

- [ ] `data/dev/` ~22 klibe genişletildi; `data/dev/ground_truth.csv` (6 sütun) ve `data/dev/sources.csv` oluşturuldu (`test_25` ile 0 URL çakışması).
- [ ] 3 yapısal fizik kuralı (`çapraz-sınıf baskılama`, `tek araçlı çarpışma`, `kırmızı ışık / toplu yavaşlama filtresi`) sade biçimde eklendi ve tüm eşikler `src/default.yaml`'da toplandı.
- [ ] `demo_dev.ipynb` üzerinden genişletilmiş `data/dev/` üzerinde `run_dataset_evaluation` (veya `evaluate_predictions`) çalıştırıldı; `py_compile` temiz ve `dev` F1 belirgin biçimde iyileşti.
- [ ] `sunum_rehberi/05_v2_iyilestirmeler_ve_kurallar.md` (3 bölüm tam) yazıldı ve `04_ogrenme_kocu_agent.md` + değişen `#Lxx` satır linkleri güncellendi (`0` kırık link).
- [ ] Commit öncesi `demo_dev.ipynb` için **Clear All Outputs** yapıldı; `outputs/`, `*.mp4`, `*.pt` commit'e alınmadı.
- [ ] `feat/<isim>/v2-improvement` branch'i pushlanıp `main`'e PR açıldı.
