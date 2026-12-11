# Görev Devri (Work Order) — Görev 3: 3 Bağımsız Literatür Baseline Kıyaslaması

> **Hedef:** Dersin final şartı olan **"Literature Comparison: at least three baseline methods from existing literature"** maddesini %100 adil, bilimsel ve tek seferde çalıştırılabilir biçimde tamamlamak.  
> **Durum:** `OPEN` *(Takım üyesi B — Görev 2'yi yapandan farklı kişi — ve AI agent'ı için hazır devir dokümanı; `main`'e merge edilince silinebilir.)*

---

## 0. AI Agent İçin Hazır Başlatma Cümlesi & Paralel Çalışma Notu

> **Ön Koşul:** Bu göreve geçmeden önce **Görev 1** (`sunum_rehberi/04_ogrenme_kocu_agent.md`) üzerinden `src/` akışını kısaca tanımış olman önerilir.

Kendi AI agent'ına şu cümleyle başla:
> `"AGENTS.md ve BASELINE_TASK.md dosyalarını oku. Ben Görev 3'ü (3 literatür baseline kıyaslaması) üstlendim. Sadece izinli dosya sınırında kalarak ve data/test_25/'te eşik kurcalamadan adım adım ilerleyelim."`

> **Görev 2 ile Paralel Çalışma (Sıfır Çakışma):** Başka bir takım arkadaşın paralel dalda (`V2_IMPROVEMENT_TASK.md`) bizim sistemimizin **v2 iyileştirmesini** yapıyor. Senin dokunduğun `.py`/`.ipynb` dosyaları (`src/baselines.py`, `src/eval.py`, `demo_test25.ipynb`) Görev 2 ile **hiç çakışmaz**. 3 baseline'ı bağımsız olarak geliştir, `data/dev/` üzerinde doğrula ve kendi skorlarını (`system_truth_b1/b2/b3.csv` + Tablo 1/2 şeması) hazırla. Görev 2 ve Görev 3 `main`'e merge edildiğinde, finalde tek koşuyla **v2 Bizim Sistem + 3 Baseline** yan yana birleştirilecektir!

---

## 1. Ekip İçin Kısa Özet (Ne Yapacağız ve Neden?)

- Literatürde bizim 4 anomalimizin tamamını (`collision`, `near_miss`, `sudden_decel`, `wrong_way`) tek başına içeren açık bir CCTV veri seti yoktur; ayrıca farklı veri setlerinden alınmış F1 skorlarını yan yana koymak bilimsel olarak hatalıdır.
- Bunun yerine literatürden **bizim özel yöntemlerimizle (Savitzky-Golay, `bl/s`, LOTO, Farnebäck, Sobel, OSD) hiç çakışmayan, 3 tamamen farklı akademik ekolden** 3 basit baseline yöntemi kodlayıp kendi **25 videoluk `data/test_25/`** setimizde **aynı `ground_truth.csv`** üzerinde bizim sistemle yarıştıracağız:

| # | Baseline Yöntemi | Akademik Kaynak | Ekol / Paradigma | Ne Yapar? (Sade Özet) |
|---|---|---|---|---|
| **1** | **MOG2 + Blob Hareketi** | Zivkovic *(ICPR 2004)* | Saf Klasik DIP *(YOLO'suz)* | `cv2.createBackgroundSubtractorMOG2()` ile ön-plan lekelerini (blob) çıkarır; ani alan/hareket sıçramalarını genel anomali (`anomaly`) olarak işaretler. |
| **2** | **Isolation Forest** | Liu et al. *(IEEE ICDM 2008)* | Gözetimsiz ML *(Kural yok)* | Ham araç izlerinden basit 4 özellik (`ort_hız_px`, `max_hız_düşüşü_px`, `genel_yön_kosinüsü`, `ort_kutu_alanı`) çıkarıp `sklearn.ensemble.IsolationForest` ile aykırı araçları genel anomali (`anomaly`) olarak işaretler. |
| **3** | **Basit YOLO + IoU & Ham Hız** | Ijjina et al. *(IEEE 2019 tarzı)* | Ham Dedektör + Basit Kural *(4 sınıf)* | Savitzky-Golay, `bl/s` ölçekleme, LOTO ve lokal DIP **olmadan** düz kurallarla 4 sınıf üretir: `IoU >= 0.15 → collision`, yakın mesafe (`px`) → `near_miss`, ham piksel hız düşüşü → `sudden_decel`, videonun tek genel yönüne terslik → `wrong_way`. |

> **Neden bu 3'ü?** Hoca *"Neden klasik arka plan çıkarımı yetmedi?"* derse **Baseline 1**, *"Neden kural yerine gözetimsiz ML kullanmadınız?"* derse **Baseline 2**, *"Hazır YOLO'yu düz IoU/hız kurallarıyla kullansanız yetmez miydi?"* derse **Baseline 3** cevabı verir — böylece **"Original Implementation"** şartı da rakamlarla kanıtlanır.

---

## 2. Teknik Sözleşme (Ekip & AI Agent'lar İçin Kurallar)

### A) Git Başlangıç Akışı
1. Güncel `main` branch'ini çekin:
   ```powershell
   git checkout main
   git pull origin main
   ```
2. Kendi görev branch'inizi açın (ör. `feat/cey/baselines` veya `feat/sud/baselines`):
   ```powershell
   git checkout -b feat/<isim>/baselines
   ```

### B) Dokunulabilecek Dosyalar (Allowed Scope)
- **YENİ — `src/baselines.py`** *(hedef ~150–200 satır, ders-seviyesinde sade, sıfır CLI `argparse`, sıfır disk CSV önbelleği)*:
  - `run_mog2_baseline(video_path)` → `list[dict]` (`event_type="anomaly"`, `start_sec`, `peak_sec`, `end_sec`)
  - `run_isolation_forest_baseline(tracks_df)` → `list[dict]` (`event_type="anomaly"`, `start_sec`, `peak_sec`, `end_sec`)
  - `run_simple_yolo_iou_baseline(tracks_df)` → `list[dict]` (4 sınıf: `collision`, `near_miss`, `sudden_decel`, `wrong_way`)
  - `evaluate_all_baselines(...)` + kıyaslama tablosu/grafiği üreticisi
- **GÜNCELLE — `src/eval.py`**:
  - `run_dataset_evaluation(..., include_baselines=False)` içine hafif bir kanca ekleyin: `include_baselines=True` olduğunda her videoda **`YOLO26m + ByteTrack` RAM'de yalnızca 1 kez** çalışsın ve oluşan ham `tracks_df` aynı geçişte hem Bizim Sisteme hem `Isolation Forest` + `Basit YOLO+IoU`'ya verilsin (`MOG2` ham kareleri kendi okur).
  - Mevcut `_match_events(gt_l, pr_l, tol_sec, same_class=...)` fonksiyonunu yeniden kullanın:
    - `same_class=False` → **Tablo 1** (4 yöntem ortak yarışı)
    - `same_class=True` → **Tablo 2** (4 sınıfta `Basit YOLO+IoU` vs Bizim Sistem)
- **GÜNCELLE — `demo_test25.ipynb`**:
  - **Adım 3**'e `BASELINE_KIYASLA = True` seçeneği ekleyin.
  - **Adım 5 (Anlık Baseline Kıyaslama Panosu — 1 sn)** ekleyin: `outputs/evaluation/` altındaki kayıtlı `baseline_comparison.md`, Tablo 1, Tablo 2 ve `baseline_comparison_chart.png` dosyasını yeniden model koşturmadan anında göstersin.
- **GÜNCELLE — Sunum Rehberleri & README**:
  - `sunum_rehberi/01_kod_haritasi.md`: `src/baselines.py` için tıklanabilir `#Lxx` satır linkleri + `# [BASELINE: ...]` işaretçileri.
  - `sunum_rehberi/03_hoca_soru_cevap.md`: **Soru 16** (*"Hangi 3 literatür baseline'ıyla nasıl kıyasladınız?"*).
  - `README.md`: `src/` ağacına `baselines.py` satırı.

### C) KİLİTLİ / DOKUNULMAYACAK Dosyalar (Red Lines)
- **Görev 2 ve kilitli çekirdek dosyalar (DEĞİŞTİRMEYİN):** `V2_IMPROVEMENT_TASK.md`, `src/default.yaml`, `src/preprocess.py`, `src/detect_track.py`, `src/kinematics.py`, `src/roi.py`, `src/local_dip.py`, `src/anomalies.py`, `src/visualizer.py`, `demo_dev.ipynb`, `data/dev/ground_truth.csv`, `data/dev/sources.csv`, `sunum_rehberi/05_v2_iyilestirmeler_ve_kurallar.md`, `development/` *(legacy arşiv)*.
- **Veri Sızıntısı Yasağı (Zero Data Leakage):** Geliştirme ve kod doğrulama boyunca `data/test_25/` ve `data/test_25/ground_truth.csv` dosyalarına **bakarak eşik ayarı YAPMAYIN**. Kodun hatasız çalıştığını yalnızca **`data/dev/`** veya sentetik birim testiyle doğrulayın; `data/test_25/` yalnızca final değerlendirme koşusunda tek sefer çalıştırılır.
- **Kod Sadeliği:** `src/baselines.py` içine `argparse` CLI, ara track CSV önbelleği veya karmaşık sınıf hiyerarşisi eklemeyin; ilk kez DIP/CV gören bir öğrencinin 2 dakikada okuyup sunabileceği sadelikte yazın.

---

## 3. Beklenen Çıktılar (`outputs/evaluation/` — `.gitignore`'da)

1. **`baseline_table1_common.csv` (Tablo 1 — 4 Yöntem Ortak Yarışı):**
   - Sütunlar: `method`, `paradigm`, `video_dr`, `video_precision`, `video_f1`, `video_far`, `event_f1_any_class`, `avg_fps`
   - Satırlar: `MOG2 + Blob (Zivkovic 2004)`, `Isolation Forest (Liu 2008)`, `Simple YOLO+IoU (Ijjina 2019)`, `Proposed System (Ours)`
2. **`baseline_table2_multiclass.csv` (Tablo 2 — 4 Sınıf Yarışı):**
   - `Simple YOLO+IoU` vs `Proposed System` için `collision`, `near_miss`, `sudden_decel`, `wrong_way` F1 + `Micro F1` + `Macro F1`.
3. **`baseline_comparison.md`** — Rapora doğrudan kopyalanabilecek temiz Markdown özet tablosu.
4. **`baseline_comparison_chart.png`** — 4 yöntemi yan yana kıyaslayan yüksek çözünürlüklü `matplotlib` çubuk grafiği (`Video DR`, `Video FAR`, `Zaman-Eşleşmeli Anomali F1`).

---

## 4. Bitirme Kontrol Listesi (Definition of Done)

- [ ] `src/baselines.py` yazıldı (~150–200 satır, `py_compile` temiz, `# [BASELINE: ...]` işaretçileri eklendi).
- [ ] `src/eval.py` ve `demo_test25.ipynb` (Adım 3 + Adım 5) tek YOLO geçişiyle çalışacak şekilde entegre edildi.
- [ ] Yalnızca `data/dev/` ve sentetik birim testiyle tüm 3 baseline + Tablo 1 + Tablo 2 + PNG grafik hatasız doğrulandı (`data/test_25/` üzerinde eşik kurcalanmadı).
- [ ] `sunum_rehberi/01_kod_haritasi.md`, `03_hoca_soru_cevap.md` (Soru 16) ve `README.md` güncellendi (`0` kırık link).
- [ ] Commit öncesi `demo_test25.ipynb` için **Clear All Outputs** yapıldı; `outputs/`, `*.mp4`, `*.pt` commit'e alınmadı.
- [ ] Kendi branch'iniz (`feat/<isim>/baselines`) pushlanıp `main`'e PR açıldı.
