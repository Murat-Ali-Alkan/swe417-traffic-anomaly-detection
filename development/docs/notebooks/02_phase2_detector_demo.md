# `02_phase2_detector_demo.ipynb` Görsel ve Giriş Seviyesi Rehberi

> **Anlatılan Notebook:** [`colab-notebooks/02_phase2_detector_demo.ipynb`](../../colab-notebooks/02_phase2_detector_demo.ipynb)  
> **Dayandığı Deney Raporu:** [`docs/phases/phase2-detect-track/benchmark-report.md`](../phases/phase2-detect-track/benchmark-report.md)  
> **Kapsam:** Yalnızca 6 geliştirme videosu (`data/dev/`) ve motorlu araçlar (`[2, 3, 5, 7]`).

---

## 1. Tek Cümlelik Benzetme: Bu Notebook Ne İşe Yarar?

`experiments/phase2a_detector_benchmark.py` (900 satırlık) scripti tüm 4 modeli saatlerce laboratuvarda ölçen **test cihazı** ise, `02_phase2_detector_demo.ipynb` o ölçümlerin sonucunu **4 vurucu fotoğrafla/grafikle gözle kanıtlayan ara sunum vitrinidir**.

İki büyük soruya doğrudan görsel cevap verir:
1. *"Katman 0 (`src/preprocess.py`) gerçekten `YOLO26 + ByteTrack`'in hız grafiğini düzeltiyor mu?"*
2. *"Neden varsayılan `yolo26s @ 640` veya `nms=False` yerine **`yolo26m @ 960 (iou=0.70)`** seçtik?"*

---

## 2. Notebook'un Akış Haritası (5 Hücrede Tam Hikâye)

```mermaid
flowchart LR
    H1["Hücre 1\nKurulum & Cihaz\n(CUDA FP16 / CPU)"] --> H2["Hücre 2 — Grafik 1\nHipotez Testi: dev_05_decel\nHam vs Katman 0 Hız Eğrisi"]
    H2 --> H3A["Hücre 3 — Grafik 2\nGece Testi (dev_06_dark)\nDefault vs Best Case"]
    H3A --> H3B["Hücre 3 — Grafik 3\nNear-Miss (dev_03_nearmiss)\nDefault vs Worst vs Best"]
    H3B --> H4["Hücre 4 — Grafik 4\n4 Dedektör Özet Bar Grafiği\n(benchmark-report.md)"]
    H4 --> H5["Hücre 5\nSunum PNG Listesi"]
```

---

## 3. Hücre Hücre Sadece Kritik Satırlar ve Görsel Kanıtlar

### Hücre 1 — Otomatik Cihaz Seçimi (`CUDA FP16` / `MPS` / `CPU`)
```python
if torch.cuda.is_available():
    CIHAZ, FP16_KULLAN = "cuda", True   # RTX 3050 Ti: 2x hız + yarı VRAM
else:
    CIHAZ, FP16_KULLAN = "cpu", False   # GPU olmayan ekip bilgisayarında sorunsuz çalışır
```
- **Ne yapar?** GPU varsa otomatik **FP16 (yarım hassasiyet)** açar, yoksa CPU'ya düşer; sınıf kapsamını yalnızca motorlu araçlarla (`[2, 3, 5, 7]`) sınırlar.

---

### Hücre 2 — Grafik 1: Katman 0'ın Gerçek `YOLO26s + ByteTrack` Hızına Etkisi
```python
# Aynı videoyu 1 kez Ham (481 kare), 1 kez Katman 0 (423 kare) ile koş
ham_kare, ham_sure, ham_izler = track_calistir(video_decel, on_isleme_acik=False)
temiz_kare, temiz_sure, temiz_izler = track_calistir(video_decel, on_isleme_acik=True)
# Aracın zikzak şiddeti: ardışık hız adımları arası ortalama mutlak sıçrama
ham_zikzak = float(np.mean(np.abs(np.diff(v_ham))))
```
- **Benzetme:** Hız göstergesi bozuk bir arabada düz yolda giderken ibre saniyede 10 kez `100 → 30 → 100` oynarsa yolcu sürekli "ani fren yaptık!" sanır. Ham videodaki donmuş kareler hız grafiğinde tam bu etkiyi yaratır!
- **Şaşırtıcı Bilimsel Bulgu:** Başta 1 karelik donmaların tracker ID'lerini bozacağını tahmin etmiştik; deney gösterdikçe gördük ki `ByteTrack` 1 karelik donmada ID'yi koruyor ama **asıl tehlike hız grafiğinde!**
- **Görsel Kanıt:**

![Grafik 1 — dev_05_decel Ham vs Preprocessed Hız Eğrisi](../phases/phase2-detect-track/assets/phase2_raw_vs_clean_speed.png)
*Kırmızı çizgi (Ham video): `7.4–8.0`, `9.0–9.5`, `10.5–11.0` ve `12.0–12.5 sn`'de dev **testere dişi zikzakları** (`ort. |Δv| = 86.5 px/s`). Yeşil çizgi (Katman 0 + gerçek `dt`): Hiçbir yumuşatma filtresi bile uygulamadan ortalama hız zikzağı **`55.8 px/s`'e (`-%35.5`)** düştü ve `%12` daha az kare işlendi!*

---

### Hücre 3 — Grafik 2 & Grafik 3: Gözle Dedektör Kıyaslaması (`Default` vs `Worst` vs `Best`)
```python
# 3 farklı ayar tek karede yan yana kıyaslanır:
r_def   = model_s.predict(kare, imgsz=640, conf=0.20, iou=0.70, ...)                     # Default
r_worst = model_m_e2e.predict(kare, imgsz=960, conf=0.20, nms=False, ...)                # Worst (NMS kapalı!)
r_best  = model_m_nms.predict(kare, imgsz=960, conf=0.20, iou=0.70, agnostic_nms=True)   # Best (Kazanan!)
```
- **Önemli kod detayı:** `model_m_nms` ve `model_m_e2e` için neden iki ayrı `YOLO` nesnesi açıldı? Çünkü Ultralytics'te `YOLO26` ilk çağrıda ya `one2many` (harici NMS) ya da `one2one` (`nms=False`) dalını seçip diğerini budar (`fuse`). İki ayrı nesne açarak iki modu tertemiz kıyaslıyoruz!

#### Görsel Kanıt A — Gece Stres Testi (`dev_06_dark.mp4`, Kare `#100`)
![Grafik 2 — Gece Stres Testi: Default vs Best Case](../phases/phase2-detect-track/assets/phase2_night_default_vs_best.png)
*Solda **Default (`yolo26s @ 640`)** yalnızca 2 kutu buluyor — üstelik biri **yanlış alarm** (ışıklı benzin istasyonu binasını `truck 0.38` sanmış!) ve yolda farlarıyla giden **3 gerçek arabayı tamamen kaçırmış**. Sağda **Best (`yolo26m @ 960`)** binaya kanmadan yoldaki **5 gerçek aracın tamamını (`+3 fazla`)** yakalıyor!*

#### Görsel Kanıt B — Yakınlaşma & NMS Testi (`dev_03_nearmiss.mp4`, Kare `#825`)
![Grafik 3 — Near-Miss: Default vs Worst Case (nms=False) vs Best Case](../phases/phase2-detect-track/assets/phase2_nms_default_worst_best.png)
*1) **Default (`yolo26s @ 640`):** Üst-ortadaki siyah aracı kaçırıyor (`7` araç). 2) **Worst Case (`nms=False`):** IoU bastırması olmadığı için aynı arabaların üstüne **6 sahte çift kutu** yığıyor (`12` kutu — ileride çarpışma alarmını bozar!). 3) **Best Case (`yolo26m @ 960, iou=0.70, agnostic`):** Üst-ortadaki aracı da dahil ederek **8 gerçek aracı 0 sahte çift kutuyla** yakalıyor!*

---

### Hücre 4 — Grafik 4: Aşama 2A Özet Slayt Grafiği
- `docs/phases/phase2-detect-track/benchmark-report.md` içindeki 4 konfigürasyonun 6 video toplamı özetini tek slaytlık 3 bar grafiğine döker:

![Grafik 4 — Faz 2A Dedektör Özeti](../phases/phase2-detect-track/assets/phase2_benchmark_summary.png)
*`yolo26m @ 960`: Gece araç tespiti `+%43.2`, motosiklet tespiti `2.77×` (`174 → 482`), en düşük sınıf titremesi (`%28.9`), gerçek zamanlı `34.3 FPS` ve 4 GB VRAM'in sadece `%4`'ü (`166 MB`).*

---

### Hücre 5 — Üretilen Sunum Görselleri Listesi
- `outputs/figures/phase2_*.png` dosyalarını listeler.

---

## 4. Hoca Bu Notebook'u Açıp Sorarsa: Hızlı Kopya Kâğıdı

| Hoca Neyi Sorabilir? | Hangi Hücre / Grafik? | 1 Cümlelik Net Cevap |
|---|---|---|
| **"Katman 0'ın gerçekten işe yaradığını nasıl kanıtlıyorsunuz?"** | **Hücre 2 (Grafik 1)** | `dev_05_decel`'de ham video vs. Katman 0 kıyaslamasında ortalama hız zikzağı `86.5 → 55.8 px/s` (**`-%35.5`**) düştü ve `%12` daha az kare işlendi. |
| **"Neden en hızlı olan `yolo26s @ 640` yerine `yolo26m @ 960` seçtiniz?"** | **Hücre 3 (Grafik 2) & Hücre 4** | `yolo26s @ 640` gece benzin istasyonunu kamyon sanıp yoldaki 3 gerçek arabayı kaçırıyordu; `yolo26m @ 960` sadece `166 MB` VRAM ile `34.3 FPS` (gerçek zamandan hızlı) çalışıp gece tespitini `+%43.2` artırdı. |
| **"`YOLO26` zaten NMS-free değil mi, neden `nms=False` kullanmadınız?"** | **Hücre 3 (Grafik 3)** | `nms=False` (`one2one`) dalında IoU bastırması olmadığı için aynı araç üzerinde 6'ya kadar sahte çift kutu patladı (`dev_03`'te `14 → 912`); `nms=None, iou=0.70` (+ `agnostic_nms=True`) hem temiz hem `ACCIDENT` makalesindeki `IoU=0.70` ile uyumlu. |
| **"`FP16` (half=True) doğruluğu bozmuyor mu?"** | **Hücre 1** | Hayır, yalnızca çıkarımda (*inference*) yarım hassasiyet kullanmak VRAM'i yarıya düşürüp RTX Tensor Core hızını artırır, doğruluk kaybı pratikte sıfırdır (CPU'da otomatik kapanır). |
