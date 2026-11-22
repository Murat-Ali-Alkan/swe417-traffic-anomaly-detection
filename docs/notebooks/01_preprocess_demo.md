# `01_preprocess_demo.ipynb` Görsel ve Giriş Seviyesi Rehberi

> **Anlatılan Notebook:** [`colab-notebooks/01_preprocess_demo.ipynb`](../../colab-notebooks/01_preprocess_demo.ipynb)  
> **İlgili Final Kod:** [`src/preprocess.py`](../../src/preprocess.py) *(detaylı kod rehberi: [`code-walkthrough.md`](../phases/phase1-preprocess/code-walkthrough.md))*  
> **Kapsam:** Yalnızca 6 geliştirme videosu (`data/dev/`) — `data/test_25/` mühürlüdür.

---

## 1. Tek Cümlelik Benzetme: Bu Notebook Ne İşe Yarar?

`src/preprocess.py` bizim **motorumuz** ise, `01_preprocess_demo.ipynb` o motorun **cam kapaklı test vitrinidir**.

Karmaşık terminal çıktıları yerine, 6 geliştirme videosu üzerinde Katman 0'ın gerçekten ne yaptığını **3 gözle görülür grafikle** hem kendimize hem de ara sunumda hocaya kanıtlar.

---

## 2. Notebook'un Akış Haritası (6 Hücrede Tam Hikâye)

```mermaid
flowchart LR
    H1["Hücre 1\nKurulum & Ayarlar\n(default.yaml + preprocess.py)"] --> H2["Hücre 2\n6 Video Sağlık Tablosu\n(inspect_video)"]
    H2 --> H3["Hücre 3 — Grafik 1\nEşik Kalibrasyonu\n(0.50 vs 0.02)"]
    H3 --> H4["Hücre 4 — Grafik 2\nDonmuş vs Hareketli\n(cv2.absdiff Haritası)"]
    H4 --> H5["Hücre 5 — Grafik 3\nGerçek Zaman Adımı\n(iter_clean_frames & dt)"]
    H5 --> H6["Hücre 6\nSunum PNG Listesi\n(outputs/figures/)"]
```

---

## 3. Hücre Hücre Sadece Kritik Satırlar ve Görsel Kanıtlar

### Hücre 1 — Proje Kökünü Bul ve `src/preprocess.py`'yi Çağır
```python
from src.preprocess import _to_diff_gray, inspect_video, iter_clean_frames, load_preprocess_config
AYARLAR = load_preprocess_config(PROJE_KOKU / "configs" / "default.yaml")
```
- **Ne yapar?** Notebook'un içinde sıfırdan algoritma yazmaz; doğrudan gerçek `src/preprocess.py` dosyamızı ve `configs/default.yaml` ayarlarımızı (`0.02`, `320 px`) çağırır.
- **Neden önemli?** Demo ile gerçek sistemin **birebir aynı kodu** kullandığını garanti eder.

---

### Hücre 2 — 6 `dev` Videosunun Genel Sağlık Tablosu
```python
for video_yolu in dev_videolari:
    rapor = inspect_video(video_yolu, config=AYARLAR, check_duplicates=True)
```
- **Ne yapar?** `data/dev/` içindeki 6 videonun çözünürlük, süre, FPS ve donmuş kare oranını okunaklı bir Pandas tablosu olarak basar.
- **Neye dikkat etmelisin?** `dev_05_decel.mp4` satırında **`min_diff = 0.0000`** ve **`58` donmuş kare (`%12.06`)** görünürken, diğer 5 videoda temiz karelerin **`%98.5+`** kısmı korunur.

---

### Hücre 3 — Grafik 1: Neden `0.50` Değil de `0.02`?
```python
fark = cv2.absdiff(simdiki_gri, onceki_gri).mean()
donmus_maske = seri < 0.02  # Turuncu noktalar = yakalanan gerçek donmuş kareler
```
- **Benzetme:** Boyu `1.90 m` altındaki herkesi "çocuk" sayan bir kapı görevlisi (`0.50` eşiği) yetişkinlerin çoğunu da yanlışlıkla içeri almaz. Sınırı gerçek çocuk boyuna (`0.02`) çektiğinde sadece gerçekten hedeflediğin grubu ayırırsın.
- **Görsel Kanıt:**

![Grafik 1 — Eşik Kalibrasyonu: 0.50 vs 0.02](../phases/phase1-preprocess/assets/phase1_threshold_calibration.png)
*Sol (`dev_05_decel`): Yeşil `0.02` çizgisi yalnızca `0`'a yapışan **turuncu donmuş kare diplerini** yakalar. Sağ (`dev_06_dark` gece): Kırmızı `0.50` çizgisinin altındaki açık kırmızı gölgeli alan, eski eşiğin gece arabalarının **`%85.6`'sını nasıl yanlışlıkla sildiğini** tek bakışta gösterir.*

---

### Hücre 4 — Grafik 2: Bilgisayar Donmuş Kareyi Gözle Nasıl Ayırıyor?
```python
fark_haritasi = cv2.absdiff(g2, g1)  # İki gri fotoğrafı piksel piksel çıkar
```
- **Ne yapar?** `dev_05_decel.mp4` içinden otomatik olarak 1 **donmuş kare çifti** (`Kare #0 vs #1`) ve 1 **temiz hareketli çift** (`Kare #91 vs #92`) seçip yan yana 2×3 ızgarada gösterir.
- **Görsel Kanıt:**

![Grafik 2 — Donmuş Kare vs Hareketli Araba Fark Haritası](../phases/phase1-preprocess/assets/phase1_absdiff_frozen_vs_motion.png)
*Üst satırda kamera aynı görüntüyü tekrarladığı için fark haritası **simsiyah** (`mean_diff = 0.0135`); alt satırda ise sabit yol siyah kalırken **yalnızca hareket eden siyah SUV parlak turuncu silüet** olarak belirir (`mean_diff = 0.3061`).*

---

### Hücre 5 — Grafik 3: Kare Atlayınca Zaman (`dt`) Nasıl Korunuyor?
```python
for kare_idx, saniye, dt, kare in iter_clean_frames(ornek_video, duplicate_diff_thresh=0.02):
    ...
assert gorulen_boyutlar == {(ozet["height"], ozet["width"], 3)}  # 1080x1920x3 bozulmadı!
```
- **Ne yapar?** Gerçek `iter_clean_frames` generator'ını çalıştırır; çıktı karenin `1080×1920×3` orijinal çözünürlüğünün bozulmadığını `assert` ile test eder ve `dt` basamak grafiğini çizer.
- **Görsel Kanıt:**

![Grafik 3 — Gerçek Zaman Adımı dt Koruması](../phases/phase1-preprocess/assets/phase1_clean_frames_dt.png)
*`30 FPS` videoda normal akış **`0.0333 sn`** (yeşil çizgi); 1 donmuş kare atlanan her noktada `dt` otomatik **`0.0667 sn` (`2/FPS`, turuncu çizgi)** olur — böylece ileride aracın hızı (`yol / dt`) 2 katına fırlamış görünmez.*

---

### Hücre 6 — Üretilen Sunum Görselleri Listesi
- `outputs/figures/phase1_*.png` altına kaydedilen 3 sunum dosyasının adlarını ve boyutlarını yazdırır.

---

## 4. Hoca Bu Notebook'u Açıp Sorarsa: Hızlı Kopya Kâğıdı

| Hoca Neyi Sorabilir? | Hangi Hücreye Bakacaksın? | 1 Cümlelik Net Cevap |
|---|---|---|
| **"Donmuş kare gerçekten var mıydı, yoksa teorik mi?"** | **Hücre 2 & Hücre 4** | `dev_05_decel.mp4` içinde her 3 karede 1 tekrarlı toplam **58 gerçek donmuş kare (`%12.06`)** tespit ettik; Grafik 2 üst satırda fark haritası simsiyah. |
| **"0.02 eşiğini neye göre seçtiniz?"** | **Hücre 3 (Grafik 1)** | İlk `0.50` eşiği sabit CCTV'de gece videosunun `%85.6`'sını yanlışlıkla buduyordu; `data/dev/` fark dağılımıyla `0.02` kalibre edilerek `%98.5+` koruma sağlandı. |
| **"Aradan kare silince hız hesabı bozulmuyor mu?"** | **Hücre 5 (Grafik 3)** | Bozulmuyor; `iter_clean_frames` her donmuş kare atladığında `dt`'yi otomatik `2/FPS` (`0.0667 sn`) vererek gerçek fiziksel hızı koruyor. |
| **"Bunu test setinde mi denediniz?"** | **Hücre 1–2** | Hayır, Data Leakage yasağı gereği bu defter yalnızca 6 `dev` videosunu okur; `data/test_25/` mühürlüdür. |
