# SWE 417 — Project-9: Katman 0 (`src/preprocess.py`) Tasarım ve Gerekçe Dokümanı

> **İlgili Modüller:** `Proje/Codes/configs/default.yaml` (`preprocess:` bloğu) ve `Proje/Codes/src/preprocess.py`  
> **Mimari Konumu:** Katman 0 — Veri Hijyeni (Ham `.mp4` dosyaları ile `YOLO26 + Tracker` arasındaki giriş kapısı)  
> **Birincil Literatür Kaynağı:** L. Picek, M. Čermák, M. Hanzl, V. Čermák, *"ACCIDENT: A Benchmark Dataset for Vehicle Accident Detection from Traffic Surveillance Videos"*, CVPR Workshop (IEEE/CVF), ss. 685–694 (`Proje/Project-related-docs/ACCIDENT-DATASEt.pdf`)  
> **Diğer Referanslar:** `Projeler_ 2026-2027.pdf`, `docs/tools-and-reasons.md` & `docs/roadmap.md`

---

## 1. Literatür Dayanakları (Birebir Alıntılar — `ACCIDENT-DATASEt.pdf`)

Katman 0 tasarımının ham çıkış noktası, `ACCIDENT-DATASEt.pdf` makalesindeki gerçek CCTV veri seti ön-işleme ve hareket analizi bulgularıdır. Akademik doğruluk açısından **makalede doğrudan yer alan ifadeler** ile **bizim Project-9 için ürettiğimiz mühendislik çıkarımları** aşağıda açıkça ayrılmıştır.

### Alıntı 1 — Kodlama Hatası Kaynaklı Tekrarlı/Donmuş Karelerin Temizlenmesi (`Frame deduplication`)
- **Konum:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 3** *(bildiri sayfa 687)*, **Bölüm 3.1 (`Data Preprocessing and Annotation`)**, **Sağ Sütun, Satır 9–13**
- **Birebir Alıntı:**
  > *"Frame deduplication: duplicate or near-duplicate frames introduced by encoding glitches were pruned using an ffmpeg-based filter (static-frame removal/scene-change thresholding), without reordering frames. This step shortens some segments but preserves native FPS/resolution."*
- **Bu alıntıdan ne alıyoruz, neyi kendi projemize uyarlıyoruz?**
  - **Makaleden gelen olgu:** Gerçek CCTV/trafik kayıtlarında kodlama hataları (*encoding glitches*) yüzünden **birebir tekrarlı veya neredeyse özdeş (*duplicate or near-duplicate*) kareler** oluşur ve bunların kare sırasını bozmadan eşikleme tabanlı bir statik-kare filtresiyle ayıklanması gerekir.
  - **Bizim Project-9 uyarlamamız (`ffmpeg` yerine çalışma zamanı `cv2.absdiff` + `dt`):** Makale bu temizliği çevrimdışı `ffmpeg` filtresiyle yaparak *"This step shortens some segments"* (bazı klipleri kısalttığını) belirtmektedir. Bizim projemizde ise **ders şartı gereği kliplerin `≥ 15 sn` kalması** ve **`docs/dataset/test_25_ground_truth.md` içindeki manuel saniye damgalarının kaymaması** zorunludur. Bu yüzden orijinal `.mp4` dosyalarını kısaltmak yerine, `src/preprocess.py` içinde **çalışma zamanında (*runtime*) `cv2.absdiff`** ile donmuş kareleri atlayıp orijinal `frame_idx` ve `timestamp_sec` değerlerini koruyoruz.

### Alıntı 2 — CCTV Görüntü Kalitesi, Sıkıştırma Bozulmaları ve Kare Atlamaları (`Screening`)
- **Konum A:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 1** *(bildiri sayfa 685)*, **Bölüm 1 (`Introduction`)**, **Sağ Sütun, Satır 11–15**
  > *"This perspective introduces distinct challenges: videos are often of low resolution, affected by compression artifacts, occlusions, and poor lighting, and lack ego-motion cues that simplify accident detection in dashcam videos [41]."*
- **Konum B:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 3** *(bildiri sayfa 687)*, **Bölüm 3.1 (`Data Preprocessing and Annotation` — `Screening`)**, **Sol Sütun, Bölüm 3.1 altındaki 2–7. satırlar** *(Dipnot 2'nin hemen üstündeki son 6 satır)*
  > *"Screening: Only fixed-view clips showing single- and multi-vehicle collisions were selected (incidents involving pedestrians, cyclists, or animals were excluded for ethical reasons). Heavily edited videos (replays, overlays) and footage with severe compression artifacts, blur, or frame-skips were removed."*
- **Project-9 gerekçesi:** Sabit CCTV videoları düşük çözünürlük, sıkıştırma artıkları (*compression artifacts*) ve kare atlamaları içerir. Bu nedenle:
  1. `inspect_video()` ile tüm videoların çözünürlük, süre ve FPS bütünlüğü ilk fazda denetlenir.
  2. `iter_clean_frames()` içinde sıkıştırma blok gürültüsünün (H.264/MPEG) kare farkı hesabını yanıltmaması için fark ölçümü `320 px` genişliğe küçültülmüş gri görüntüde yapılır (*bizim mühendislik kararımız*).

### Alıntı 3 — Ardışık Kareler Arası Yoğun Optical Flow (`Farnebäck`) Hesabı
- **Konum:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 6** *(bildiri sayfa 690)*, **Bölüm 6.1 (`Temporal Localization` — `Optical Flow`)**, **Sağ Sütun, Satır 25–33**
- **Birebir Alıntı:**
  > *"Optical Flow. Impact events can be interpreted as sudden changes in the scene's motion field, i.e., relative velocities spike at contact, and debris or vehicle rebound introduces transient motion bursts, making flow a complementary, class-agnostic cue. To capture this, we compute dense optical flow [17] (using OpenCV [19]) between consecutive frames and summarize each frame by a scalar motion series $M_t = \frac{1}{HW}\sum_{x,y} \|\mathbf{u}_t(x,y)\|_2$, where $\mathbf{u}_t$ is the 2D flow field and $H \times W$ the frame size."*
- **Project-9 gerekçesi:** Ardışık iki kare arasında yoğun optical flow (`Farnebäck [17]`) hesaplandığında, tekrarlı/donmuş bir kare $\mathbf{u}_t \approx \mathbf{0}$ (sahte sıfır çukuru) ve hemen sonraki geçerli karede çift adımlı yapay hareket sıçraması üretir *(bizim kinematik/sinyal çıkarımımız)*. Katman 0'ın tekrarlı kareleri ayıklaması, Faz 6'daki lokal Farnebäck Optical Flow sinyalini bu yapay sıçramalardan korur.

### Alıntı 4 — Kare İndeksinin FPS ile Saniyeye Dönüştürülmesi
- **Konum:** `ACCIDENT-DATASEt.pdf` — **PDF Sayfa 5** *(bildiri sayfa 689)*, **Bölüm 5.1 (`Temporal Localization of an Accident`)**, **Sol Sütun, Dipnot 3**
- **Birebir Alıntı:**
  > *"GT is averaged over multiple annotators in seconds. If a method outputs a frame index $\hat{f}_i$, we convert to time via $\hat{t}_i = \hat{f}_i / \text{fps}_i$."*
- **Project-9 gerekçesi:** Farklı FPS değerlerine sahip CCTV videolarında (`data/test_25/` setimizde `10.0`, `12.5`, `15.0`, `20.0`, `25.0`, `30.0 fps` olmak üzere 6 farklı FPS mevcuttur) kare numarası yerine saniye cinsinden zaman damgası (`timestamp_sec = frame_idx / fps`) ve gerçek zaman adımı `dt` kullanmak zorunludur.

---

## 2. Project-9 İçin Mühendislik Çıkarımlarımız (Neden Bu Tasarımı Seçtik?)

`ACCIDENT` makalesi yalnızca **çarpışma** tespiti üzerine kuruludur; bizim projemiz (`Project-9`) buna ek olarak **ani yavaşlama (`sudden_decel`)**, **ters yön (`wrong_way`)** ve **kıl payı atlatma (`near_miss`)** anomalilerini de kinematik türevlerle (hız ve ivme) tespit eder. Aşağıdaki 4 gerekçe, Alıntı 1–4'teki CCTV özelliklerinden kendi projemiz için çıkardığımız doğrudan mühendislik sonuçlarıdır:

### 2.1. Donmuş Karelerin Kinematik Türev (`sudden_decel`) Üzerindeki Etkisi *(Kendi Çıkarımımız)*
- `30 FPS` bir videoda sabit hızla (`10 px/kare` → `300 px/s`) ilerleyen bir araç düşünelim.
- Kodlama hatası nedeniyle 1 kare donduğunda (Alıntı 1), ardışık iki karede aracın konumu aynı kalır (`Δx = 0 px`).
- Ham kare farkıyla hesaplanan hız bir anda **`300 px/s → 0 px/s`** düşer; 2. türev olan boylamasına ivme ($a_{\parallel}$) çok büyük negatif bir sıçrama üretir.
- Sonuç olarak **Faz 5 (`sudden_decel`)**, her kamera donmasında sahnedeki normal akan tüm araçlar için **toplu sahte ani fren alarmı** üretme riski taşır.

### 2.2. Neden Sadece Kare Atlamak Yetmez — Gerçek Zaman Adımı (`dt`) Zorunluluğu *(Kendi Çıkarımımız)*
- Donmuş bir kare atlandıktan sonra kalan karelerde sabit $\Delta t = 1/\text{FPS}$ varsayılırsa, bu kez araç tek adımda `2 karelik` yol (`20 px`) almış görünür ve hız `20 / (1/30) = 600 px/s` (gerçeğin **2 katı**) olarak hesaplanır.
- **`iter_clean_frames()`**, her geçerli kare için `dt = timestamp_sec - prev_timestamp_sec` gerçek zaman farkını üretir. Bir kare atlandığında `dt = 2/FPS` olduğundan $v = \Delta x / \Delta t = 20 / (2/30) = 300\text{ px/s}$ olarak **gerçek fiziksel hız korunur**.

### 2.3. Ders Teknik Şartları ve Merkezi Konfigürasyon (`Projeler_ 2026-2027.pdf` + Yazılım Mühendisliği)
- Ders proje dokümanı (`Projeler_ 2026-2027.pdf`, PDF sayfa 6, `Project-9`) test seti için **minimum `512×512` çözünürlük** ve **minimum `15 sn` süre** şartı koyar.
- `inspect_video()` ve CLI komutu, hem `data/dev/` hem `data/test_25/` klasörlerini tek seferde bu şartlara ve donmuş kare oranına göre denetler; eşikler Python koduna gömülmek yerine **`configs/default.yaml`** içinde tutulur.

### 2.4. Bellek (RAM) Güvenliği İçin Generator (`yield`) Mimarisi *(Kendi Çıkarımımız)*
- `1920×1080` RGB bir kare ~`6 MB` yer kaplar; `60 sn @ 30 fps` (`test_04`) tek bir videonun tüm karelerini bellekte liste olarak tutmak **`~10.8 GB RAM`** gerektirir.
- `iter_clean_frames()` bir Python generator'ı (`yield`) olarak çalışır; bellekte aynı anda yalnızca **1 aktif kare + 1 küçültülmüş gri referans kare** (`< 10 MB RAM`) tutulur.

---

## 3. Bileşen Bileşen Tasarım

```mermaid
flowchart LR
    A["Ham CCTV Video (.mp4)"] --> B["inspect_video()\nÇözünürlük, Süre, FPS,\nDonmuş Kare Oranı"]
    A --> C["iter_clean_frames()\nGri + 320px Küçültme"]
    C --> D{"cv2.absdiff Ort. Fark\n< duplicate_diff_thresh?"}
    D -- "Evet (Donmuş Kare)" --> E["Kareyi Atla\n(prev_timestamp korunur)"]
    D -- "Hayır (Geçerli Kare)" --> F["dt = t - prev_t\nyield (frame_idx, t, dt, frame)"]
    F --> G["Faz 2+: YOLO26 + Tracker\n& Kinematik Motoru"]
```

### 3.1. `configs/default.yaml` — `preprocess:` Bloğu

```yaml
preprocess:
  min_width: 512               # Ders şartı: minimum yatay çözünürlük (px)
  min_height: 512              # Ders şartı: minimum dikey çözünürlük (px)
  min_duration_sec: 15.0       # Ders şartı: minimum video süresi (saniye)
  duplicate_diff_thresh: 0.02  # Ardışık gri kareler arası ortalama mutlak fark eşiği (0–255; data/dev kalibrasyonu)
  diff_resize_width: 320       # Fark hesabını hızlandıran ve sıkıştırma gürültüsünü azaltan genişlik
```

- **Neden `diff_resize_width: 320`?** `1920×1080` (~2M piksel) yerine `320×180` (~57K piksel) üzerinde fark almak **~35× daha hızlıdır** ve Alıntı 2'de belirtilen H.264/MPEG sıkıştırma gürültüsünü yumuşatarak donmuş kare ayrımını kararlı kılar.
- **Neden `duplicate_diff_thresh: 0.02`?** Geniş açılı sabit CCTV kameralarında sahnenin %90–%98'i hareketsiz arka plandan oluştuğu için `0.5` gibi yüksek bir başlangıç eşiği özellikle uzak açılı ve gece/düşük kontrastlı (`dev_06_dark`) sahnelerde normal hareketli kareleri aşırı budamaktadır. Yalnızca `data/dev/` ham ardışık kare farkı dağılımı üzerinden yapılan kalibrasyonda, gerçek donmuş/tekrarlı karelerin `0.000–0.020` aralığında kümelendiği ve `0.02` eşiğinin gerçek donmuş kareleri (ör. `dev_05_decel` içinde `%12.1`) temizlerken normal ve gece hareketli karelerin **`%98.5+`** kısmını koruduğu doğrulanmıştır.

### 3.2. `inspect_video()` — Video Metadata & Kalite Denetçisi
- **Çıktılar:** `width`, `height`, `fps`, `frames`, `duration_sec`, `size_mb`, `meets_spec` ve (`check_duplicates=True` ise) `valid_frames`, `duplicate_frames`, `duplicate_ratio_pct`, `min_diff`, `p5_diff`, `median_diff`, `max_diff`.
- **Akış davranışı:** Şart sağlanmazsa çökmez, `[UYARI]` üretir *(ör. `test_15_collision.mp4` 14.4 sn olduğu için uyarılır ama pipeline akışı kesilmez)*.

### 3.3. `iter_clean_frames()` — Donmuş Kare Filtresi & Zaman Adımı Üreticisi
- **Fark metriği:**
  $$\bar{d}_t = \frac{1}{W' \cdot H'} \sum_{x,y} \left| \tilde{I}_t(x,y) - \tilde{I}_{\text{prev}}(x,y) \right|$$
  Burada $\tilde{I}_t$, `320 px` genişliğe küçültülmüş gri mevcut kare; $\tilde{I}_{\text{prev}}$ ise **son kabul edilen geçerli karedir**.
  - *Neden son ham kare değil, son kabul edilen kare?* Çok yavaş hareket eden bir sahnede tek karelik fark küçük kalsa bile birkaç karede biriken fark eşiği aşar ve kare kabul edilir; böylece yavaş akan sahnelerin sonsuza kadar atlanması engellenir.
- **Üretilen çıktı:** `(frame_idx, timestamp_sec, dt, frame)`
  - `frame_idx`: Orijinal 0-tabanlı kare numarası (ground truth ve video çizimiyle birebir uyumlu).
  - `timestamp_sec`: `frame_idx / fps` (Alıntı 4 ile uyumlu).
  - `dt`: Son kabul edilen geçerli kareden bu yana geçen gerçek süre (ilk karede `0.0`).
  - `frame`: Orijinal çözünürlükteki bozulmamış BGR kare.

### 3.4. Toplu CLI Denetimi (`python -m src.preprocess`)

```powershell
# Hızlı metadata denetimi (çözünürlük, süre, FPS)
python -m src.preprocess --dir data/dev
python -m src.preprocess --dir data/test_25

# Donmuş/tekrarlı kare analizi ile tam hijyen denetimi
python -m src.preprocess --dir data/dev --check-duplicates
python -m src.preprocess --dir data/test_25 --check-duplicates
```

---

## 4. Sonraki Fazlara Katkısı (Özet)

| Etkilenen Faz | Katman 0 Olmasaydı Ne Olurdu? | Katman 0 ile Ne Kazanıyoruz? |
|---|---|---|
| **Faz 2 — Dedektör & Tracker** | Donmuş kareler boşuna tekrar YOLO'ya girer; tracker Kalman güncellemesi duraksar. | Yalnızca yeni görsel bilgi içeren kareler işlenir; gereksiz çıkarım yükü azalır. |
| **Faz 3 — Kinematik & Türev** | 6 farklı FPS (`10–30 fps`) nedeniyle hız/ivme birimleri kayar; donmuş kareler hızda `0` çukuru açar. | Gerçek `timestamp_sec` ve `dt` ile FPS-bağımsız, temiz hız/ivme zaman serisi elde edilir. |
| **Faz 5 — Ani Yavaşlama (`sudden_decel`)** | Her CCTV donmasında sahnedeki tüm araçlar için toplu sahte fren alarmı oluşur. | Donmuş kare kaynaklı sahte fren alarmları kökten engellenir. |
| **Faz 6 — Lokal Optical Flow** | Donmuş karede akış şiddeti `0`'a düşer, sonraki karede `2×` yapay sıçrama oluşur (Alıntı 3). | Ardışık kareler gerçek hareket içerdiğinden lokal Farnebäck akışı kararlı çalışır. |
| **Faz 7 — Final Test (`test_25`)** | Bozuk dosya, düşük çözünürlük veya kısa süre son günde sürpriz çıkarır; offline `ffmpeg` kısaltması 15 sn şartını ve GT saniyelerini bozabilir (Alıntı 1). | Orijinal videolar bozulmadan/kısalmadan Faz 1'de tek komutla doğrulanıp mühürlenir. |
