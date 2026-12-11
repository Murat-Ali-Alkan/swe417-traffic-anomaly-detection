# `src/preprocess.py` Görsel ve Giriş Seviyesi Kod Rehberi (`code-walkthrough.md`)

> **Amaç:** 513 satırlık [`src/preprocess.py`](../../../src/preprocess.py) dosyasının içine gömülmeden; **nerede, ne yapıldığını, nasıl çalıştığını ve neden öyle yazıldığını** günlük hayat benzetmeleri, akış şemaları ve gerçek görsellerle 5 dakikada kavramak.  
> **Kimin İçin?** Sunumda veya kod incelemesinde hoca *"Bu dosyada ne oluyor, şu satır neden var?"* diye sorduğunda tek bakışta cevap verebilmek için tüm ekip arkadaşlarına.

---

## 1. Tek Cümlelik Benzetme: `preprocess.py` Ne İşe Yarar?

`src/preprocess.py`, projemizin **havaalanındaki güvenlik kontrol kapısı + akıllı bant görevlisidir**:

- **Güvenlik kontrolü (`inspect_video`):** Videoya bakar — *"Çözünürlüğün `≥ 512×512` mi? Süren `≥ 15 sn` mi? FPS'in bozuk mu? İçinde kaç tane donmuş karen var?"* diye sağlık raporu çıkarır.
- **Akıllı bant (`iter_clean_frames`):** Videodaki kareleri tek tek `YOLO26`'ya gönderirken, kameranın kodlama hatasından dolayı **birebir kopyaladığı donmuş kareleri** banttan kenara çeker; arkadan gelen kareye de *"aradan şu kadar saniye (`dt`) geçti"* notunu yapıştırır.

> **Önemli:** Bu dosya diskteki orijinal `.mp4` videolarını **ASLA kesmez, silmez veya değiştirmez**. Her şey video okunurken anlık (canlı akışa da uyumlu) yapılır.

---

## 2. Dosyanın Haritası (513 Satır Aslında Sadece 4 Parçadır!)

```mermaid
flowchart TD
    CFG["1. Ayarları Oku\nload_preprocess_config\n(Satır 39–81)"] --> CORE
    CORE["2. Fark İçin Küçült\n_to_diff_gray\n(Satır 84–99)"] --> STREAM["3. Akıllı Bant: Donmuş Kare Filtresi\niter_clean_frames\n(Satır 102–172) ★ DOSYANIN KALBİ"]
    CORE --> INSPECT["4. Sağlık Raporu & Terminal Tablosu\ninspect_video + main\n(Satır 175–513)"]
    STREAM --> YOLO["Sonraki Katman\nYOLO26 + Tracker\n(Faz 2+)"]
```

Dosyada ezberlemen gereken **sadece 4 blok** var; geri kalan ~300 satır terminalde güzel tablo basma (`_print_report_table`), `.csv`/`.json` kaydetme (`_save_report`) ve argüman okuma (`argparse`) işleridir.

---

## 3. Adım Adım Kritik Kod Satırları (Sadece Gerçekten Önemli Olan ~20 Satır!)

### Parça 1 — Ayarları Tek Yerden Okumak (`load_preprocess_config`, Satır 39–81)
- **Ne yapar?** `configs/default.yaml` içindeki `preprocess:` bloğunu okur (`512, 512, 15.0, 0.02, 320`). Dosya bulunamazsa program çökmesin diye güvenli varsayılanları (`DEFAULT_PREPROCESS_CONFIG`, Satır 30–36) kullanır.
- **Olmasaydı ne aksardı?** Yarın eşiği `0.02`'den `0.03`'e çekmek istesek Python kodunun içinde satır aramak zorunda kalırdık.

---

### Parça 2 — Kareyi Griye Çevirip `320 px`'e Küçültmek (`_to_diff_gray`, Satır 84–99)

Dosyanın ilk gerçek görüntü işleme (DIP) adımı sadece **4 satırdır**:

```python
# src/preprocess.py (Satır 94–99)
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
h, w = gray.shape[:2]
if resize_width > 0 and w > resize_width:
    new_h = max(1, int(round(h * (resize_width / float(w)))))
    gray = cv2.resize(gray, (resize_width, new_h), interpolation=cv2.INTER_AREA)
```

- **Benzetme:** İki gazete sayfasının birebir aynı kopya olup olmadığını anlamak için büyüteçle her harfe bakmana gerek yoktur; bir adım geri çekilip siyah-beyaz bakmak hem çok daha hızlıdır hem küçük mürekkep lekelerine takılmazsın.
- **Neden renkli `1920×1080` yerine gri `320 px`?**
  1. **~35× daha hızlı:** 2 milyon piksel yerine ~57 bin pikseli kıyaslar (kare başına `~0.3 ms` — canlı CCTV'de sıfır gecikme).
  2. **Sıkıştırma gürültüsünü yumuşatır:** `cv2.INTER_AREA` pikselleri ortalayarak küçülttüğü için H.264/MPEG video sıkıştırma paraziti bastırılır.
  3. **Orijinal kare bozulmaz!** Bu küçük gri kopya *sadece* "kare donmuş mu?" testi içindir; `YOLO26`'ya her zaman orijinal renkli `1920×1080` kare gider.

---

### Parça 3 — Dosyanın Kalbi: Donmuş Kare Filtresi ve Gerçek `dt` (`iter_clean_frames`, Satır 102–172)

İşte tüm dosyanın özü olan **12 satırlık döngü**:

```python
# src/preprocess.py (Satır 152–166)
curr_gray = _to_diff_gray(frame, diff_resize_width)

if prev_gray is None:                          # 1) İlk kare her zaman kabul edilir
    prev_gray = curr_gray
    prev_t = 0.0
    yield (frame_idx, 0.0, 0.0, frame)
else:
    mean_diff = float(cv2.absdiff(curr_gray, prev_gray).mean())  # 2) İki kare farkı
    if mean_diff >= duplicate_diff_thresh:     # 3) Eşiği (0.02) geçiyorsa GERÇEK hareket var!
        timestamp_sec = frame_idx / fps
        dt = timestamp_sec - prev_t            # 4) Aradaki GERÇEK zamanı hesapla
        prev_gray = curr_gray                  # 5) Referansı güncelle
        prev_t = timestamp_sec
        yield (frame_idx, timestamp_sec, dt, frame)  # 6) Orijinal kareyi teslim et!
```

Bu 12 satırın içinde **4 çok akıllı mühendislik kararı** gizlidir:

#### (a) `cv2.absdiff` Ne Yapıyor? (Görsel Kanıt 1)
İki fotoğrafı piksel piksel birbirinden çıkarır:
- Hiç değişmeyen yerler **`0` (siyah)**, hareket eden araba **parlak silüet** çıkar.
- Tüm karenin ortalaması (`mean_diff`) **`0.02`'nin altındaysa** o kare donmuştur ve `if` bloğuna girmeden **sessizce atlanır**.

![Donmuş Kare vs Hareketli Kare Fark Haritası](assets/phase1_absdiff_frozen_vs_motion.png)
*Üst satır (`Kare #0 vs #1`): Kamera aynı kareyi tekrarladığı için fark haritası simsiyah (`mean_diff = 0.0135 < 0.02`) → **Atlanır**. Alt satır (`Kare #91 vs #92`): Yalnızca hareket eden SUV parlak silüet olarak ortaya çıkar (`mean_diff = 0.3061`) → **Kabul edilir**.*

#### (b) Neden Eşik `0.50` Değil de `0.02`? (Görsel Kanıt 2)
Başta `0.50` denedik ama sabit kavşak kamerasında görüntünün **%95'i hareketsiz asfalt** olduğu için ortalama fark normal hareketli karelerde bile küçük (`0.05–0.40`) çıktı. `0.50` eşiği gece videosunda (`dev_06_dark`) normal arabaların **`%85.6`'sını** yanlışlıkla sildi! `data/dev/` ölçümüyle **`0.02`** seçildi:

![Eşik Kalibrasyonu: 0.50 vs 0.02](assets/phase1_threshold_calibration.png)
*Solda `dev_05_decel.mp4`'teki gerçek donmuş kare dipleri (turuncu noktalar) yeşil `0.02` çizgisiyle tek tek yakalanırken; sağdaki gece videosunda eski kırmızı `0.50` çizgisinin yanlışlıkla sildiği tüm kareler kurtarılıyor (`%98.54` koruma).*

#### (c) Neden `dt = timestamp_sec - prev_t` Hesaplıyoruz? (Görsel Kanıt 3)
`30 FPS` videoda normalde iki kare arası **`0.0333 sn`** sürer. Aradan 1 donmuş kareyi attığımızda, kalan iki temiz kare arasında artık **`0.0667 sn` (`2 / FPS`)** geçmiştir.
- Bunu sisteme söylemezsek araba `0.0667 sn`'de gittiği yolu `0.0333 sn`'de gitmiş gibi görünür ve hızı **2 katına fırlamış** sanılır.
- `dt` sayesinde hız formülü ($v = \Delta x / dt$) **her zaman gerçek fiziksel değerinde** kalır!

![Gerçek Zaman Adımı dt Telafisi](assets/phase1_clean_frames_dt.png)
*Mavi basamak grafiği: Normal karelerde `0.0333 sn` (yeşil çizgi), donmuş kare atlanan her adımda otomatik `0.0667 sn` (turuncu çizgi = `2/FPS`) üretilir.*

#### (d) İki İnce Yazılım Detayı (Hoca Kod Okursa Bayılır!)
1. **Neden `return` yerine `yield` (Generator)?** `1920×1080` bir kare ~`6 MB`'dır; 60 saniyelik tek bir videoyu liste olarak RAM'e yüklemek **`~10.8 GB RAM`** tüketir. `yield` sayesinde RAM'de her an yalnızca **1 tek kare (`< 10 MB`)** tutulur.
2. **Neden `prev_gray` yalnızca kabul edilen karede güncelleniyor?** Çok yavaş ilerleyen bir sahnede her kare `0.01` değişse bile, 3 kare sonra son *kabul edilen* kareyle fark `0.03 > 0.02` olur ve kare kabul edilir — yani yavaş sahneler asla sonsuza kadar atlanmaz!
3. **`try ... finally: cap.release()` (Satır 135 & 171–172):** Kod ortada hata verse bile açık video dosyasını mutlaka kapatır (Windows'ta dosya kilidi kalmasını önler).

---

### Parça 4 — Sağlık Muayenesi & Toplu Komut Satırı Denetimi (`inspect_video` & `main`, Satır 175–513)

- **`inspect_video()` (Satır 175–351):**
  - Videoyu açar; genişlik, yükseklik, FPS, süre ve dosya boyutunu ölçer.
  - Şart kontrolü (`meets_spec`): `width >= 512 and height >= 512 and duration_sec >= 15.0`.
  - **Kritik detay:** Şart sağlanmasa bile **programı çökertmez!** Sadece `[UYARI]` etiketi basar (`_status_label`, Satır 354–360) ve `exit code 0` döner *(ör. hocanın onay verdiği `14.4 sn`'lik `test_15_collision.mp4` akışı bozmaz)*. Yalnızca dosya bozuksa / açılamıyorsa `[HATA]` verir.
  - `--check-duplicates` bayrağı açılırsa `iter_clean_frames` ile **birebir aynı `cv2.absdiff` mantığını** çalıştırıp `duplicate_frames`, `duplicate_ratio_pct` ve `min/p5/median/max_diff` istatistiklerini hesaplar.
- **`main()` (Satır 452–513):**
  - Tek komutla bütün klasörü tarar, hizalı tablo basar ve istenirse `--save-report` ile `.csv` / `.json` kaydeder:
  ```powershell
  python -m src.preprocess --dir data/dev --check-duplicates
  ```

---

## 4. Hoca Kodu Açıp Sorarsa: Hızlı Kopya Kâğıdı

| Hoca Neyi Sorabilir? | Koddaki Tam Yeri | 1 Cümlelik Net Cevap |
|---|---|---|
| **"Donmuş kareyi tam olarak hangi satırda yakalıyorsunuz?"** | Satır `159–160` (`iter_clean_frames`) | `cv2.absdiff(curr_gray, prev_gray).mean() >= duplicate_diff_thresh` (`0.02`) satırında; altındaysa kare atlanır. |
| **"Görüntüyü küçültünce YOLO'nun kalitesi düşmüyor mu?"** | Satır `84–99` & `165` | Hayır; `320 px` gri kopya sadece fark testi içindir, `yield` ile YOLO'ya orijinal renkli `frame` (`1920×1080`) gider. |
| **"Kare atlayınca video hızı / zamanı kaymıyor mu?"** | Satır `161–162` | Hayır; `timestamp_sec = frame_idx / fps` orijinal zamandan gelir ve `dt = timestamp_sec - prev_t` atlanan süreyi telafi eder (`2/FPS`). |
| **"Neden `return` listesi yerine `yield` kullandınız?"** | Satır `157` & `165` | 1080p 60 sn video RAM'de ~10 GB tutar; `yield` generator ile bellekte aynı anda tek kare (`< 10 MB`) tutulur ve canlı akışa uygundur. |
| **"Eşiği neden `0.02` seçtiniz?"** | `configs/default.yaml` Satır `29` | Sabit CCTV'nin %95'i hareketsiz arka plandır; `0.50` gece videolarında %85.6 kare siliyordu, `data/dev/` ölçümüyle `0.02` kalibre edildi (`dev_05_decel`'de 58 donmuş kareyi temizlerken %98.5+ normal kareyi korur). |
| **"Bunu nereden referans aldınız?"** | `docs/phases/phase1-preprocess/design.md` | `ACCIDENT-DATASEt.pdf` (PDF s. 3, `Frame deduplication`); ancak makalenin çevrimdışı `ffmpeg` yöntemi klipleri kısalttığı için biz canlı/çalışma zamanı `cv2.absdiff + dt` uyarlamasını geliştirdik. |
