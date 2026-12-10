# SWE 417 — Project-9: Katman 0 (`src/preprocess.py`) Doğrulama ve Teknik Hijyen Raporu

> **Faz:** Faz 1 / Katman 0 — Veri Hijyeni & Donmuş Kare Filtresi  
> **Tasarım Referansı:** `Proje/Codes/docs/phases/phase1-preprocess/design.md`  
> **Çalışma Ortamı:** `dip-project` (Python 3.12.16, OpenCV, NumPy, PyYAML)  
> **Data Leakage Kuralı:** Tüm eşik analizi, kalibrasyon ve doğrulama testleri **yalnızca `data/dev/` (6 video)** üzerinde yürütülmüştür.

---

## 1. Uygulama Özeti

Katman 0 kapsamında aşağıdaki iki dosya güncellenmiş/oluşturulmuştur:

1. **`Proje/Codes/configs/default.yaml`**
   - 2. satırdaki referans yorumu `# Referans: Proje/Codes/docs/tools-and-reasons.md, roadmap.md & katman0-preprocess.md` olarak güncellendi.
   - Dosya sonuna merkezi `preprocess:` konfigürasyon bloğu eklendi.
2. **`Proje/Codes/src/preprocess.py`**
   - `load_preprocess_config(config_path="configs/default.yaml") -> dict`: YAML içindeki `preprocess:` bloğunu güvenli varsayılanlarla (`512, 512, 15.0, 0.5, 320`) yükler.
   - `_to_diff_gray(frame, resize_width) -> np.ndarray`: BGR kareyi gri tona (`cv2.COLOR_BGR2GRAY`) çevirir ve genişliği `resize_width` değerinden büyükse en-boy oranını koruyarak `cv2.INTER_AREA` ile küçültür.
   - `iter_clean_frames(video_path, duplicate_diff_thresh=0.5, diff_resize_width=320)`: Orijinal `.mp4` dosyasına dokunmadan çalışan bellek dostu generator (`yield`). Her kareyi **son kabul edilen geçerli kare** (`prev_gray`) ile kıyaslar; ortalama mutlak fark eşik altındaysa kareyi atlar, eşik ve üzerindeyse `(frame_idx, timestamp_sec, dt, frame)` dörtlüsünü orijinal BGR çözünürlüğünde döndürür (`try ... finally: cap.release()` garantili).
   - `inspect_video(video_path, config=None, check_duplicates=False) -> dict`: Çözünürlük, FPS, süre, dosya boyutu, `meets_spec` ve (`check_duplicates=True` iken) donmuş kare oranı ile ardışık kare farkı dağılımını (`min_diff`, `p5_diff`, `median_diff`, `max_diff`) raporlar.
   - **CLI Arayüzü (`python -m src.preprocess`)**: `--dir`, `--config`, `--check-duplicates` ve `--save-report` (`.csv` / `.json`) argümanlarını destekler; `[OK]`, `[UYARI]`, `[HATA]` etiketli özet tablo basar.

### Kullanılan Başlangıç `preprocess` Parametreleri (`configs/default.yaml`)

| Parametre | Değer | Açıklama |
|---|---|---|
| `min_width` | `512` | Ders şartı: minimum yatay çözünürlük (`px`) |
| `min_height` | `512` | Ders şartı: minimum dikey çözünürlük (`px`) |
| `min_duration_sec` | `15.0` | Ders şartı: minimum video süresi (`sn`) |
| `duplicate_diff_thresh` | `0.5` | Ardışık gri kareler arası ortalama mutlak fark eşiği (`0–255`) |
| `diff_resize_width` | `320` | Fark hesabı için gri görüntü küçültme genişliği (`px`) |

---

## 2. `data/dev/` Denetim Tablosu (6 Video)

Çalıştırılan komut:

```powershell
python -m src.preprocess --dir data/dev --check-duplicates
```

| Dosya Adı | Durum | Çözünürlük | FPS | Süre (sn) | Toplam Kare | Geçerli Kare | Donmuş Kare (`adet` & `%`) | `min_diff` | `p5_diff` | `median_diff` | `max_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dev_01_normal.mp4` | `OK` | `1280x720` | `25.00` | `47.64` | `1191` | `1136` | `55 (4.62%)` | `0.074` | `0.533` | `1.825` | `4.519` |
| `dev_02_collision.mp4` | `OK` | `1920x1080` | `10.02` | `33.44` | `335` | `109` | `226 (67.46%)` | `0.006` | `0.113` | `0.412` | `1.629` |
| `dev_03_nearmiss.mp4` | `OK` | `1920x1080` | `30.00` | `35.00` | `1050` | `342` | `708 (67.43%)` | `0.021` | `0.115` | `0.414` | `2.417` |
| `dev_04_wrongway.mp4` | `OK` | `1920x1080` | `29.97` | `27.36` | `820` | `445` | `375 (45.73%)` | `0.013` | `0.245` | `0.521` | `7.973` |
| `dev_05_decel.mp4` | `OK` | `1920x1080` | `30.00` | `16.03` | `481` | `167` | `314 (65.28%)` | `0.000` | `0.015` | `0.416` | `3.171` |
| `dev_06_dark.mp4` | `OK` | `1920x1080` | `20.00` | `23.95` | `479` | `69` | `410 (85.59%)` | `0.018` | `0.090` | `0.344` | `1.230` |

- **Teknik Şart Özeti (`data/dev/`):** 6 videonun tamamı (`6/6`) `≥ 512×512` çözünürlük ve `≥ 15.0 sn` süre şartlarını eksiksiz sağlamaktadır (`[OK]: 6`, `[UYARI]: 0`, `[HATA]: 0`, Exit Code: `0`).

---

## 3. `iter_clean_frames` Generator Doğrulaması

`data/dev/` altındaki 6 videonun tamamı üzerinde `iter_clean_frames()` generator fonksiyonu aşağıdaki doğrulama kriterleriyle test edilmiştir:

1. **İlk Kare (`frame_idx == 0`) Başlangıç Garantisi:** İlk dönen karenin `frame_idx == 0`, `timestamp_sec == 0.0` ve `dt == 0.0` olduğu `assert` ile doğrulandı.
2. **Pozitif `dt` ve Kesin Artan `timestamp_sec` Monotonluğu:** İlk kareden sonraki tüm geçerli karelerde `dt > 0.0` ve `timestamp_sec[i] > timestamp_sec[i-1]` (kesin monoton artan) olduğu doğrulandı.
3. **Orijinal Çözünürlük ve Kanal Korunumu:** Fark hesabı arka planda `320 px` genişlikli gri görüntüde yapılmasına rağmen, generator tarafından `yield` edilen `frame` nesnelerinin tamamının orijinal `(H, W, 3)` BGR boyutunda (`1280x720x3` veya `1920x1080x3`) bozulmadan döndüğü doğrulandı.
4. **`inspect_video` Tutarlılığı ve Atlanan Karelerde `dt` Artışı:** Generator'ın döndürdüğü toplam geçerli kare sayısının `inspect_video(..., check_duplicates=True)["valid_frames"]` ile birebir eşit olduğu ve aradaki donmuş kareler atlandığında `dt = (curr_idx - prev_idx) / fps` kadar büyüdüğü doğrulandı.

### Generator Test Sonuç Tablosu (`duplicate_diff_thresh = 0.5`)

| Video | Toplam Kare | Yield Edilen (`valid`) | İlk Kare `(idx, t, dt)` | Nominal `1/FPS` (sn) | Gözlenen `min_dt` (`idx>0`) | Gözlenen `max_dt` (`idx>0`) | Çıktı Kare Boyutu | Örnek Atlanan Kare Geçişleri `(prev_idx -> curr_idx, dt)` |
|---|---|---|---|---|---|---|---|---|
| `dev_01_normal.mp4` | `1191` | `1136` | `(0, 0.0, 0.0)` | `0.0400` | `0.0400` | `0.2000` | `1280x720x3` | `(0 -> 2, 0.0800s)`, `(109 -> 111, 0.0800s)` |
| `dev_02_collision.mp4` | `335` | `109` | `(0, 0.0, 0.0)` | `0.0998` | `0.0998` | `1.3976` | `1920x1080x3` | `(0 -> 3, 0.2995s)`, `(3 -> 5, 0.1997s)` |
| `dev_03_nearmiss.mp4` | `1050` | `342` | `(0, 0.0, 0.0)` | `0.0333` | `0.0333` | `0.5000` | `1920x1080x3` | `(0 -> 12, 0.4000s)`, `(12 -> 15, 0.1000s)` |
| `dev_04_wrongway.mp4` | `820` | `445` | `(0, 0.0, 0.0)` | `0.0334` | `0.0334` | `0.1335` | `1920x1080x3` | `(1 -> 3, 0.0667s)`, `(48 -> 51, 0.1001s)` |
| `dev_05_decel.mp4` | `481` | `167` | `(0, 0.0, 0.0)` | `0.0333` | `0.0333` | `0.5000` | `1920x1080x3` | `(0 -> 15, 0.5000s)`, `(15 -> 30, 0.5000s)` |
| `dev_06_dark.mp4` | `479` | `69` | `(0, 0.0, 0.0)` | `0.0500` | `0.0500` | `2.5000` | `1920x1080x3` | `(0 -> 9, 0.4500s)`, `(9 -> 12, 0.1500s)` |

---

## 4. `duplicate_diff_thresh` Eşik Değerlendirmesi (Yalnızca `data/dev/` Bazlı)

### 4.1. `0.5` Başlangıç Eşiğinin Teşhisi: Neden Fazla Yüksek?

Bölüm 2'deki `data/dev/` tablosu incelendiğinde, `duplicate_diff_thresh: 0.5` değerinin **`dev_02` – `dev_06` videolarında %45.73 ile %85.59 arasında aşırı/sahte kare atlamaya yol açtığı** açıkça görülmektedir:

1. **Sabit CCTV Arka Plan Baskınlığı:** Geniş açılı sabit kavşak kameralarında (`1920×1080` → `320×180`), görüntünün **%90–%98'i hareketsiz arka plandan** (asfalt, binalar, kaldırım, gökyüzü) oluşur. Sahnede birkaç araç normal hızda hareket etse bile, piksel değişimi yalnızca araçların kapladığı küçük alanda gerçekleştiği için **tüm kare üzerinden alınan ortalama mutlak fark (`mean_diff`) `0.05 – 0.45` aralığında** kalmaktadır.
2. **Medyan Farkın Eşik Altında Kalması:** `dev_02_collision` (`median_diff = 0.412`), `dev_03_nearmiss` (`0.414`), `dev_05_decel` (`0.416`) ve özellikle düşük kontrastlı gece kaydı olan `dev_06_dark` (`0.344`) videolarında normal hareketli karelerin medyan farkı dahi `0.5` eşiğinin altındadır.
3. **Birikimli Fark (`prev_gray`) Sayesinde Durmayan Ama Seyreltilen Akış:** `iter_clean_frames` son kabul edilen kareye göre kıyaslama yaptığı için sahne tamamen kilitlenmemekte, ancak araçlar yeterince piksel yer değiştirene kadar her adımda **2 ila 15 normal hareket karesi atlanmaktadır** (ör. `dev_03_nearmiss` `30 FPS` iken efektif olarak `~9.8 FPS`'e, `dev_06_dark` `20 FPS` iken efektif olarak `~2.9 FPS`'e düşmektedir). Bu durum Faz 2'de tracker'ın (ByteTrack/BoT-SORT Kalman filtresi) kutu eşleştirmesini zorlaştıracaktır.

### 4.2. `data/dev/` Ham Ardışık Kare Fark Dağılımı ve Aday Eşik Taraması

Gerçek donmuş kareleri (kodlama hatası / tekrarlı kare) normal akan trafikten ayırmak için **yalnızca `data/dev/`** videolarında ardışık ham kare farklarının alt yüzdelikleri (`min`, `p1`, `p5`, `p10`, `median`) ve aday eşiklerin (`0.02` – `0.50`) atladığı kare oranları hesaplanmıştır:

| Video (`data/dev/`) | Ham `min` | Ham `p1` | Ham `p5` | Ham `p10` | Ham `med` | `th=0.02` | `th=0.05` | `th=0.08` | `th=0.10` | `th=0.15` | `th=0.50` (Mevcut) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dev_01_normal.mp4` | `0.0741` | `0.2164` | `0.4004` | `0.6480` | `1.8248` | `0 (%0.0)` | `0 (%0.0)` | `1 (%0.1)` | `1 (%0.1)` | `3 (%0.2)` | `55 (%4.6)` |
| `dev_02_collision.mp4` | `0.0059` | `0.0199` | `0.0359` | `0.0661` | `0.2132` | `4 (%1.2)` | `15 (%4.5)` | `30 (%9.0)` | `32 (%9.6)` | `62 (%18.5)` | `226 (%67.5)` |
| `dev_03_nearmiss.mp4` | `0.0148` | `0.0232` | `0.0410` | `0.0619` | `0.2002` | `4 (%0.4)` | `50 (%4.8)` | `123 (%11.7)` | `177 (%16.9)` | `303 (%28.9)` | `708 (%67.4)` |
| `dev_04_wrongway.mp4` | `0.0045` | `0.0168` | `0.0371` | `0.2362` | `0.3790` | `12 (%1.5)` | `49 (%6.0)` | `51 (%6.2)` | `54 (%6.6)` | `62 (%7.6)` | `375 (%45.7)` |
| `dev_05_decel.mp4` | `0.0000` | `0.0000` | `0.0007` | `0.0152` | `0.2139` | `58 (%12.1)` | `77 (%16.0)` | `87 (%18.1)` | `90 (%18.7)` | `119 (%24.7)` | `314 (%65.3)` |
| `dev_06_dark.mp4` | `0.0098` | `0.0188` | `0.0243` | `0.0300` | `0.0833` | `7 (%1.5)` | `77 (%16.1)` | `151 (%31.5)` | `201 (%42.0)` | `269 (%56.2)` | `410 (%85.6)` |

### 4.3. Mühendislik Önerisi (`data/dev/` Bulgularına Dayalı)

- **Gerçek Donmuş Kare İmzası (`0.000 – 0.020`):** `dev_05_decel.mp4` videosunda birebir kopyalanmış (`diff = 0.0000`) ve hafif H.264 niceleme gürültülü (`diff <= 0.0152`) gerçek donmuş kareler `%10–%12` oranındadır. Diğer videolarda da (`dev_02`, `dev_03`, `dev_04`, `dev_06`) `p1` değeri `0.0168 – 0.0232` aralığındadır.
- **Gece / Düşük Kontrast Kısıtı (`dev_06_dark.mp4`):** Gece videosunda gerçek hareket içeren karelerin medyan farkı `0.0833` olduğundan, `0.05` üzerindeki her eşik gece videolarında gerçek hareket karelerini budamaya başlamaktadır.
- **Önerilen Yeni Eşik:** Faz 2 (`detect_track.py`) öncesinde `configs/default.yaml` içindeki `duplicate_diff_thresh` değerinin **`0.02`** (veya en fazla **`0.03`**) olarak güncellenmesi önerilir:
  - `duplicate_diff_thresh: 0.02` seçildiğinde `dev_05_decel.mp4` içindeki gerçek donmuş karelerin tamamı (`58 kare, %12.1`) yakalanıp temizlenirken; normal ve gece videolarında (`dev_01`, `dev_02`, `dev_03`, `dev_04`, `dev_06`) sahte kare atlama oranı **`%0.0 – %1.5`** seviyesinde tutulmakta ve gerçek hareketli karelerin **`%98.5+`** kısmı korunmaktadır.

---

## 5. Güncel Eşik (`duplicate_diff_thresh = 0.02`) ile `data/dev/` Doğrulama Sonuçları

Bölüm 1–4'teki ilk teşhis ve kalibrasyon geçmişine dayanarak `configs/default.yaml` ve `src/preprocess.py` içindeki `duplicate_diff_thresh` varsayılan değeri **`0.02`** olarak güncellenmiş ve **yalnızca `data/dev/` (6 video)** üzerinde yeniden doğrulanmıştır.

### 5.1. Güncel `data/dev/` Denetim Tablosu (`duplicate_diff_thresh = 0.02`)

Çalıştırılan komut:

```powershell
python -m src.preprocess --dir data/dev --check-duplicates
```

| Dosya Adı | Durum | Çözünürlük | FPS | Süre (sn) | Toplam Kare | Geçerli Kare | Donmuş Kare (`adet` & `%`) | `min_diff` | `p5_diff` | `median_diff` | `max_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dev_01_normal.mp4` | `OK` | `1280x720` | `25.00` | `47.64` | `1191` | `1191` | `0 (0.00%)` | `0.074` | `0.400` | `1.825` | `4.519` |
| `dev_02_collision.mp4` | `OK` | `1920x1080` | `10.02` | `33.44` | `335` | `331` | `4 (1.19%)` | `0.006` | `0.036` | `0.213` | `1.382` |
| `dev_03_nearmiss.mp4` | `OK` | `1920x1080` | `30.00` | `35.00` | `1050` | `1046` | `4 (0.38%)` | `0.015` | `0.041` | `0.200` | `2.214` |
| `dev_04_wrongway.mp4` | `OK` | `1920x1080` | `29.97` | `27.36` | `820` | `808` | `12 (1.46%)` | `0.004` | `0.037` | `0.379` | `7.884` |
| `dev_05_decel.mp4` | `OK` | `1920x1080` | `30.00` | `16.03` | `481` | `423` | `58 (12.06%)` | `0.000` | `0.001` | `0.214` | `3.171` |
| `dev_06_dark.mp4` | `OK` | `1920x1080` | `20.00` | `23.95` | `479` | `472` | `7 (1.46%)` | `0.010` | `0.025` | `0.083` | `0.901` |

### 5.2. Güncel `iter_clean_frames` Generator Doğrulama Tablosu (`duplicate_diff_thresh = 0.02`)

| Video | Toplam Kare | Yield Edilen (`valid`) | İlk Kare `(idx, t, dt)` | Nominal `1/FPS` (sn) | Gözlenen `min_dt` (`idx>0`) | Gözlenen `max_dt` (`idx>0`) | Çıktı Kare Boyutu | Örnek Atlanan Kare Geçişleri `(prev_idx -> curr_idx, dt)` |
|---|---|---|---|---|---|---|---|---|
| `dev_01_normal.mp4` | `1191` | `1191` | `(0, 0.0, 0.0)` | `0.0400` | `0.0400` | `0.0400` | `1280x720x3` | `[]` (Hiç kare atlanmadı) |
| `dev_02_collision.mp4` | `335` | `331` | `(0, 0.0, 0.0)` | `0.0998` | `0.0998` | `0.1997` | `1920x1080x3` | `(164 -> 166, 0.1997s)`, `(169 -> 171, 0.1997s)` |
| `dev_03_nearmiss.mp4` | `1050` | `1046` | `(0, 0.0, 0.0)` | `0.0333` | `0.0333` | `0.0667` | `1920x1080x3` | `(893 -> 895, 0.0667s)`, `(895 -> 897, 0.0667s)` |
| `dev_04_wrongway.mp4` | `820` | `808` | `(0, 0.0, 0.0)` | `0.0334` | `0.0334` | `0.0667` | `1920x1080x3` | `(149 -> 151, 0.0667s)`, `(168 -> 170, 0.0667s)` |
| `dev_05_decel.mp4` | `481` | `423` | `(0, 0.0, 0.0)` | `0.0333` | `0.0333` | `0.0667` | `1920x1080x3` | `(0 -> 2, 0.0667s)`, `(3 -> 5, 0.0667s)`, `(6 -> 8, 0.0667s)` |
| `dev_06_dark.mp4` | `479` | `472` | `(0, 0.0, 0.0)` | `0.0500` | `0.0500` | `0.1000` | `1920x1080x3` | `(226 -> 228, 0.1000s)`, `(245 -> 247, 0.1000s)` |

### 5.3. Doğrulama Sonucu Özeti

1. **Tekil Kodlama Hatası Ayıklama (`max_dt == 2 / FPS`):** `duplicate_diff_thresh = 0.02` ile atlanan tüm karelerin (`dev_05_decel` içindeki 58 kare dahil) tamamı **1 karelik izole donmalar** olup `max_dt` değeri her videoda tam olarak `2 × (1 / FPS)` (`0.0667 sn`, `0.1000 sn`, `0.1997 sn`) seviyesindedir.
2. **Normal ve Gece Hareketinin Korunması:** `0.5` eşiğinde `dev_06_dark.mp4` içinde `2.50 sn`'ye ulaşan yapay boşluklar tamamen ortadan kalkmış; gece videosundaki geçerli kare oranı **`%14.41 → %98.54`** (`69 → 472 kare`) seviyesine yükselmiştir.
3. **Generator Garantileri:** 6 `dev` videosunun tamamında ilk karede `dt == 0.0`, sonraki tüm karelerde `dt > 0.0`, kesin artan `timestamp_sec`, orijinal BGR çözünürlük korunumu ve `yield_count == valid_frames` eşitliği `%100` sağlanmıştır.


