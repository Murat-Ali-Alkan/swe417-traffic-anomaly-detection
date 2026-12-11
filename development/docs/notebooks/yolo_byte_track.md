# `yolo_byte_track.ipynb` Görsel ve Giriş Seviyesi Rehberi

> **Anlatılan Notebook:** [`colab-notebooks/yolo_byte_track.ipynb`](../../colab-notebooks/yolo_byte_track.ipynb)  
> **Projedeki Rolü:** Faz 0 / Faz 2 başlangıcındaki **ilk fizibilite ve tracker ön keşif defteri** (`TrackTrack` vs `ByteTrack` hızlı video çıktısı testi)  
> **Not:** Güncel sunum ve doğrulama analizleri için önce [`01_preprocess_demo.md`](01_preprocess_demo.md) ve [`02_phase2_detector_demo.md`](02_phase2_detector_demo.md) rehberlerine bakın; bu defter ise iki farklı tracker'ın **işaretli `.mp4` çıktı videolarını** hızlıca yan yana üretmek için kullanılan pratik keşif aracıdır.

---

## 1. Tek Cümlelik Benzetme: Bu Notebook Ne İşe Yarar?

Yeni bir araba almadan önce showroom'dan çıkıp kısa bir **deneme sürüşü (test drive)** yaparsın ya — `yolo_byte_track.ipynb` tam olarak odur!

Büyük benchmark scriptleri yazmadan önce tek bir kavşak videosu (`dev_01_normal.mp4`) üzerinde:
- *"Bizim ortamda `YOLO26` gerçekten çalışıyor mu?"*
- *"`TrackTrack` ile `ByteTrack` aynı videoda kaç FPS veriyor, kaç tane araç ID'si üretiyor ve çıktı videoları gözle nasıl görünüyor?"*
sorularına hızlıca cevap almak için hazırlanmıştır.

---

## 2. Notebook'un Akış Haritası (4 Ana Hücre)

```mermaid
flowchart LR
    H1["Hücre 1\nAyarlar & Donanım\n(default.yaml + CUDA/CPU)"] --> H2["Hücre 2\nTest Videosu Kontrolü\n(dev_01_normal.mp4)"]
    H2 --> H3A["Hücre 3A\nYOLO26 + TrackTrack\n(Temiz Model Örneği)"]
    H2 --> H3B["Hücre 3B\nYOLO26 + ByteTrack\n(Temiz Model Örneği)"]
    H3A --> H4["Hücre 4\nÖzet Tablo & Video Yolu\n(outputs/tracker_test/)"]
    H3B --> H4
```

---

## 3. Hücre Hücre Sadece Kritik Satırlar (Ne Yapıyor, Neden Öyle?)

### Hücre 1 — Merkezi Ayarları (`default.yaml`) ve Cihazı Yükle
```python
with (PROJECT_ROOT / "configs" / "default.yaml").open("r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)
USE_HALF = bool(CFG["detector"].get("half", True)) and (DEVICE == "cuda")
```
- **Ne yapar?** Model adı (`yolo26s.pt`), `imgsz`, `conf`, `iou` ve `vehicle_ids` (`[2, 3, 5, 7]`) ayarlarını elle yazmak yerine tek kaynak olan `configs/default.yaml`'dan okur; GPU varsa `cuda + FP16`, yoksa otomatik `cpu` seçer.
- **Neden önemli?** Notebook hem **Google Colab** hem de ekip arkadaşlarının **lokal Windows/Mac** bilgisayarlarında tek satır değiştirmeden çalışır.

---

### Hücre 2 — `dev_01_normal.mp4` Videosunu Hazırla ve Kontrol Et
```python
if not VIDEO_PATH.is_file():
    subprocess.run([sys.executable, "-m", "yt_dlp", ...], check=True)
cap = cv2.VideoCapture(str(VIDEO_PATH))  # Çözünürlük, FPS ve süreyi kontrol et
```
- **Ne yapar?** `data/dev/dev_01_normal.mp4` bilgisayarda yoksa YouTube'dan yalnızca görüntü olarak indirir (varsa tekrar indirmez) ve OpenCV ile çözünürlük/FPS/süre bilgisini ekrana yazar.

---

### Hücre 3 — `TrackTrack` vs `ByteTrack` Kıyaslama Fonksiyonu (Notebook'un Kalbi!)
```python
def run_tracker_benchmark(tracker_yaml: str, run_name: str) -> dict:
    model = YOLO(str(MODEL_PATH))   # ★ KRİTİK: Her tracker için SIFIR, temiz model/ID durumu!

    for result in model.track(
        source=str(VIDEO_PATH),
        tracker=tracker_yaml,       # "tracktrack.yaml" veya "bytetrack.yaml"
        classes=VEHICLE_IDS,        # Sadece motorlu araçlar [2, 3, 5, 7]
        save=True,                  # İşaretli çıktı videosunu outputs/tracker_test/ altına kaydet
        stream=True,                # ★ KRİTİK: Tüm kareleri RAM'e yığma, tek tek akıt!
    ):
        if result.boxes.id is not None:
            unique_ids.update(result.boxes.id.int().cpu().tolist())
```

Bu 10 satırda **3 önemli mühendislik detayı** vardır:
1. **`model = YOLO(str(MODEL_PATH))` neden fonksiyonun içinde?** `TrackTrack` bittikten sonra aynı `model` nesnesiyle `ByteTrack` çalıştırsaydık, önceki tracker'ın hafızası (ID numaraları ve Kalman durumu) yeni teste sızardı. Her seferinde taze `YOLO` nesnesi açmak iki tracker'ı **%100 adil** kıyaslar.
2. **`stream=True` neden şart?** `stream=False` bırakılırsa Ultralytics tüm videonun (1.191 kare) sonuç nesnelerini RAM'de tek listede biriktirir ve büyük videolarda belleği şişirir. `stream=True` sonuçları tıpkı `src/preprocess.py`'deki `yield` gibi kare kare akıtır.
3. **`TrackTrack` vs `ByteTrack` farkı ne?**
   - **`ByteTrack`:** Yüksek güvenli kutuları eşleştirdikten sonra, düşük güvenli (kısmen örtülmüş / çarpışma anındaki) kutuları ikinci aşamada kurtarır — çarpışma ve yoğun örtüşmede çok güçlüdür.
   - **`TrackTrack`:** Kutu şekli, güven skoru ve hareket yönünü birlikte hesaba katan daha muhafazakâr bir eşleştirme kullanır — uzun yörüngelerde daha az ID değişimi hedefler.
   - *(Ara sunum sonrası **Aşama 2B**'de bu ikisine yedek aday **`BoT-SORT`** da eklenerek 6 `dev` videosunun tamamında Katman 0 ile tam bilimsel kıyaslama yapılacaktır.)*

---

### Hücre 4 — Çıktı Videolarını İncele (`inspect_output`)
```python
inspect_output("tracktrack")  # -> outputs/tracker_test/tracktrack/ klasöründeki videoyu gösterir
inspect_output("bytetrack")   # -> outputs/tracker_test/bytetrack/ klasöründeki videoyu gösterir
```
- **Ne yapar?** İki tracker'ın üzerine araç kutuları ve Track ID numaraları çizerek kaydettiği videoların dosya yollarını yazdırır (istenirse `preview_inline=True` ile `ffmpeg` kullanarak doğrudan notebook içinde de oynatabilir; ama GitHub'a push öncesi mutlaka `Clear All Outputs` yapılır!).

---

## 4. Hoca Bu Notebook'u Açıp Sorarsa: Hızlı Kopya Kâğıdı

| Hoca Neyi Sorabilir? | Koddaki Yeri | 1 Cümlelik Net Cevap |
|---|---|---|
| **"Bu notebook ile diğer iki demo notebook'un farkı ne?"** | Genel kapsam | Bu dosya Faz 0 başlangıcında `YOLO26 + TrackTrack/ByteTrack` fizibilitesini tek videoda denemek için hazırlanan ilk keşif defteridir; sistematik Faz 2A kıyaslaması `experiments/phase2a_detector_benchmark.py` ve `02_phase2_detector_demo.ipynb`'de yapılmıştır. |
| **"Neden burada `src/preprocess.py` kullanılmamış?"** | Hücre 3 (`source=str(VIDEO_PATH)`) | Bu ilk keşif defteri `src/preprocess.py` yazılmadan önce Faz 0'da oluşturulmuştur; Faz 2A benchmark'ı ve `02_phase2_detector_demo.ipynb` doğrudan Katman 0 (`iter_clean_frames`) üzerinden beslenir. |
| **"Tracker'ı nasıl seçeceksiniz?"** | Hücre 3 (`summary` tablosu) | Burada yalnızca ilk ön izleme yapıldı; ara sunum sonrası **Aşama 2B**'de kazanan `yolo26m @ 960` ile `ByteTrack`, `TrackTrack` ve `BoT-SORT` 6 `dev` videosunda ID-switch, iz parçalanması ve çarpışma örtüşme koruması kriterleriyle seçilecektir. |
| **"`stream=True` neden yazdınız?"** | Hücre 3 | Uzun videolarda tüm kare sonuçlarının RAM'de birikip belleği doldurmasını önlemek için generator mantığıyla kare kare işlemek amacıyla. |
