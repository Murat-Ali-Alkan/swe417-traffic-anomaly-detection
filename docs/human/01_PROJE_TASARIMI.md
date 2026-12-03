# Proje Tasarım Dokümanı — SWE 417 Project-9 (Traffic Anomaly Detection)

> Tüm ekibin (`@mur`, `@cey`, `@sud`) paylaştığı ortak vizyon, kapsam ve teknik sınırlar belgesi.
> Derin 4 akademik makale analizi ve araç gerekçeleri için bkz. [tools-and-reasons.md](../tools-and-reasons.md).

## 1. Proje Fikri ve Amaç (Elevator Pitch)
Sabit **CCTV / MOBESE** kavşak kamerası görüntülerinden — hiçbir kamera GPS kalibrasyonu, araç içi sensör (*dashcam*) veya test seti üzerinde özel model eğitimi gerektirmeden — **4 temel trafik anomalisini** otomatik tespit etmek:

1. **Çarpışma (`collision`):** Yan, arka, kafa kafaya ve çoklu araç çarpışmaları.
2. **Kıl Payı Atlatma (`near_miss`):** Fiziksel temas olmadan tehlikeli yakınlaşma ve son anda fren/manevra.
3. **Ters Yön (`wrong_way`):** Şerit veya kavşak baskın trafik akış yönüne aykırı sürüş.
4. **Ani Yavaşlama (`sudden_decel`):** Normal seyir halindeyken beklenmedik sert frenleme.

**Temel Mühendislik Yaklaşımı:** Klasik Dijital Görüntü İşleme (**DIP**) ile modern derin öğrenmeyi hibrit birleştiririz — derin öğrenme yalnızca en güçlü olduğu araç tespitinde (`YOLO26`), klasik DIP ise veri hijyeni (`cv2.absdiff`), yörünge sinyal işleme (Medyan + Savitzky-Golay), OpenCV çokgen ROI/akış haritası ve aday çarpışma bölgesinde lokal `Farnebäck Optical Flow` + yapısal bozulma (**OSD**) katmanlarında kullanılır.

## 2. Çekirdek Akış (Katman 0 → Katman 6)
1. **Katman 0 — Veri Hijyeni (`src/preprocess.py` ✅):** Orijinal `.mp4` dosyalarını bozmadan çalışma zamanında donmuş CCTV karelerini (`cv2.absdiff < 0.02`) atlar ve gerçek zaman adımı `dt` ile temiz kare akışı üretir.
2. **Katman 1–2 — Araç Tespiti & Çoklu Takip (`src/detect_track.py` 🔄):** `YOLO26m @ 960` (`iou=0.70`, `device: "auto"`) + seçilecek modern tracker (`ByteTrack` / `TrackTrack` / `BoT-SORT`) ile motorlu araçları (`car`, `motorcycle`, `bus`, `truck`) iki katmanlı sınıf sözleşmesiyle (`entity_group="vehicle"` + çoğunluk oylamalı `dominant_class`) takip eder.
3. **Katman 3 — Yörünge & Ölçek-Normalize Kinematik (`src/kinematics.py` ⏳):** Zemin temas noktası (`x_c, y_bottom - 0.1*h`), kısa örtüşme enterpolasyonu, 5-kare medyan + Savitzky-Golay 1./2. türev ve kutu boyutu ($s = \sqrt{w \cdot h}$) ölçek normalizasyonu (`body-lengths/s`, `body-lengths/s²`).
4. **Katman 4 — Hibrit ROI & Akış Yönü Haritası (`src/roi.py` ⏳):** Hafif JSON çokgen ROI + otomatik uzamsal $G \times G$ akış yönü ızgarası + park halindeki araç filtresi.
5. **Katman 5 — Birleşik Anomali Motoru (`src/anomalies.py` ⏳):** Tekil kurallar (`wrong_way`, `sudden_decel`) + çift bazlı etkileşim (`near_miss`, `collision`: TTC/CPA + olay sonrası takip + aday bölgede lokal `Farnebäck Optical Flow` & lokal OSD).
6. **Katman 6 — Mühürlü Final Değerlendirme (`src/eval.py` ⏳):** 25 mühürlü test videosu üzerinde tek seferlik değerlendirme (`Precision, Recall, F1, PR-AUC, FAR`, Gaussian $\mathcal{T}/\mathcal{S}$, `FPS`) ve işaretlenmiş demo videoları.

## 3. Kapsam, Altın Kurallar ve Kapsam Dışı
- **İlk Sürüm (Final Ders Teslimi) Kapsamı:**
  - Yalnızca motorlu araç sınıfları (`car=2`, `motorcycle=3`, `bus=5`, `truck=7`).
  - Donanım bağımsız (`device: "auto"` — CUDA FP16 / MPS / CPU) çalışabilirlik.
  - Tüm eşik/model/tracker kararları **yalnızca `data/dev/` (6 klip)** üzerinde deneysel olarak alınır; **`data/test_25/` (25 klip, 32 olay satırı)** Faz 7'ye kadar kesinlikle mühürlü kalır.
- **Bilinçli Olarak Kapsam Dışı / B Planı:**
  - Yaya/bisiklet (`person=0, bicycle=1`) V2P/V2B kuralları temel kapsam dışındadır (`configs/default.yaml` içinde opsiyonel alan olarak tutulur).
  - Test videoları üzerinde eğitim/fine-tuning kesinlikle yasaktır; yalnızca çok gerekirse harici veri setiyle (`ACCIDENT^S` / `BDD100K`) Colab A100 fine-tuning B planı olarak tutulur.
  - Ağır 7B VLM modelleri, Linux/DeepStream altyapısı ve manuel GPS homografi zorunluluğu elenmiştir.
