# ACCIDENT Dataset — Hızlı Cheatsheet

> **Kaynak:** `Proje/Project-related-docs/ACCIDENT-DATASEt.pdf` *(Picek et al., CVPR Workshop)*

## 1. Veri Seti Özeti (Tek Bakışta)

| Özellik | Detay |
| :--- | :--- |
| **Nedir?** | Sabit **CCTV** trafik kameralarından kaza tespiti için benchmark veri seti |
| **İçerik** | **2.027 Gerçek** (CCTV, düşük kalite/kapanma/hava zorlukları) + **2.211 Sentetik** (CARLA simülasyonu; ekstra 2B/3B kutu, segmentasyon ve takip etiketli) |
| **5 Kaza Sınıfı** | `head-on` (kafa kafaya), `rear-end` (arkadan), `t-bone` (yandan/T), `sideswipe` (sürtme), `single-vehicle` (tek araç) + **`rollover`** (devrilme etiketi) |
| **Donmuş Kare Sorunu** | Encoding hatalarından oluşan tekrarlı/donmuş kareler (**Frame Deduplication**), kare sırası bozulmadan `ffmpeg` filtresiyle temizlenir |

---

## 2. Sistem Akışı (3W Yaklaşımı)

```mermaid
flowchart LR
    V["CCTV Video"] --> P["Ön İşleme (Donmuş Kare Temizleme)"]
    P --> T["Araç Tespiti & Takip (YOLO11x + ByteTrack)"]
    T --> W1["1. WHEN (Zaman Tespiti)"]
    P --> W1
    W1 --> W2["2. WHERE (Konum Tespiti)"]
    W2 --> W3["3. WHAT (Kaza Türü)"]
```

---

## 3. 3W Benchmark Özeti

| 3W Görevi | Ne Tespit Edilir? | Kullanılan Baseline Metotlar | Nasıl Ölçülür? |
| :--- | :--- | :--- | :--- |
| **1. When** *(Temporal Localization)* | Kazanın gerçekleştiği **an** (ilk temas saniyesi) | `OSD`, `Optical Flow (OF)`, `OF + OSD` ensemble, Zero-shot VLM (`Molmo-7B`, `Qwen2.5-VL-7B`) | Yumuşak zaman yakınlığı (Gaussian) |
| **2. Where** *(Spatial Localization)* | Kazanın kare içindeki **noktası** (merkez koordinatı) | `Bounding-box Heuristic` (en yakın 2 aracın orta noktası), Zero-shot VLM | Yumuşak mesafe yakınlığı (2B Gaussian) |
| **3. What / Why** *(Collision Type)* | Çarpışmanın **türü** (5 sınıftan biri) | Zero-shot VLM, `DINOv2` & `SigLIP2` (sentetik veriyle *Linear Probing*) | Top-1 Doğruluk (Accuracy) |

---

## 4. Kullanılan Metotlar (Hap Tanımlar)

| Metot / Araç | Ne İşe Yarar? (Kısa Tanım) |
| :--- | :--- |
| **Frame Deduplication (`ffmpeg`)** | Videodaki donmuş/tekrarlı kareleri sahne değişim eşiğiyle atar; yerel FPS ve çözünürlüğü korur. |
| **Object Detection (`YOLO11x`)** | Karelerdeki araçları (`car`, `bus`, `truck`) bulur (`conf: 0.15`, `NMS IoU: 0.7`). Uzun kenar ≤ 750 px ise `640 px`, büyükse `1280 px` ölçekle çalışır. |
| **Object Tracking (`ByteTrack`)** | Tespit edilen araçları kareler boyunca takip edip kararlı izler (*tracklet*) çıkarır (`IoU: 0.7`, tampon: `30 kare`). |
| **Object Size Dynamics (OSD)** | Her karedeki araç kutularının toplam alanını takip eder. Çarpışmada kutular üst üste binip birleştiği/değiştiği için sinyaldeki ilk ani kırılma kaza anı seçilir. |
| **Optical Flow (OF)** | Ardışık kareler arasındaki piksel hareket hızını (OpenCV yoğun optik akış) ölçer. Çarpışmadaki ani hız/savrulma patlaması kaza anı olarak yakalanır. |
| **OF + OSD Ensemble** | İki yöntemin tekil hatalarını (OSD'de kaçan araç, OF'de arka plan gürültüsü) azaltmak için buldukları saniyelerin ortalamasını alır. |
| **Bounding-box Heuristic (Where)** | Çarpışma anında kapanma/ölçek değişimi olsa bile iki aracın kutu merkezleri birbirine yaklaşır; Öklid mesafesi en küçük 2 aracın orta noktası kaza yeri seçilir. |
| **Zero-shot VLM (`Molmo-7B`, `Qwen2.5-VL-7B`)** | Kaza verisiyle eğitilmeden doğrudan prompt ile çalışır *(When: 0.5 sn'de bir "Kaza var mı?", Where: "Kazayı işaretle", What: "Kaza türü ne?")*. |
| **DINOv2 / SigLIP2 (Sim → Real)** | Hazır görsel modellerden özellik çıkarıp yalnızca sentetik verilerle basit bir doğrusal sınıflandırıcı (*linear probe*) eğitir, gerçek CCTV'de test eder. |

---

## 5. Kilit Sonuçlar (Tek Cümlelik Notlar)

- **When (En zor görev):** Hem klasik yöntemler (`OF + OSD`) hem VLM'ler insan performansının (`0.98`) çok gerisinde (en iyi: `Molmo-7B` `0.34`, `OF + OSD` `0.29`).
- **Where:** Anlamsal bağlamı anlayan VLM'ler (`Molmo-7B` `0.60`), basit araç yakınlığı kuralını (`0.34`) açık ara geçiyor.
- **What:** Sıfır-atış VLM'ler yetersiz; sentetik veriyle eğitilen `DINOv2` / `SigLIP2` belirgin şekilde daha başarılı (`~0.44–0.47`).
- **Zincirleme Hata (End-to-End):** Zaman tahmini (`When`) şaştığında sonraki adımlar yanlış kareye baktığı için doğruluk düşüyor.
