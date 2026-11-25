# Real-Time Accident Detection in Traffic Surveillance — Hızlı Cheatsheet

> **Kaynak:** `Proje/Project-related-docs/Real-Time Accident Detection in Traffic.pdf` *(Ghahremannezhad et al., 2022)*

## 1. Makale Özeti (Tek Bakışta)

| Özellik | Detay |
| :--- | :--- |
| **Nedir?** | Şehir içi **kavşak** CCTV kameralarında gerçek zamanlı **kaza** ve **ramak kala (*near-accident*)** tespit sistemi |
| **Çatışma Türleri** | Araç–Araç (`V2V`), Araç–Yaya (`V2P`), Araç–Bisiklet (`V2B`) — özellikle kavşaklardaki **yandan çarpışmalara (*side-impact*)** odaklanır |
| **Test Veri Seti** | YouTube'dan toplanan **29 kısa video** (`24 V2V`, `3 V2P`, `2 V2B`; `1280×720`, `30 FPS`; gece/gündüz ve farklı hava koşulları) |
| **Çalışma Hızı** | Ortalama **35 FPS** (tespit ve takip asenkron çalışır; GTX-745 GPU ile gerçek zamanlı) |

---

## 2. Sistem Akışı (3 Aşamalı Hiyerarşi)

![Sistem Mimarisi](../images/Real-time-architecture.png)

---

## 3. Üç Ana Modül Özeti

| Aşama | Amaç | Kullanılan Yöntem | Öne Çıkan Özellik |
| :--- | :--- | :--- | :--- |
| **1. Road-User Detection** | Karedeki araç, yaya ve bisikletlileri bulma | `YOLOv4` (MS COCO ön eğitimli) | Hız/doğruluk dengesi yüksek; tepeden CCTV açısına iyi genellenir |
| **2. Road-User Tracking** | Nesneleri kareler arası takip edip yörünge çıkarma | `Kalman Filter` + `Hungarian Algorithm` + **Yeni Maliyet Fonksiyonu** | Kapanma (*occlusion*), üst üste binme ve şekil değişimine dayanıklı |
| **3. Accident Detection** | Yakın çiftlerde kaza / ramak kala yakalama | Öklid mesafesi + Google Maps/Haversine hızı + Yaklaşma açısı + Ani hız düşüşü | Kaza verisiyle ek eğitim gerektirmez; kural tabanlı (*heuristic*) hareket analizi |

---

## 4. Kullanılan Metotlar (Hap Tanımlar)

| Metot / Bileşen | Ne İşe Yarar? (Kısa Tanım) |
| :--- | :--- |
| **`YOLOv4` (Nesne Tespiti)** | Her karede yol kullanıcılarını (araç, yaya, bisikletli) sınıflandırıp bounding box ile bulur. |
| **`Hungarian Algorithm` (Eşleştirme)** | Önceki karedeki izlerle yeni karedeki tespitleri toplam maliyeti en küçük yapacak şekilde birebir eşler. |
| **Yeni Maliyet Fonksiyonu (4 Kriter)** | Kapanma ve üst üste binmelerde takibi kaybetmemek için **görünüm (RGB renk histogramı)**, **boyut**, **konum** ve **IoU (örtüşme)** farklarını birlikte kullanır. |
| **`Kalman Filter` (Tahmin & Yumuşatma)** | Mevcut konum ve hızdan bir sonraki karedeki konumu tahmin eder; yörüngeyi yumuşatır ve anlık tespit edilemeyen (*missed*) nesneleri takip etmeye devam eder. |
| **Öklid Mesafesi Filtresi** | Tüm nesne çiftleri arasındaki mesafe ölçülür; yalnızca eşik değerden yakın (veya kutusu örtüşen) çiftler olası çatışma adayı olarak seçilir. |
| **Google Maps + Homografi Kalibrasyonu** | Video karesinden seçilen birkaç nokta **Google Maps** üzerindeki gerçek koordinatlarla eşleştirilir; böylece piksel konumu gerçek dünya enlem/boylamına çevrilir. |
| **Haversine ile Hız Tahmini** | Tespit hatalarını yumuşatmak için art arda belirli sayıda karedeki ortalama konumlar gerçek dünyaya taşınır; iki nokta arası km mesafesi **Haversine** ile hesaplanıp araç hızı (km/sa) bulunur. |
| **Yaklaşma Açısı & Ani Hız Düşüşü** | Yakın iki nesnenin hareket yönleri arasındaki açıya bakılır; kesişim noktasına hızlı yaklaşırken birinin veya ikisinin hızında **ani düşüş** olursa çatışma (kaza / ramak kala) raporlanır. |

---

## 5. Değerlendirme Metrikleri ve Sonuçlar

| Metrik | Kısa Tanım | Önerilen Sistem |
| :--- | :--- | :--- |
| **Detection Rate (`DR`)** | Tespit edilen çatışmaların toplam gerçek çatışma sayısına oranı | **`%93.10`** |
| **False Alarm Rate (`FAR`)** | Yanlış alarm sayısının toplam gerçek çatışma sayısına oranı | **`%6.89`** *(29 videoda 2 yanlış alarm)* |

**Kilit Notlar (Artı / Sınır):**
- **Artı:** Kaza verisiyle özel eğitim gerektirmez, **35 FPS** ile gerçek zamanlı çalışır ve kaza sonrası ilgili araçları takip etmeyi sürdürür.
- **Sınır:** Gerçek hız tahmini için her kamera açısında **Google Maps ile manuel nokta kalibrasyonu** gerekir; test seti küçük (`29` video) ve odak esas olarak kavşak **yandan çarpışmaları** üzerinedir.
