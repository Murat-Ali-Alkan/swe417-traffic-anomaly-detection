# Highway Traffic Anomaly Detection & Geolocation — Hızlı Cheatsheet

> **Kaynak:** `Proje/Project-related-docs/An_integrated_framework_for_detection_and_geolocation_of_traffic_anomalies_in_highway_surveillance_videos.pdf` *(Tan et al., ICTTE 2025)*

## 1. Makale Özeti (Tek Bakışta)

| Özellik | Detay |
| :--- | :--- |
| **Nedir?** | Otoyol (*highway*) sabit CCTV videolarında trafik anomalilerini hem **tespit eden** hem de **gerçek coğrafi konuma** (harita, yön, kilometre taşı) haritalayan bütünleşik sistem |
| **3 Hedef Anomali** | 1) **Duran Araç** (*Stopped Vehicle*) · 2) **Trafik Sıkışıklığı** (*Congestion*) · 3) **Yaya Varlığı** (*Pedestrian Presence*) |
| **Veri Setleri** | **Eğitim:** BDD100K gündüz (`18.000` eğitim + `2.000` doğrulama)<br>**Test:** Çin/Hubei otoyolundan **2.052 kısa klip** (`~5 sn`, gündüz, `860×640`; yalnızca `%4.2`'si anomalili — yüksek dengesizlik) |
| **Çıktı** | Olay türü + gerçek dünya enlem/boylamı + **gidiş/geliş yönü** + **kilometre taşı (*milepost*)** |

---

## 2. Sistem Akışı (4 Aşamalı Pipeline)

```mermaid
flowchart LR
    V["Kısa CCTV Klibi (~5 sn)"] --> D["1. Nesne Tespiti (YOLOX)"]
    D --> T["2. Çoklu Takip (SORT: Kalman + Hungarian)"]
    T --> R["3. Kural Tabanlı Olay Tanıma (Duran Araç / Sıkışıklık / Yaya)"]
    R --> G["4. Coğrafi Eşleme (4-Nokta DLT + Yol Merkez Çizgisi)"]
    G --> O["Harita Konumu + Yön + Kilometre Taşı"]
```

![Bütünleşik Sistem Mimarisi](../images/integrated-freamwork-architecture.png)

---

## 3. Dört Ana Modül Özeti

| Aşama | Amaç | Kullanılan Yöntem | Öne Çıkan Özellik |
| :--- | :--- | :--- | :--- |
| **1. Object Detection** | Karelerdeki araç, yaya ve işaretleri bulma | `YOLOX` (BDD100K gündüz ile eğitilmiş) | Hız/doğruluk dengesi iyi; sokak verisinden otoyol CCTV'ye genellenir |
| **2. Multi-Object Tracking** | Ardışık karelerdeki tespitleri birleştirip iz çıkarma | `SORT` (`Kalman Filter` + `Hungarian` + `IoU`) | Hafif ve düşük donanımda gerçek zamanlı çalışır |
| **3. Anomaly Recognition** | İzlerin hareket istatistiklerinden 3 otoyol anomalisini ayırma | Eşikli **kural tabanlı filtreleme** + yön kümeleme (`Otsu`) | Ek anomali eğitimi gerektirmez; nadir olaylarda yüksek doğruluk |
| **4. Geospatial Mapping** | Piksel konumunu haritaya, yöne ve kilometre taşına çevirme | **4-Nokta Perspektif Dönüşümü (DLT)** + **Yol Merkez Çizgisi** | Kameranın teknik kalibrasyonu olmadan (*non-metric*) gerçek konum üretir |

---

## 4. Kullanılan Metotlar (Hap Tanımlar)

| Metot / Kural | Ne İşe Yarar? (Kısa Tanım) |
| :--- | :--- |
| **`YOLOX` (Nesne Tespiti)** | Her karede araç, yaya ve trafik nesneleri için kutu, sınıf ve güven skoru üretir. |
| **`SORT` (`Kalman + Hungarian`)** | **Kalman filtresi** nesnenin sonraki konumunu tahmin eder; **Hungarian algoritması** tahminlerle yeni kutuları `IoU` örtüşmesine göre eşleştirip sürekli iz (*tracklet*) oluşturur. |
| **Duran Araç Kuralı (*Stopped Vehicle*)** | Minimum iz uzunluğunu (`Lmin`) aşan araçlarda tam ve alt segmentler çift kontrol edilir; düşük hız (`< 10 px/kare`), başlangıç–bitiş kutu örtüşmesi ve yüksek güven varsa duran araç sayılır. |
| **Trafik Sıkışıklığı Kuralı (*Congestion*)** | Araç sayısı eşiği (`30`) aşınca araç yönleri **Otsu yöntemi** ile 2 baskın otoyol yönüne bölünür; bir yönde düşük ortalama hız (`< 1.2 px/kare`) + geniş ve sabit araç kümesi alanı varsa yön bazlı sıkışıklık bildirilir. |
| **Yaya Varlığı Kuralı (*Pedestrian Presence*)** | `5` kareden uzun yaya izlerinde düşük hız, yüksek örtüşme, yüksek güven ve makul kutu alanı koşulları sağlanırsa yaya ihlali raporlanır. |
| **Perspektif Dönüşümü (`IMG–GEO` 4 Nokta)** | Görüntüden seçilen **4 referans nokta** yüksek çözünürlüklü haritadaki enlem/boylam karşılıklarıyla eşleştirilir (DLT); böylece piksel koordinatları yer düzlemine taşınır. |
| **Yol Merkez Çizgisi & Çoğunluk Oylaması** | Haritaya taşınan izler dijital yol merkez çizgisine yansıtılarak **kilometre taşı** ve **yön** (*upstream/downstream*) bulunur; gürültüye karşı yön kararında **çoğunluk oylaması** yapılır. |

---

## 5. Değerlendirme Metrikleri ve Sonuçlar

| Görev | Metrik | Sonuç |
| :--- | :--- | :--- |
| **Nesne Tespiti** | `mAP@0.5` *(BDD100K doğrulama)* | **`0.683`** |
| **Anomali Tanıma (Genel)** | **Precision / Recall** *(Confusion Matrix)* | **`%92.50` / `%85.06`** *(Duran: `%92.3`/`%92.3` · Sıkışıklık: `%100`/`%78.8` · Yaya: `%82.1`/`%82.1`)* |
| **Coğrafi Konum Doğruluğu** | Gerçek vs. tahmin arası **Öklid hatası (metre)** | **`9.04 ± 4.80 m`** *(65 kontrol noktası)* |

**Kilit Notlar (Artı / Sınır):**
- **Artı:** Çok dengesiz gerçek veride (`%4.2` anomali) yüksek doğruluk yakalar; olayı sadece pikselde değil harita konumu, yön ve kilometre taşıyla raporlar.
- **Sınır:** Yalnızca **gündüz** ve **otoyol** odaklıdır (kavşak kırmızı ışıklarında "duran araç" kuralı yanlış alarm verir; `~9 m` konum hatası kavşak çarpışma/near-miss için kabadır).
