# SWE 417 Project-9 — Deneysel Yol Haritası & Katman Mimarisi

> **Proje:** Kavşaklarda Otomatik Trafik Olayı ve Anomali Tespiti  
> **Referans:** `Proje/Codes/docs/roadmap.md` & `tools-and-reasons.md`  
> **Durum Özeti:** `Faz 0–1 ✅` · `Faz 2 🔄 (Dedektör ✅, Tracker ⏳)` · `Faz 3–7 ⬜`

---

## 1. Katman Katman Sistem Akışı

```mermaid
flowchart TD
    L0["Katman 0 · Veri Hijyeni (Tamam) — OpenCV absdiff Donmuş Kare Filtresi + dt"]
    L1["Katman 1 · Nesne Tespiti (Tamam) — YOLO26m @ 960px (vehicle + dominant_class)"]
    L2["Katman 2 · Çoklu Takip (Devam) — ByteTrack / TrackTrack / BoT-SORT Kıyaslaması"]
    L3["Katman 3 · Kinematik — Zemin Noktası + Savitzky-Golay + Ölçek Normalizasyonu"]
    L4["Katman 4 · ROI & Yön — JSON Çokgen ROI + Otomatik Izgara Akış Haritası"]

    L5A["Katman 5A · Tekil Anomaliler — Ters Yön (wrong_way) & Ani Fren (sudden_decel)"]
    L5B["Katman 5B · İkili Etkileşim + DIP — TTC/CPA + Lokal Optical Flow & OSD (near_miss / collision)"]

    L6["Katman 6 · Mühürlü Test — 25 Test Videosu (PR-AUC, F1, FAR, Gaussian T/S, FPS)"]

    L0 --> L1 --> L2 --> L3 --> L4
    L4 --> L5A --> L6
    L4 --> L5B --> L6
```

---

## 2. Sunum Özeti: Sıradaki 5 Adım

> *"Şu ana kadar veri hijyenini (donmuş kare filtresi), 25 videoluk mühürlü test setimizi ve dedektör seçimimizi (`YOLO26m`) tamamladık. Bundan sonraki yol haritamız sırasıyla 5 adım:*
> 1. ***Çoklu araç takibi (Tracking):** Önce `ByteTrack`, `TrackTrack` ve `BoT-SORT`'u kıyaslayıp seçerek her araca kararlı ID vereceğiz ve yörüngelerini çıkaracağız.*
> 2. ***Kinematik çıkarma:** Yörüngelerdeki kutu titremesini `Savitzky-Golay` ile yumuşatıp, araç boyutuna göre ölçek-normalize ederek kamera kalibrasyonu gerekmeden hız, ivme ve yön hesaplayacağız.*
> 3. ***Kavşak ROI ve normal akış haritası:** Aktif yol bölgesini ve her şeridin normal akış yönünü çıkaracağız.*
> 4. ***Anomali tespiti (4 olay):** Tekil araç hareketinden ters yön ve ani freni; araç çifti kinematiği (`TTC`/`CPA`) + sadece aday bölgede lokal Optical Flow ve OSD ile de near-miss ve çarpışmayı ayıracağız.*
> 5. ***Final değerlendirme:** Tüm ayarları sadece 6 dev videosunda bitirdikten sonra hiç dokunmadığımız 25 mühürlü test videosunda tek seferde test edip metriklerimizi (`F1`, `PR-AUC`, `FAR`, `FPS`) raporlayacağız."*

### Akılda Tutulacak 5 Anahtar Kelime (Sırasıyla)
1. **Takip & Yörünge** *(Tracker seçimi → ID'li izler)*
2. **Temiz Hız / İvme** *(Filtreleme + ölçek normalizasyonu)*
3. **ROI & Normal Yön** *(Kavşak sınırı + şerit akışı)*
4. **4 Anomali + Lokal DIP** *(Tekil: ters yön, ani fren · İkili + Lokal Optical Flow/OSD: near-miss, çarpışma)*
5. **25 Mühürlü Test** *(Veri sızıntısı olmadan final ölçüm)*

---

## 3. Faz ve Katman Yol Haritası (Araç & Metot Planı)

| Faz / Katman | Durum | Amaç (Kısa) | Planlanan Araç & Metotlar |
| :--- | :---: | :--- | :--- |
| **Faz 0 · Altyapı** | ✅ | İzole ortam & proje iskeleti | `dip-project` Conda (Python 3.12), `device: "auto"` (`CUDA/MPS/CPU`), `configs/default.yaml` |
| **Faz 1 · Katman 0** | ✅ | Veri toplama & veri hijyeni | `6` Dev + `25` Mühürlü Test videosu (`ground_truth.csv`), `src/preprocess.py` (`cv2.absdiff` donmuş kare filtresi + gerçek `dt`) |
| **Faz 2 · Katman 1–2** | 🔄 | Araç tespiti & ID takibi | **Dedektör (✅):** `YOLO26m @ 960px` (`car, motorcycle, bus, truck`)<br>**Tracker (⏳):** `ByteTrack` vs `TrackTrack` vs `BoT-SORT` kıyaslaması |
| **Faz 3 · Katman 3** | ⬜ | Gürültüsüz hız & ivme çıkarma | **Zemin temas noktası**, kısa boşluk **enterpolasyonu**, **5-kare Medyan + Savitzky-Golay** (`SciPy`), **kutu boyutuna göre ölçek normalizasyonu** |
| **Faz 4 · Katman 4** | ⬜ | Kavşak sınırı & normal trafik yönü | `OpenCV` **JSON Çokgen ROI** (park/yol dışı eleme) + **Otomatik Uzamsal Izgara Akış Haritası** (`NumPy`) |
| **Faz 5 · Katman 5A** | ⬜ | Tekil araç anomalileri | **Ters Yön:** Şerit yönüne ters açı (kosinüs) + süreklilik + çoğunluk oylaması<br>**Ani Fren:** Hareketli araç + sert negatif ivme + bağıl hız düşüşü |
| **Faz 6 · Katman 5B** | ⬜ | İkili etkileşim + Lokal DIP doğrulama | **Kinematik:** Yakınsama + **TTC** + **CPA** + olay sonrası takip<br>**Lokal DIP:** Yalnızca aday kutuda **Farnebäck Optical Flow** + **Lokal OSD** + kenar/gradyan değişimi |
| **Faz 7 · Katman 6** | ⬜ | Mühürlü test & sunum çıktıları | `25` test videosu (tek seferlik), `Precision/Recall/F1`, `PR-AUC`, `FAR`, `Gaussian T/S`, `FPS`, `supervision` + `OpenCV` demo videoları |

---

## 4. Hangi İş İçin Hangi Yöntem? (Hızlı Eşleştirme)

| Hedef Görev / Anomali | Kullanılacak Temel Yöntemler |
| :--- | :--- |
| **Donmuş Kare Temizliği** | `OpenCV cv2.absdiff` (320px gri ton, eşik `0.02`) + gerçek zaman adımı `dt` |
| **Araç Tespiti & Takibi** | `YOLO26m @ 960px` + kıyaslamadan seçilecek tracker (`ByteTrack` / `TrackTrack` / `BoT-SORT`) |
| **Perspektifsiz Hız / İvme** | Zemin temas noktası + `Savitzky-Golay` türevi + araç boyutuyla ölçek normalizasyonu *(GPS kalibrasyonu gerektirmez)* |
| **Ters Yön (`wrong_way`)** | Araç yön vektörü ↔ ROI / otomatik ızgara baskın yönü karşılaştırması + çoğunluk oylaması |
| **Ani Yavaşlama (`sudden_decel`)** | Ölçek-normalize sert negatif ivme + kısa pencere bağıl hız düşüş oranı |
| **Kıl Payı (`near_miss`)** | Yakınsayan hız + düşük `TTC` / `CPA` + ani fren/manevra + **olay sonrası yola devam** |
| **Çarpışma (`collision`)** | Kutu örtüşmesi + ani ivme/yön şoku + **Lokal Farnebäck Optical Flow** patlaması + **Lokal OSD** (şekil bozulması) + duruş/savrulma |

---

## 5. Kilit Tasarım İlkeleri (Sunumluk 3 Not)

- **Sıfır Data Leakage:** Tüm ayarlar yalnızca `6` geliştirme videosunda (`data/dev/`) yapılır; `25` orijinal test videosu (`data/test_25/`) Faz 7'ye kadar mühürlüdür.
- **Eğitimsiz & Kamera Bağımsız:** Ek kaza sınıflandırma eğitimi veya manuel Google Maps kalibrasyonu gerektirmez; farklı CCTV açılarında ve `CUDA/MPS/CPU` üzerinde çalışır.
- **Hibrit DL + Klasik DIP:** Derin öğrenme yalnızca nesne tespitinde (`YOLO26`) kullanılır; filtreleme, kinematik, ROI, lokal Optical Flow ve OSD tamamen klasik görüntü işleme ve sinyal analizine dayanır.




