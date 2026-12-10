# SWE 417 — Project-9: 4 Akademik Makale Okuma Rehberi (`paper-reading-guide.md`)

> **Amaç:** `Proje/Project-related-docs/` altındaki 4 akademik makale toplam **54 sayfadır**. Bu rehber, ekip arkadaşlarının makalelerin içinde kaybolmadan **yalnızca projemizi doğrudan ilgilendiren ~14 kritik sayfayı ~30 dakikada** okumasını ve hangi bölümleri neden atlayıp elediğimizi net biçimde kavramasını sağlar.  
> **Doğrulama:** Aşağıdaki tüm PDF sayfa numaraları (1'den başlayan PDF sayfa sırası), bölüm başlıkları, tablo, şekil ve denklem numaraları 4 PDF dosyasının kendisinden birebir doğrulanmıştır.  
> **Tamamlayıcı Doküman:** 4 makalenin araç/mimari kıyaslama tablosu için bkz. [tools-and-reasons.md](tools-and-reasons.md).

---

## Önerilen Okuma Sırası (Toplam ~30 Dakika)

| Sıra | PDF Dosyası (`Proje/Project-related-docs/`) | Toplam Sayfa | Okunacak Kritik Sayfalar | Tahmini Süre | Projemizdeki Ana Rolü |
|---:|---|---:|---|---:|---|
| **1** | `ACCIDENT-DATASEt.pdf` *(Picek et al., CVPRW)* | 10 | **s. 1, 3, 5, 6, 7** | ~10 dk | **Birincil referans:** Donmuş kare temizliği, `YOLO+ByteTrack`, `Farnebäck Optical Flow + OSD`, $\mathcal{T}/\mathcal{S}$ metrikleri |
| **2** | `Real-Time Accident Detection in Traffic.pdf` *(Ghahremannezhad et al., 2022)* | 6 | **s. 2, 4, 5** | ~6 dk | 3 aşamalı modüler mimari, $f$-kare hız yumuşatma, **olay sonrası takip**, `DR/FAR/FPS` |
| **3** | `An_integrated_framework_..._highway_surveillance_videos.pdf` *(Tan et al., ICTTE 2025)* | 6 | **s. 2, 3, 4–5** | ~5 dk | İz/güven filtresi (`L_min`, `ave_conf`), yön kararında **çoğunluk oylaması** & Otsu fikri; neden ham piksel eşiklerini eledik |
| **4** | `Landmark-Based Features for Vehicle Trajectory Anomaly Detection.pdf` *(Cleju & Catargiu, Sensors 2026)* | 32 | **s. 7, 11–12, 16–17, 25** | ~8 dk | Zemin temas noktası, kısa boşluk enterpolasyonu, **ROC-AUC vs. PR-AUC** tuzağı; neden tam ROI kırpmasını reddettik |

---

## Makale 1 (Önce Bunu Oku) — `ACCIDENT-DATASEt.pdf`

- **Künye:** L. Picek, M. Čermák, M. Hanzl, V. Čermák — *"ACCIDENT: A Benchmark Dataset for Vehicle Accident Detection from Traffic Surveillance Videos"* (CVPR Workshop, bildiri ss. 685–694 | **10 PDF sayfası**)
- **Neden en önemli makalemiz?** Sabit CCTV zorluklarını, donmuş kare temizliğini (`Katman 0`), `YOLO + ByteTrack` taban çizgisini (`Faz 2`) ve `Farnebäck Optical Flow + OSD` füzyonunu (`Faz 6`) doğrudan bu makaleden alıyoruz.

### ✅ Mutlaka Oku (Projemize Aldıklarımız)
| PDF Sayfa | Bölüm / Şekil / Tablo | Ne Anlatır & Bizde Nereye Girer? |
|---:|---|---|
| **s. 1** | `1. Introduction` (sağ sütun, satır 11–15) | Dashcam ile sabit CCTV arasındaki farkları (düşük çözünürlük, sıkıştırma artığı, örtüşme, gece) özetler → **Ara sunum problem tanımı**. |
| **s. 3** | `3.1 Data Preprocessing` — `Screening` & **`Frame deduplication`** (sağ sütun, satır 9–13) | Kodlama hatası kaynaklı donmuş/tekrarlı karelerin temizlenmesi gerektiğini söyler → **`src/preprocess.py` (Katman 0)** çıkış noktamız! *(Not: Makale `ffmpeg` ile klipleri kısalttığı için biz çalışma zamanı `cv2.absdiff + dt` geliştirdik.)* |
| **s. 5** | `5.1–5.4 Evaluation Metrics` (Dipnot 3, Denk. 1–6) | `t = frame / fps` dönüşümü ve belirsizliğe duyarlı Gaussian Zamansal ($\mathcal{T}$) + Uzamsal ($\mathcal{S}$) metrikler → **Faz 7 değerlendirme**. |
| **s. 6** | `6. Baselines` (`Object tracklets`) & `6.1 Temporal Localization` (`OSD` + `Optical Flow`) | Sabit CCTV'de `YOLO + ByteTrack` (`NMS IoU=0.7`), 5-kare medyan filtre, **Object Size Dynamics (OSD)** ve OpenCV **Farnebäck Optical Flow** (`M_t`) → **Faz 2, Faz 3, Faz 6**. |
| **s. 7** | `7. Results` — **`Table 3`** | **`OF + OSD`** birleşiminin (`0.287`) tekil `OF` (`0.266`) ve `OSD` (`0.259`)'den daha iyi olduğunu deneysel kanıtlar → **Faz 6 çoklu ipucu füzyonu**. |

### ⚠️ Göz At & Eleme Sebebini Bil (Hoca Sorarsa)
| PDF Sayfa | Bölüm / Tablo | Neden Almadık? |
|---:|---|---|
| **s. 6–8** | `Zero-shot VLM`, `Table 3`, **`Table 4`** (s. 8) | `Qwen2.5-VL-7B` ve `Molmo-7B` 4 GB VRAM'e sığmaz, çok yavaştır ve `Table 4`'te çarpışma sınıflandırmasında çoğunluk sınıfı baseline'ının (`0.335`) bile altında kalmıştır (`0.115`–`0.271`). |
| **s. 6–7** | `6.1` (Global OF/OSD) & `6.2` (`Bounding-box heuristic`, s. 7) | Tüm kare ortalamalı global OF kalabalık kavşakta tek aracı ayıramaz; naif en yakın 2D kutu çifti (`0.273`) kör görüntü merkezini (`0.250`) zar zor geçer → Biz **lokal aday bölge OF** ve **yakınsayan kinematik (TTC/CPA)** kullanacağız. |

### ⏭️ Gönül Rahatlığıyla Atla
- **s. 2** (`Related Work` literatür listesi), **s. 3–4** (`3.2 Synthetic Dataset / CARLA`, `4. Benchmarks & Data Splits`), **s. 9–10** (`References`).

---

## Makale 2 — `Real-Time Accident Detection in Traffic.pdf`

- **Künye:** H. Ghahremannezhad, H. Shi, C. Liu — *"Real-Time Accident Detection in Traffic Surveillance Using Deep Learning"* (`arXiv:2208.06461v1`, 2022 | **6 PDF sayfası**)
- **Neden okuyoruz?** Temiz 3 aşamalı boru hattı (`Detect → Track → Conflict Analysis`), hız yumuşatma ve **`near_miss` ile `collision` ayrımında hayati olan olay sonrası takip (*post-conflict tracking*)** fikri için.

### ✅ Mutlaka Oku (Projemize Aldıklarımız)
| PDF Sayfa | Bölüm / Şekil / Tablo | Ne Anlatır & Bizde Nereye Girer? |
|---:|---|---|
| **s. 2** | `II. Methodology` — **`Fig. 1`** | Tüm sistemin görsel akış şeması (`Detect -> Track -> Conflict -> Report & keep track of road-users involved`) → **Genel mimari + Faz 6 olay sonrası takip**. |
| **s. 4** | `II-C. Accident Detection` (sol sütun alt + sağ sütun orta) | $f$-karelik pencerede kutu merkezi ortalaması ile **hız yumuşatma** ve **durağan/yavaş araç filtresi** → **Faz 3 & Faz 5** tasarımına temel fikir. |
| **s. 5** | `III. Experiments` — `Eq. (12)` & **`Table I`** | `DR` (Detection Rate), `FAR` (False Alarm Rate) ve `FPS` metrikleri; olay sonrası takibin vurgulanması → **Faz 7 raporlama**. |

### ⚠️ Göz At & Eleme Sebebini Bil (Hoca Sorarsa)
| PDF Sayfa | Bölüm / Denklem | Neden Almadık? |
|---:|---|---|
| **s. 2–3** | `II-A` (`YOLOv4`, `Fig. 2`) & `II-B` (`Eqs. 3–8`) | `YOLOv4` eskidi (`YOLO26` çok daha güçlü). Özel 4-ipuçlu tracker'daki `Eq. (3)` RGB histogram gece/far parlamasına duyarlıdır; üstelik `Eq. (8)` basım hatalıdır ($w_a C_{i,j}^A$ iki kez yazılmış). |
| **s. 4** | `II-C` — **`Fig. 3`**, `Eq. (9)–(10)` (Google Maps $\mathbf{H}^{-1}$ & Haversine) | Her kamera için Google Maps'ten manuel GPS noktası gerektirir; bizim 25 farklı kalibrasyonsuz CCTV kameramızda GPS yok → Biz **araç boyutuna göre ölçek-normalize kinematik** kullanıyoruz. |
| **s. 4** | `II-C` — **`Eq. (11)`** (Yaklaşma açısı $\theta$) | Yalnızca kavşak yan darbesi (*side-impact*) için ilk-son nokta eğimiyle çalışır; arkadan çarpma, kafa kafaya çarpma, ters yön ve tekil ani freni kaçırır. |

### ⏭️ Gönül Rahatlığıyla Atla
- **s. 1** (`Introduction`), **s. 3** (`Fig. 2` YOLOv4 mimari diyagramı), **s. 6** (`Conclusion` & `References`).

---

## Makale 3 — `An_integrated_framework_..._highway_surveillance_videos.pdf` (`ITS-TrafAno`)

- **Künye:** X. Tan, G. Chen, W. Guo, X. Wu, Z. Ye, X. Zhang — *"An Integrated Framework for Detection and Geolocation of Traffic Anomalies in Highway Surveillance Videos"* (ICTTE 2025 | **6 PDF sayfası**)
- **Neden okuyoruz?** Takipçi gürültüsünü temizleme kuralları (`L_min`, `ave_conf`), yön kararında **çoğunluk oylaması (*majority voting*)** ve gözetimsiz yön kümeleme fikri için.

### ✅ Mutlaka Oku (Projemize Aldıklarımız)
| PDF Sayfa | Bölüm / Şekil | Ne Anlatır & Bizde Nereye Girer? |
|---:|---|---|
| **s. 2** | `2.1 Overview` — **`Figure 1`** | Uçtan uca akış diyagramı (`YOLOX -> SORT -> Temporal Event Recognition -> Geolocation`). |
| **s. 3** | `2.3.2 Anomaly Event Recognition Strategy` | • **Minimum iz uzunluğu (`L_min`)** ve **ortalama güven (`ave_conf > 0.5`)** filtresi + **çift segment doğrulaması** → **Faz 3/5 gürültü filtresi**.<br>• **Otsu ile gözetimsiz yön kümeleme** (otoyolda 2 baskın akış yönü) → **Faz 4 kavşak uzamsal ızgara yön haritasına** ilham. |
| **s. 3–4** | `2.4.2 Trajectory Generation` (s. 3 alt – s. 4 üst) | Seyahat yönü (`dir_k`) kararında gürültüyü bastıran **çoğunluk oylaması (*majority voting*)** → **Faz 5 ters yön (`wrong_way`)** kuralı. |

### ⚠️ Göz At & Eleme Sebebini Bil (Hoca Sorarsa)
| PDF Sayfa | Bölüm / Tablo / Şekil | Neden Almadık? |
|---:|---|---|
| **s. 3** | `2.3.2` (Piksel eşikleri) | `< 10 pixels/frame`, `< 1.2 pixels/frame`, `< 5000 pixels²` gibi **ham piksel eşikleri** çözünürlüğe ve kamera uzaklığına bağımlıdır; ayrıca "duran araç" kuralı kırmızı ışıklı kavşaklarda sürekli yanlış alarm üretir. |
| **s. 3 & 4** | `2.3.1` (`SORT`) & `3.1 / 3.4` (`YOLOX` BDD100K gündüz) | Sadece gündüz eğitilmiş `YOLOX` gece CCTV'de düşer; sade `SORT` çarpışma/örtüşmede ID koparır. |
| **s. 3 & 5** | `2.4.1` (4-nokta DLT) & `3.4 Coordinate Transformation`, **`Figure 4`** (s. 5) | Ortalama **`9.04 ± 4.80 m`** coğrafi konum hatası (65 nokta) — bu hata payı kavşak içi `near_miss` ve şerit ayrımı için çok kabadır. |

### ⏭️ Gönül Rahatlığıyla Atla
- **s. 1** (`Introduction`), **s. 4** (`3.2–3.3` detaylar, `Figure 2`), **s. 6** (`References`).

---

## Makale 4 — `Landmark-Based Features for Vehicle Trajectory Anomaly Detection.pdf` (`TrafAlert`)

- **Künye:** N. Cleju, C. Catargiu — *"Landmark-Based Features for Vehicle Trajectory Anomaly Detection from Traffic Video in Urban Intersections—A Case Study"* (*Sensors* 2026, 26, 3027 | **32 PDF sayfası**)
- **Neden bu kadar uzun ve nereden okumalı?** 32 sayfanın büyük kısmı `LDF`/`Fixed-MiPo` tablosal istatistikleri ve 30 veri seti kıyaslamasıdır. **Sadece aşağıdaki 5–6 sayfayı okuman fazlasıyla yeterlidir!**

### ✅ Mutlaka Oku (Projemize Aldıklarımız)
| PDF Sayfa | Bölüm / Şekil / Tablo | Ne Anlatır & Bizde Nereye Girer? |
|---:|---|---|
| **s. 11–12** | `2.4` — **`Figure 3`** (s. 11), `Step 2` (s. 11), `Step 3–4` (s. 12) | • **Zemin temas noktası:** Eğimli CCTV'de bbox merkezi yerine **%50 genişlik, alttan %10 yükseklik** noktası kullanımı.<br>• **Kalman yumuşatma** + **kısa boşluk enterpolasyonu** (boşlukların `%89.8`'i `< 0.25 sn` / `≤ 6 kare`) → **Faz 3 yörünge temizleme**. |
| **s. 13** | `2.4` — **`Figure 5`** | Enterpolasyon öncesi ve sonrası kopuk yörünge yamalamasının net görseli. |
| **s. 16–17** | `3. Results` (giriş paragrafları) | Dengesiz trafik anomalisi verilerinde (`%1.52` anomali oranı) **ROC-AUC yerine neden PR-AUC** kullanılması gerektiğinin teorik gerekçesi → **Faz 7 değerlendirme disiplini**. |
| **s. 25** | `3.7` — **`Table 8`** *(Çok Çarpıcı!)* | Aynı modelde `ROC-AUC = 0.919` gibi çok yüksek görünürken gerçek **`PR-AUC = 0.163`, `F1 = 0.237`** çıktığını kanıtlayan tek tablo! Hocaya neden PR-AUC/F1 raporladığımızın doğrudan kanıtı. |

### ⚠️ Göz At & Eleme Sebebini Bil (Hoca Sorarsa)
| PDF Sayfa | Bölüm / Tablo | Neden Almadık? |
|---:|---|---|
| **s. 7** | `2.2.2 Landmark-Based Distance Features` | **Unsigned LDF yön körüdür** (*direction-blind*): bir araç şeritte ters yöne gitse bile aynı mesafe vektörünü üretir! Ayrıca zaman damgası kullanmadığı için çarpışma, ani fren ve near-miss'i **hiç tespit edemez**. |
| **s. 10–11** | `2.4` — **`Table 1`** (`DeepStream / Savant-AI / YOLOv7x / NvDCF / Tesla V100`) | Ağır Linux/kurumsal sunucu altyapısı gerektirir; Windows + lokal RTX 3050 Ti / CPU ortamımıza uygun değil. |
| **s. 12 & 24** | `2.4 Step 5` (s. 12) & `Table 7` (s. 24) | Giriş-çıkış ROI kırpması 11.573 aracın yalnızca 5.378'ini tutup **`%53.5`'ini çöpe atar** — kavşak ortasında **kaza yapıp duran araç çıkış bölgesine ulaşamadığı için silinir!** |
| **s. 16 & 22** | `Table 3` & `Table 6` (`PyOD`: GMM, ABOD, KNN, LOF) | Aynı kameradan binlerce normal eğitim yörüngesi gerektirir; bizim 15 sn'lik test kliplerimizde her kamerada sadece ~5–30 araç vardır. |

### ⏭️ Gönül Rahatlığıyla Atla (25+ Sayfa Tasarruf!)
- **s. 2–6** (`Related Work`, `MiPo` geçmişi), **s. 8–10** (`LDF`/`Fixed-MiPo` algoritma ve landmark yerleştirme detayları), **s. 17–23** (`3.1–3.5` 30 veri seti istatistikleri, t-SNE/LDA/MANOVA), **s. 27–32** (`Appendix A` kamera lens matrisi, Wilcoxon tablosu ve `References`).

---

## Faz Bazlı Hızlı Başvuru Haritası ("Hangi Fazda Hangi Sayfayı Aç?")

| Projemizdeki Faz | Açılacak Makale & Kesin PDF Sayfası |
|---|---|
| **Faz 1 — Katman 0 (`src/preprocess.py`)** | `ACCIDENT` **s. 1** (CCTV zorlukları), **s. 3** (`3.1 Frame deduplication` & `Screening`), **s. 5** (Dipnot 3: `t = f/fps`) |
| **Faz 2 — Dedektör & Tracker (`YOLO26 + Tracker`)** | `ACCIDENT` **s. 6** (`Object tracklets`: `YOLO + ByteTrack`, `IoU=0.7`) \| `Real-Time` **s. 2** (`Fig. 1`) \| `ITS-TrafAno` **s. 3** (`2.3.1`) |
| **Faz 3 — Yörünge Temizleme & Kinematik** | `TrafAlert` **s. 11–13** (zemin noktası, Kalman, kısa boşluk enterpolasyonu, `Fig. 5`) \| `Real-Time` **s. 4** ($f$-kare hız yumuşatma) \| `ITS-TrafAno` **s. 3** (`L_min`, `ave_conf`) |
| **Faz 4–5 — ROI, Ters Yön & Ani Yavaşlama** | `ITS-TrafAno` **s. 3–4** (Otsu yön kümeleme, `majority voting`) \| `TrafAlert` **s. 7 & 12** (neden unsigned LDF ve tam ROI kırpması kullanmıyoruz) |
| **Faz 6 — Near-Miss, Çarpışma & Lokal Optical Flow** | `ACCIDENT` **s. 6–7** (`6.1 OSD + Farnebäck OF`, `Table 3`) \| `Real-Time` **s. 2 & 4–5** (`Fig. 1` olay sonrası takip, `Sec. II-C`) |
| **Faz 7 — 25 Test Videosu Değerlendirme Metrikleri** | `ACCIDENT` **s. 5** ($\mathcal{T}/\mathcal{S}$ Gaussian metrikleri) \| `TrafAlert` **s. 16–17 & 25** (`Table 8` ROC-AUC vs PR-AUC tuzağı) \| `Real-Time` **s. 5** (`Eq. 12` DR/FAR/FPS) |
