# Canlı Sunum Kod Haritası — "Hoca Sorarsa 1 Saniyede Göster"

> **Sunum Taktiği (VS Code):** Bu dosyayı sunum sırasında VS Code'da **sağ tık → Open Preview** (`Ctrl+Shift+V`) ile bir sekmede açık tutun. Hoca *"X teknolojisini nerede kullandın, göster!"* dediğinde aşağıdaki linke **tek tıkla** (veya editörde `Ctrl+Click` ile) tam o dosyanın tam o satırına zıplayabilirsiniz.
> **Hızlı Arama (`Ctrl+Shift+F`):** Her kritik kod bloğunun üstünde `[...]` etiketli Türkçe işaretçi vardır. Örneğin `OPTICAL FLOW` yazıp aradığınızda doğrudan ilgili satır çıkar.

---

## 1. Hoca Sorusu → Teknoloji → Kodda Tam Yeri

| Hoca Ne Sorabilir? | Kullandığımız Teknoloji (1 Cümle) | Kodda Tam Satır Linki | Arama Etiketi (`Ctrl+Shift+F`) |
|---|---|---|---|
| **Tüm ayarlar / eşikler nerede?** | Tek merkezi YAML ayar dosyası (kodun içine gömülü değil) | [`src/default.yaml`](../src/default.yaml) | — |
| **Donmuş/tekrarlı kareleri nasıl elediniz?** | Küçültülmüş gri kareler arası mutlak piksel farkı (`cv2.absdiff`) | [`src/preprocess.py#L49`](../src/preprocess.py#L49) | `[DONMUS KARE FILTRESI]` |
| **Object Detection & Tracking nerede?** | `YOLO26m` (`imgsz=960`, `agnostic_nms=True`) + `ByteTrack` | [`src/detect_track.py#L65`](../src/detect_track.py#L65) | `[NESNE TESPITI & TAKIP]` |
| **Araç konumunu kutunun neresinden aldınız?** | Kutu alt kenarına yakın zemin temas noktası (`y2 - 0.10*h`) + ölçek `sqrt(w*h)` | [`src/kinematics.py#L45`](../src/kinematics.py#L45) | `[ZEMIN NOKTASI & OLCEK]` |
| **Yörünge yumuşatma ve hız/ivme nasıl?** | Medyan filtre + **Savitzky-Golay** polinom filtresi (`deriv=0, 1, 2`) | [`src/kinematics.py#L63`](../src/kinematics.py#L63) | `[YUMUSATMA & HIZ-IVME]` |
| **Kamera perspektifini nasıl çözdünüz?** | Piksel hızını aracın kendi kutu boyutuna böldük (**araç boyu/sn**, `bl/s`) | [`src/kinematics.py#L79`](../src/kinematics.py#L79) | `[PERSPEKTIF NORMALIZASYONU]` |
| **Ani fren ivmesini ve hız düşüşünü nerede ölçtünüz?** | `d(speed_norm)/dt` boylamasına ivme + son `0.60 sn` bağıl hız düşüşü | [`src/kinematics.py#L92`](../src/kinematics.py#L92) | `[BOYLAMASINA IVME & HIZ DUSUSU]` |
| **Park hâlindeki araçları nasıl elediniz?** | Yaşam boyu net yer değiştirme (`<0.8 bl`) + p95 hız (`<0.25 bl/s`) | [`src/roi.py#L21`](../src/roi.py#L21) | `[PARK & KISA IZ FILTRESI]` |
| **Aktif yol maskesi / Morfoloji nerede?** | Hareketli izlerden OpenCV `cv2.morphologyEx(MORPH_CLOSE)` + `cv2.dilate` | [`src/roi.py#L52`](../src/roi.py#L52) | `[DIP MORFOLOJI]` |
| **Şeritlerin normal akış yönünü nasıl öğrendiniz?** | `scipy.spatial.cKDTree` ile **Leave-One-Track-Out (LOTO)** komşu yön oylaması | [`src/roi.py#L57`](../src/roi.py#L57) | `[LOTO AKIS ALANI]` |
| **Ters yön (`wrong_way`) kararı nerede?** | Akış kosinüsü `<= -0.50` (`~120°+`) + çoğunluk oranı + süre + parçalı ID birleştirme | [`src/anomalies.py#L62`](../src/anomalies.py#L62) | `[TERS YON KURALI]` |
| **Ani yavaşlama (`sudden_decel`) + kırmızı ışık filtresi nerede?** | Bileşik sert fren + `in_roi` + aynı yönde toplu kuyruk yavaşlama elemesi | [`src/anomalies.py#L122`](../src/anomalies.py#L122) | `[ANI YAVASLAMA & KIRMIZI ISIK FILTRESI]` |
| **Near-miss (TTC & CPA) hesabı nerede?** | İki aracın bağıl hız vektöründen en yakın geçiş süresi (`t_cpa`) ve mesafesi (`d_cpa`) | [`src/anomalies.py#L206`](../src/anomalies.py#L206) | `[TTC & CPA HESABI]` |
| **Kutu bozulması (Lokal OSD) nerede?** | Kutu ölçeği ve en-boy oranında yumuşatılmış trendden ani sapma | [`src/anomalies.py#L284`](../src/anomalies.py#L284) | `[LOKAL OSD]` |
| **Tek araçlı çarpışma & çapraz-sınıf baskılama nerede?** | Direk/bariyer tek-araç darbe adayları + kaza anında ikincil `sudden_decel` baskılama | [`src/anomalies.py#L328`](../src/anomalies.py#L328) · [`#L441`](../src/anomalies.py#L441) | `[TEK ARACLI CARPISMA ADAYLARI]` |
| **Optical Flow ve Sobel nerede?** | Yalnızca olay aday kutusunda `cv2.calcOpticalFlowFarneback` + `cv2.Sobel` | [`src/local_dip.py#L137`](../src/local_dip.py#L137) | `[OPTICAL FLOW & SOBEL]` |
| **Gece/parlamada YOLO kaçırırsa ne oluyor?** | Yol ortasında beliren duran enkaz kümesi + geriye dönük DIP darbe kurtarması | [`src/local_dip.py#L27`](../src/local_dip.py#L27) | `[GECE ENKAZ KURTARMA]` |
| **Çarpışma & kıl payı karar motoru + NMS nerede?** | `collision` / `near_miss` / `single_vehicle` / `blind_dip` kararları + zaman-konum NMS | [`src/anomalies.py#L388`](../src/anomalies.py#L388) · [`#L300`](../src/anomalies.py#L300) | `[CARPISMA & KIL PAYI KARAR MOTORU]` |
| **Videodaki anomali `score` (0–1) puanı nereden geliyor?** | Kural tabanlı şiddet puanı (ivme/hız kaybı, TTC/CPA, DIP darbe şiddeti ağırlıklı toplamı) | [`src/anomalies.py#L91`](../src/anomalies.py#L91) · [`#L162`](../src/anomalies.py#L162) · [`#L413`](../src/anomalies.py#L413) · [`#L419`](../src/anomalies.py#L419) | `score =` |
| **Videodaki sağ alt canlı Farnebäck kutusu nerede?** | Aktif `collision`/`near_miss` anında canlı `COLORMAP_TURBO` akış ısı haritası | [`src/visualizer.py#L90`](../src/visualizer.py#L90) | `[CANLI OPTICAL FLOW PIP]` |
| **Test seti skorlaması (GT vs Sistem) nerede?** | Birebir 6 sütunlu `system_truth.csv`, `±2.0s` eşleşme, F1/FAR, Confusion, MAE/FPS | [`src/eval.py#L134`](../src/eval.py#L134) | `[GT vs SISTEM DEGERLENDIRME]` |

---

## 2. Canlı Demo Akışı (30 Saniyelik Kontrol Listesi)

1. **Genel Sonuçları Göster (1 saniye):** [`demo_test25.ipynb`](../demo_test25.ipynb) → **Adım 1** ve **Adım 4**'ü çalıştır (tüm 25 videonun GT vs Sistem tablosu, F1/FAR özeti, Confusion Matrisi ve 2 PNG grafik anında gelir).
2. **Hazır Çıktı Videosu Aç:** `outputs/videos/test_25/` veya `outputs/videos/dev/` altından çarpışma / near-miss / ters yön / ani yavaşlama örnek MP4'lerini oynat.
3. **Hoca "Canlı Çalıştır" Derse (5–15 saniye):** [`demo_dev.ipynb`](../demo_dev.ipynb) veya [`demo_test25.ipynb`](../demo_test25.ipynb) → **Adım 2**'de tek bir video adı yazıp çalıştır.
4. **Hoca "Kodunu Göster" Derse (1 saniye):** Bu sayfadaki tablodan ilgili linke tıkla!

---

## 3. Diğer Sunum Rehberleri
- **[00_hap_bilgiler.md](00_hap_bilgiler.md)** — Tek satırda *"Ne için ne kullandık?"* (tüm `src/` modüllerinin ezber/flashcard özeti).
- **[02_algoritma_anlatimi.md](02_algoritma_anlatimi.md)** — Sıfırdan başlayanlar için günlük hayat benzetmeleri ve Mermaid şemalarıyla tüm katmanların sade anlatımı.
- **[03_hoca_soru_cevap.md](03_hoca_soru_cevap.md)** — Hocanın sorabileceği 15 zorlayıcı soru ve hazır net savunma cevapları.
- **[04_ogrenme_kocu_agent.md](04_ogrenme_kocu_agent.md)** — Ekip ve AI agent'lar için 3 modlu etkileşimli öğrenme koçu (`local-deneme/` Mini-Lab, Kod Turu, Hoca Provası).
