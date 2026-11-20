# SWE 417 — Project-9: Uygulama Yol Haritası (`roadmap.md`)

> **Proje:** Automated Traffic Incident Detection and Anomaly Recognition at Intersections  
> **Teknik Referans:** `Proje/Codes/docs/tools-and-reasons.md`  
> **Çalışma Prensibi:** Her faz öncesinde ilgili tasarım kararlarını birlikte netleştir → kodu oluştur → "Bitti Kriteri" ile doğrula → bir sonraki faza geç.  
> **Klasör & GitHub Hijyeni Kuralı:** Tüm deneysel araç/model/tracker testleri `Proje/Codes/colab-notebooks/` altında yapılır; `Proje/Codes/src/` klasörüne **yalnızca final projede kullanılacak** kesinleşmiş modüller eklenir. `colab-notebooks/` altındaki notebook'lar GitHub'a pushlanmadan önce mutlaka **Clear All Outputs** yapılmalıdır.

---

## Faz Özeti ve İlerleme Takibi

| Faz | Başlık | İlgili Katman (`tools-and-reasons.md`) | Durum |
|---|---|---|---|
| **Faz 0** | `dip-project` Conda Ortamı & Proje İskeleti | Ortam & Altyapı | `[x]` Tamamlandı |
| **Faz 1** | Geliştirme Mini-Seti (Dev Set) & Veri Hijyeni | Katman 0 | `[ ]` Başlanmadı |
| **Faz 2** | Dedektör (`YOLO26`) & Tracker Kıyaslamalı Seçimi | Katman 1 & Katman 2 | `[ ]` Başlanmadı |
| **Faz 3** | Yörünge Temizleme & Ölçek-Normalize Kinematik | Katman 3 | `[ ]` Başlanmadı |
| **Faz 4** | Hibrit ROI & Akış Yönü Haritası | Katman 4 | `[ ]` Başlanmadı |
| **Faz 5** | Tekil Araç Anomalileri: Ters Yön & Ani Yavaşlama | Katman 5A | `[ ]` Başlanmadı |
| **Faz 6** | Etkileşimli Anomaliler + Lokal Optical Flow & OSD: Near-Miss & Çarpışma | Katman 5B | `[ ]` Başlanmadı |
| **Faz 7** | 25 Test Videosu Değerlendirme, Görselleştirme & Raporlama | Katman 6 | `[ ]` Başlanmadı |

---

## Faz 0 — Ortam Kurulumu & Proje İskeleti (`dip-project`) — ✅ Tamamlandı

### Neden Bu Fazı Yapıyoruz?
Bilgisayardaki farklı projelerin Python, PyTorch ve CUDA sürümleri birbirini sıkça bozar. İzole bir `dip-project` Conda ortamı kurup ilk adımda `device: "auto"` mantığıyla (NVIDIA GPU varsa CUDA, Apple Silicon varsa MPS, GPU yoksa CPU) ortamın hatasız çalıştığını doğrulamak, ileride saatler kaybettirecek sürüm ve donanım çakışmalarını en baştan önler. Baştan düzenli bir klasör yapısı kurmak ise yeni modüller eklendikçe projenin karmaşıklaşmasını engeller.

### Yapılacaklar
- [x] `dip-project` isimli Conda environment oluşturma (Python 3.12.16, `PYTHONNOUSERSITE=1` ile izole edildi).
- [x] Gerekli bağımlılıkları kurma (NVIDIA GPU'lu bilgisayarlarda CUDA'lı `torch 2.14.1+cu126`, GPU'suz ekip bilgisayarlarında standart CPU `torch` + `ultralytics 8.4.216`, `opencv-python 5.1.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `matplotlib 3.11.2`, `supervision 0.32.0`, `lap 0.5.14`, `pyyaml`, `yt-dlp`).
- [x] Donanım bağımsız (`device: "auto"`: `cuda → mps → cpu`) doğrulama ve duman testi (`smoke_test.py` ve `configs/default.yaml` hem GPU+FP16 hem CPU+FP32 uyumlu hale getirildi; RTX 3050 Ti CUDA'da `yolo26s.pt` FP16 peak VRAM **71.32 MB**, `bytetrack.yaml` / `tracktrack.yaml` / `botsort.yaml` doğrulandı).
- [x] Proje klasör iskeletinin `Proje/Codes/` altında oluşturulması (`src/`, `configs/default.yaml`, `docs/`, `colab-notebooks/`, `data/dev/`, `data/test_25/`, `outputs/`, `requirements.txt`, `.gitignore`, `README.md`):
  ```text
  Proje/Codes/
  ├── docs/             # Proje dokümanları (tools-and-reasons.md, roadmap.md)
  ├── colab-notebooks/  # Tool/model/tracker deneme notebook'ları (push öncesi Clear All Outputs!)
  ├── src/              # Yalnızca final projede kullanılacak modüller (preprocess, detect_track, kinematics, roi, anomalies, eval)
  ├── configs/          # Parametre, tracker ve ROI JSON/YAML dosyaları (default.yaml)
  ├── data/
  │   ├── dev/          # Geliştirme ve ayar için 4–6 kliplik mini-set
  │   └── test_25/      # Mühürlü 25+ orijinal test videosu (yalnızca Faz 7'de kullanılır)
  ├── outputs/          # Çıktı videoları, olay JSON/CSV logları, grafikler
  ├── .gitignore
  ├── README.md
  ├── requirements.txt
  └── smoke_test.py
  ```

### Bitti Kriteri (Definition of Done)
✅ `dip-project` ortamında `smoke_test.py` (`device: "auto"` ile hem GPU/CUDA hem CPU uyumlu; `yolo26s.pt` + tüm paketler + 3 tracker konfigürasyonu) hatasız doğrulandı.

---

## Faz 1 — Geliştirme Mini-Seti (Dev Set) & Veri Hijyeni (Katman 0)

### Neden Bu Fazı Yapıyoruz?
İki kritik sebebi vardır:
1. **Test setini kirletmemek (Data Leakage önlemi):** Proje kuralı, 25 test videosunun *yalnızca test için* kullanılmasını ister. Eşik ve algoritma ayarlarını bu 25 videoya bakarak yaparsak sistem gerçek genelleme yerine o videoları ezberlemiş olur. Bu yüzden geliştirme, tracker kıyaslaması ve eşik ayarı için **4–6 kliplik ayrı bir Dev Set** kullanır, 25 test videosunu Faz 7'ye kadar mühürlü tutarız.
2. **CCTV donmuş kare tuzağını önlemek:** Gerçek güvenlik kameraları kodlama hataları nedeniyle sıkça 1–2 kare boyunca aynı görüntüyü tekrarlar. Bu tekrarlı kareler temizlenmezse, hızla ilerleyen bir araç iki aynı kare arasında 0 piksel hareket etmiş görünür ve sistem her donmada *"tüm araçlar aniden sert fren yaptı!"* şeklinde sahte alarm üretir (`ACCIDENT` makalesi bulgusu).

### Yapılacaklar
- [ ] Geliştirme için **4–6 farklı kavşak klibi** seçip `Proje/Codes/data/dev/` altına yerleştirme (mümkünse: normal yoğun trafik, çarpışma, near-miss, ters yön / ani fren, gece veya uzak kamera açısı).
- [ ] *(Paralel hazırlık)* 25 orijinal test videosunu `Proje/Codes/data/test_25/` altında toplamaya başlama (en az 512×512, ≥ 15 sn; geliştirme boyunca **dokunulmaz**).
- [ ] Video okuyucu + metadata doğrulama modülü (çözünürlük, süre, FPS kontrolü).
- [ ] **Donmuş/tekrarlı kare filtresi (`cv2.absdiff`)** ve atlanan kareleri hesaba katan gerçek zaman adımı ($\Delta t$) mekanizması.

### Bitti Kriteri
Her video için metadata raporu çıkarılabiliyor; donmuş/tekrarlı kareler tespit edilip atlanarak tutarlı `(frame, timestamp_sec, dt)` akışı sağlanıyor.

---

## Faz 2 — Dedektör (`YOLO26`) & Tracker Kıyaslamalı Seçimi (Katman 1 & Katman 2)

### Neden Bu Fazı Yapıyoruz?
Sonraki tüm anomali kuralları iki temel soruya dayanır: *"Araç bu karede nerede?"* (**Detection**) ve *"Bu karedeki araç, bir önceki karedeki hangi araç?"* (**Tracking / ID koruma**). İki araç kavşakta üst üste bindiğinde veya çarpıştığında takipçi ID'leri karıştırır ya da koparırsa, sonraki fazlarda hesaplayacağımız hız, ivme ve çarpışma analizi baştan çöker. Bu yüzden sistemin geri kalanını yazmadan önce en sağlam dedektör + takipçi temelini gerçek kliplerde ölçüp kilitleriz.

### Yapılacaklar
- [ ] Tool/kıyaslama testlerinin `Proje/Codes/colab-notebooks/` altında yürütülmesi (GitHub'a pushlamadan önce mutlaka **Clear All Outputs** yapılır):
  - Dev Set kliplerinde `yolo26s.pt` ve `yolo26m.pt` çıkarım kalitesi ve hızının (FPS / VRAM) gözlemlenmesi.
  - Tracker adaylarının aynı klipler üzerinde yan yana çalıştırılması:
    1. **`ByteTrack`** (`bytetrack.yaml`)
    2. **`TrackTrack`** (`tracktrack.yaml`)
    3. **`BoT-SORT`** (`botsort.yaml` — yedek aday)
- [ ] Kazanan `YOLO26 + Tracker` ikilisi netleştikten sonra yalnızca final tespit/takip modülünün ve **İki Katmanlı Sınıf Tasarımının** `Proje/Codes/src/` altına alınması:
  - Üst-sınıf (`entity_group`): `vehicle` (`car, motorcycle, bus, truck`) — sınıf titremesinde ID/kural kopmasını önler.
  - Sabitlenmiş alt-sınıf (`dominant_class`): Her Track ID boyunca çoğunluk oylamasıyla (*majority voting*) belirlenen gerçek araç sınıfı.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- 3 objektif kritere göre (**ID switch sayısı**, **çarpışma/örtüşmede her iki ID'nin korunması**, **iz parçalanma oranı**) kazanan tracker'ın seçilmesi.
- Local için `yolo26s` vs `yolo26m` seçimi ve `YOLO26` standart vs `nms=False` örtüşme davranışı.
- Yaya ve bisikletlilerin (`person, bicycle` — V2P/V2B) kapsama alınıp alınmayacağı.

### Bitti Kriteri
Kazanan `YOLO26 + Tracker` ikilisi kilitlendi; her video için temiz `(frame_idx, t, track_id, bbox, conf, entity_group, dominant_class)` zaman-serisi tablosu/akışı üretiliyor.

---

## Faz 3 — Yörünge Temizleme & Ölçek-Normalize Kinematik (Katman 3)

### Neden Bu Fazı Yapıyoruz?
Dedektörün ürettiği kutular her karede doğal olarak 2–4 piksel titrer. Ham kutu merkezlerinden doğrudan hız (1. türev) ve ivme (2. türev) alırsak, bu ufak titreme matematiksel olarak büyüyüp sürekli sahte ani fren alarmları üretir. Ayrıca kamera perspektifi nedeniyle kameraya yakın bir araç saniyede 200 piksel ilerlerken, uzaktaki aynı hızdaki araç 20 piksel ilerler. Bu fazda üç temel sorunu çözüyoruz:
- Kutu merkezi yerine **zemin temas noktası (`x_c, y_bottom - 0.1*h`)** kullanarak konumu yol düzlemine oturtmak (`Landmark-Based` makalesi),
- **Kısa boşluk enterpolasyonu + medyan & Savitzky-Golay filtresi** ile titremeyi temizleyip düzgün 1. ve 2. türev elde etmek,
- **Kutu boyutuna bölerek (ölçek normalizasyonu)** yakın ve uzak araçları aynı birimle (`body-lengths/s`, `body-lengths/s²`) adil kıyaslamak.

### Yapılacaklar
- [ ] Her araç ID'si için zemin temas noktası yörüngesinin çıkarılması.
- [ ] Kısa örtüşme kopmalarının (`≤ 5–8 kare`) enterpolasyonla yamalanması.
- [ ] 5-kare medyan filtre + `scipy.signal.savgol_filter` ile yumuşatılmış konum, hız vektörü $\mathbf{v}(t)$, yön açısı $\psi(t)$ ve boylamasına ivme $a_{\parallel}(t)$ hesabı.
- [ ] Kutu ölçeğine ($s = \sqrt{w \cdot h}$) göre hız/ivme normalizasyonu.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- `savgol_filter` pencere uzunluğu ve enterpolasyon üst sınırı.
- `dominant_class` bilgisini kullanarak `motorcycle` ile `bus/truck` arasındaki ölçek farkı için düzeltme katsayısı gerekip gerekmediği.

### Bitti Kriteri
Dev kliplerdeki araçların yörünge çizimleri ile hız/ivme zaman serisi grafikleri gürültüsüz ve fiziksel olarak tutarlı biçimde üretiliyor.

---

## Faz 4 — Hibrit ROI & Akış Yönü Haritası (Katman 4)

### Neden Bu Fazı Yapıyoruz?
Sistemin bir aracın *"ters yöne girdiğini"* anlayabilmesi için önce *"o şeritte normal akış yönü hangi taraf?"* sorusunun cevabını bilmesi gerekir. Ayrıca yol kenarındaki park halindeki araçlar veya yol dışındaki alakasız hareketler filtrelenmezse gereksiz yanlış alarmlar doğar. ROI (ilgi bölgesi) ve baskın akış haritası, sisteme kavşağın fiziksel sınırlarını ve normal trafik akışını öğretir.

### Yapılacaklar
- [ ] Hafif **JSON çokgen ROI** mekanizması (`OpenCV`: kavşak çakışma bölgesi + isteğe bağlı şerit yön vektörleri) ve aktif-yol/park filtresi.
- [ ] Manuel şerit çizimi olmayan videolar için **otomatik uzamsal ızgara ($G \times G$) baskın akış yönü haritası** (düz otoyoldaki 2 yönlü Otsu fikrinin çok kollu kavşaklara genellenmiş hali).

### Bu Aşamada Birlikte Tartışılacak Kararlar
- 25 test videosunun kaç farklı kameradan geldiğine göre: manuel JSON ROI mi, otomatik akış haritası mı, yoksa hibrit yaklaşım mı ağırlıklı kullanılacak?

### Bitti Kriteri
Her aracın kavşak/şerit ROI içinde olup olmadığı ve bulunduğu bölgenin beklenen normal trafik yönüyle yaptığı açı farkı hesaplanabiliyor.

---

## Faz 5 — Tekil Araç Anomalileri: Ters Yön & Ani Yavaşlama (Katman 5A)

### Neden Bu Fazı Yapıyoruz?
Hedeflenen 4 anomaliden ikisi (**ters yön** ve **ani yavaşlama**) başka bir araçla etkileşim gerektirmeden, **tek bir aracın kendi hareket geçmişinden** yakalanabilir. Daha karmaşık iki-araçlı etkileşim kurallarına geçmeden önce bu iki tekil kuralı kurup doğrulamak, Faz 3–4'teki kinematik ve yön hesabının sahada gerçekten güvenilir çalıştığını kanıtlar ve hata ayıklamayı kolaylaştırır.

### Yapılacaklar
- [ ] **Ters Yön (Wrong-Way Driving):** Araç yön vektörü ile şerit/ızgara baskın yönü arasında kosinüs benzerliği ($\cos\phi < -0.5$) + ardışık $K$ kare süreklilik + çoğunluk oylaması + minimum yer değiştirme filtresi (duran/park eden araç jitter'ını eler).
- [ ] **Ani Yavaşlama (Sudden Deceleration):** Başlangıçta hareketli olma şartı ($v_{\text{prev}} > v_{\min}$) + ölçek-normalize negatif boylamasına ivme ($a_{\parallel} < -\tau_a$) + kısa pencere bağıl hız düşüş oranı ($\Delta v / v_{\text{prev}} > \tau_{\text{drop}}$).

### Bu Aşamada Birlikte Tartışılacak Kararlar
- Kırmızı ışıkta normal yavaşlayıp duran kuyruk ile ani sert freni en temiz ayıran eşik değerleri.
- Ters yön için minimum süreklilik süresi ($K$ kare / saniye).

### Bitti Kriteri
Dev kliplerdeki normal trafikte yanlış alarm minimumda; ters yön ve ani fren örneklerinde doğru zaman damgalı olay kaydı üretiliyor.

---

## Faz 6 — Etkileşimli Anomaliler + Lokal Optical Flow & OSD: Near-Miss & Çarpışma (Katman 5B)

### Neden Bu Fazı Yapıyoruz?
**Near-miss** ve **çarpışma**, en az iki aracın birbirine göre hareketini anlamayı gerektirir. Sadece *"iki araç kutusu birbirine yakın"* kuralı perspektif bozulması yüzünden sıkça yanılır (`ACCIDENT` makalesi). Bu yüzden çift bazlı kinematiğe (**yakınsama + TTC / CPA + olay sonrası takip**) klasik dijital görüntü işleme katmanını (**yalnızca aday etkileşim bölgesinde lokal Farnebäck Optical Flow + kutu şekil bozulması/OSD**) ekliyoruz. Böylece:
- İki araç tehlikeli biçimde yaklaşıp fren/manevra yapıp yoluna devam ettiyse → **Near-Miss**,
- Fiziksel örtüşme + ani ivme/yön şoku + lokal piksel akışı/şekil bozulması + savrulma/duruş varsa → **Collision** ayrımı (yan, arka, kafa kafaya tüm açılarda) güvenilir biçimde yapılır; ayrıca tüm kare yerine sadece aday bölgede Optical Flow çalıştığı için hem hızlı hem gürültüsüzdür.

### Yapılacaklar
- [ ] **Çift Bazlı Kinematik:** Yakınsayan bağıl hız, **TTC (Time-to-Collision)**, ölçek-normalize en yakın yaklaşma mesafesi (**CPA**) ve **olay sonrası takip** (*post-conflict tracking*).
- [ ] **Lokal DIP Doğrulama Katmanı:** Yalnızca aday etkileşim bölgesinde (*union bbox + %20 marj*) `cv2.calcOpticalFlowFarneback` (akış şiddeti + yön entropisi) + **Lokal OSD** (kutu alan/en-boy ani sapması) + lokal gradyan/kenar enerjisi değişimi.
- [ ] **Birleşik Olay Motoru:** 4 anomali türünün tamamını ortak şemada (`video_id, event_type, start_sec, peak_sec, end_sec, track_ids, dominant_classes, bbox, score`) ve zaman birleştirmeli (*temporal cooldown / NMS*) biçimde üretme.

### Bu Aşamada Birlikte Tartışılacak Kararlar
- Çoklu ipucu füzyon ağırlıkları ve `Near-Miss` ↔ `Collision` karar sınırı.
- `bus/truck` alt-sınıfı için yan şerit perspektif IoU toleransı.
- Tek araçlık kazaların (bariyere/direğe çarpma) kural kapsamı.

### Bitti Kriteri
4 hedef anomalinin tamamı (ters yön, ani yavaşlama, near-miss, çarpışma) tek bir birleşik olay motorundan zaman damgalı JSON/CSV çıktısı olarak üretiliyor.

---

## Faz 7 — 25 Test Videosu Değerlendirme, Görselleştirme & Raporlama (Katman 6)

### Neden Bu Fazı Yapıyoruz?
Bir sistemin gerçekten işe yaradığını geliştirme sırasında gördüğü 2–3 videoyla değil, **hiç görmediği 25 orijinal test videosu** üzerinde ölçerek kanıtlayabiliriz. Bu faz hem ders şartını (≥ 25 test-only video, ≥ 512×512, ≥ 15 sn) eksiksiz yerine getirir, hem de trafik anomalisi gibi dengesiz verilerde yanıltıcı olmayan metriklerle (**Precision, Recall, F1, PR-AUC, FAR, Gaussian $\mathcal{T}/\mathcal{S}$, FPS**) performansı dürüstçe raporlayıp sunum için görsel demo videoları ve hata analizi çıkarmamızı sağlar.

### Yapılacaklar
- [ ] 25+ orijinal test videosunun (4 anomali + normal trafik dengeli) çözünürlük/süre doğrulaması ve `ground_truth.csv` etiket tablosunun (olay türü + zaman aralığı) hazırlanması.
- [ ] Mühürlü `Proje/Codes/data/test_25/` üzerinde **tek seferlik** toplu çalıştırma (`device: "auto"` — local GPU/CPU veya toplu hız için Google Colab T4/A100).
- [ ] Metrik ve grafik üretimi (`scikit-learn`, `Matplotlib`, `Pandas`): sınıf bazlı & genel Precision, Recall, F1, PR-AUC, FAR, FPS, Gaussian $\mathcal{T}$ / $\mathcal{S}$.
- [ ] Demo çıktı videoları (`supervision` + OpenCV uyarı bandı + olay anı lokal flow görselleştirmesi) ve False Positive / False Negative hata analizi.

### Bitti Kriteri
25 test videosu için eksiksiz metrik tablosu, grafikler, hata analizi ve sunuma hazır işaretlenmiş demo videoları tamamlandı.
