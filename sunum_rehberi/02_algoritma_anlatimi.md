# Sıfırdan Herkes İçin Sistem ve Algoritma Anlatımı

> **Hedef:** Daha önce Digital Image Processing veya Computer Vision dersi almamış bir ekip üyesi bile bu belgeyi 15 dakikada okuduğunda sistemin **tüm 6 katmanını** ve **4 trafik anomalisinin nasıl yakalandığını** kendi cümleleriyle rahatça anlatabilecek hâle gelsin.

---

## Büyük Resim: Sistem Nasıl Bir Fabrika Bandı Gibi Çalışıyor?

Projeyi bir **kavşak güvenlik kontrol merkezi** gibi düşünün. Ham CCTV videosu soldan girer, 6 uzman istasyondan sırayla geçer ve sağdan açıklamalı video + anomali raporu çıkar:

```mermaid
flowchart LR
    V["Ham CCTV Videosu (.mp4)"] --> L0["0. Donmuş Kare Filtresi (preprocess.py)"]
    L0 --> L1["1-2. Araç Bul ve Takip Et (detect_track.py)"]
    L1 --> L2["3. Hız ve İvme Ölç (kinematics.py)"]
    L2 --> L3["4. Yolu ve Şerit Yönünü Öğren (roi.py)"]
    L3 --> L4["5. 4 Anomali + Lokal DIP (anomalies.py & local_dip.py)"]
    L4 --> L5["6. Sunum Videosu & GT Skorlama (visualizer.py & eval.py)"]
```

Şimdi her istasyonu **günlük hayat benzetmesi**, **ne işe yarar?** ve **olmasaydı ne aksardı?** şeklinde adım adım açalım.

---

## Katman 0 — Donmuş Kare Filtresi (`src/preprocess.py`)

- **Benzetme:** Bir fotoğraf albümüne bakıyorsunuz ama fotoğrafçı yanlışlıkla aynı kareyi 3 kez arka arkaya basmış. Aynı fotoğrafa 3 kez bakmak yerine *"bu bir öncekiyle birebir aynı"* deyip geçiyorsunuz.
- **Ne yapar?** Her kareyi küçük gri bir resme çevirir ve bir önceki geçerli kareyle farkını (`cv2.absdiff`) ölçer. Ortalama piksel farkı `0.02`'nin altındaysa o kare **donmuş/tekrarlı** demektir ve atlanır; ama orijinal saat (`timestamp_sec`) ve iki geçerli kare arasındaki gerçek süre (`dt`) korunur.
- **Olmasaydı ne aksardı?** Donmuş karelerde araç hareket etmemiş görünürdü → sistem hızı aniden `0` sanıp **sahte ani fren (`sudden_decel`)** alarmı çalardı ve YOLO aynı kareyi boşuna tekrar işlerdi.
- **Kodda yeri:** [`src/preprocess.py#L49`](../src/preprocess.py#L49)

---

## Katman 1–2 — Araç Tespiti ve Takibi (`src/detect_track.py`)

- **Benzetme:** Bir trafik polisi kavşağa bakıp *"Şu bir otomobil, şu bir kamyon"* diyor (**Detection = YOLO26m**); yanındaki yardımcısı ise her aracın tavanına görünmez bir numara yapıştırıp (`#1`, `#2`, `#3`...) saniyeler boyunca aynı aracı gözüyle takip ediyor (**Tracking = ByteTrack**).
- **Ne yapar?**
  - **YOLO26m (`imgsz=960`):** Yalnızca 4 motorlu araç sınıfını (`car`, `motorcycle`, `bus`, `truck`) bulur. `960 px` giriş boyutu uzaktaki küçük araçları bile kaçırmaz.
  - **`agnostic_nms=True`:** Bazen dedektör aynı kamyonete hem `car` hem `truck` kutusu çizer. Bu ayar sınıf fark etmeksizin üst üste binen ikiz kutuları tek kutuya indirir.
  - **ByteTrack + Baskın Sınıf Oylaması:** Her araca sabit bir `track_id` verir. Araç bir kare `car`, sonraki kare `truck` görünürse tüm yaşamı boyunca en çok hangi sınıf seçildiyse o sabitlenir.
- **Olmasaydı ne aksardı?** İkiz kutular birbirine çarpmış gibi görünürdü; takip ID'si olmazsa hangi aracın nereden nereye gittiğini ve hızını hesaplayamazdık.
- **Kodda yeri:** [`src/detect_track.py#L65`](../src/detect_track.py#L65)

---

## Katman 3 — Yörünge Yumuşatma, Hız ve İvme (`src/kinematics.py`)

- **Benzetme:** Eliniz titrerken cetvelle bir karıncanın yolunu çizdiğinizi düşünün. Çizgi zikzaklı olur; bu zikzaktan hız ölçerseniz karınca bir an ışık hızında, bir an durmuş gibi görünür! Önce çizgiyi ütüleyip pürüzsüzleştirmeniz gerekir.

```mermaid
flowchart LR
    A["Ham YOLO Kutusu (x1,y1,x2,y2)"] --> B["Zemin Noktası + Boşluk Doldurma"]
    B --> C["Medyan Filtre (Tek kare sıçraması temizle)"]
    C --> D["Savitzky-Golay (Pürüzsüz konum, hız, ivme)"]
    D --> E["Araç Boyuna Böl (bl/s ve bl/s²)"]
```

- **4 kritik numarası:**
  1. **Zemin Temas Noktası (`y2 - 0.10*h`):** Kutunun tam ortasını değil tekerleklerin yere değdiği alt kısma yakın noktayı alıyoruz; çünkü yüksek bir otobüsün çatısı şerit dışına taşabilir ama lastikleri şerittedir.
  2. **Kısa Boşluk Enterpolasyonu (`<= 0.35 sn`):** Araç bir direğin arkasından 3–4 kareliğine kaybolursa iki ucu düz çizgiyle birleştirip izi koparmıyoruz.
  3. **Medyan + Savitzky-Golay Filtresi:** Medyan tek karelik sıçramayı keser; **Savitzky-Golay** ise noktaların üzerine küçük bir 2. derece eğri (parabol) oturtup o eğrinin **kendisinden konumu (`deriv=0`)**, **eğiminden hızı (`deriv=1`)**, **eğim değişiminden ivmeyi (`deriv=2`)** gürültüsüz biçimde alır.
  4. **Perspektif Normalizasyonu (`body-lengths/s`):** Kameraya yakın araç saniyede `200 piksel`, uzaktaki araç saniyede `30 piksel` gider ama ikisi de aynı gerçek hızdadır! Piksel hızını aracın kendi kutu boyutuna (`sqrt(w*h)`) bölerek **araç boyu/saniye (`bl/s`)** cinsinden perspektiften arındırılmış hız elde ederiz.
- **Olmasaydı ne aksardı?** Kameraya yakın geçen normal araçlar "aşırı hızlı", uzaktaki ani frenler "yavaş" görünürdü ve kutu titremesi yüzünden her saniye sahte fren alarmı çıkardı.
- **Kodda yeri:** [`src/kinematics.py#L45`](../src/kinematics.py#L45), [`#L63`](../src/kinematics.py#L63), [`#L79`](../src/kinematics.py#L79), [`#L92`](../src/kinematics.py#L92)

---

## Katman 4 — Otomatik Yol Maskesi ve Akış Haritası (`src/roi.py`)

- **Benzetme:** Yeni bir şehre geldiniz ve elinizde harita yok. Bir balkonun tepesinden 30 saniye sokağı izliyorsunuz: hiç kıpırdamayan arabaların **park yeri**, sürekli arabaların geçtiği şeritlerin **yol**, ve her şeritteki arabaların çoğunlukla hangi yöne aktığının **normal trafik yönü** olduğunu kendiliğinden anlıyorsunuz!
- **3 temel parça:**
  1. **Park & Kısa İz Filtresi:** Video boyunca kendi boyunun `%80`'inden az yer değiştiren araçlar **park** olarak işaretlenir; yarım saniyeden kısa hayalet tespitler atılır.
  2. **Klasik DIP Morfoloji Yol Maskesi (`MORPH_CLOSE` + `dilate`):** Hareketli araçların geçtiği noktaları siyah bir tuvale beyaz noktalar olarak boyarız. Sonra OpenCV **morfolojik kapama (`MORPH_CLOSE`)** ile noktalar arasındaki küçük delikleri birleştirip tek parça temiz bir **aktif yol maskesi** elde ederiz.
  3. **Leave-One-Track-Out (LOTO) Akış Haritası:** Bir aracın ters yönde gidip gitmediğini anlamak için, o aracın çevresindeki **kendisi hariç** diğer araçların (en az 3 farklı araç) yön vektörlerini toplarız. Çevredeki araçların hepsi neredeyse aynı yöne gidiyorsa (yön tutarlılığı `R >= 0.75`) burası tek yönlü bir şerittir; aracı bu beklenen yönle kosinüs benzerliğinden kıyaslarız. *(Çift yönlü ya da kavşak göbeğinde yönler karışık olduğu için `R` düşer ve sistem bilerek çekimser kalıp yanlış alarm vermez!)*
- **Olmasaydı ne aksardı?** Her yeni kamera için elle tek tek şerit çizmek zorunda kalırdık ve otoparktaki araçlar yanlış alarm üretirdi.
- **Kodda yeri:** [`src/roi.py#L21`](../src/roi.py#L21), [`#L52`](../src/roi.py#L52), [`#L57`](../src/roi.py#L57)

---

## Katman 5 — 4 Trafik Anomalisi ve Klasik DIP Doğrulaması (`src/anomalies.py` & `src/local_dip.py`)

```mermaid
flowchart TD
    IN["Katman 4 Çıktısı (Kinematik + ROI + Akış)"] --> WW["1. wrong_way (Ters Yön)"]
    IN --> SD["2. sudden_decel (Ani Yavaşlama)"]
    IN --> PR["Yaklaşan Araç Çiftleri (TTC / CPA)"]
    IN --> DB["Yol Ortasında Duran Enkaz Kümesi"]

    PR --> NM["3. near_miss (Dar TTC/CPA + Kaçınma Freni/Savrulma)"]
    PR --> DIP["Lokal Farnebäck Optical Flow + Sobel (local_dip.py)"]
    DB --> DIP
    DIP --> COL["4. collision (Temas + Hız Çöküşü + Piksel Darbe Kanıtı)"]
```

### 1) Ters Yön (`wrong_way`)
- **Mantık:** Aracın hareket yönü ile LOTO şerit yönü arasındaki açı `~120°+` tersse (`cos <= -0.50`), bu durum aracın izinin çoğunda (`>= %55`), en az `0.70 sn` boyunca ve en az `1 araç boyu` ilerleyerek sürüyorsa **ters yön** verilir.
- **Örnek senaryo:** Tek yönlü caddede 10 araç sağa akarken `#2` numaralı araç sola doğru 4 saniye gider → `cos = -0.99`, kesin `wrong_way`.

### 2) Ani Yavaşlama (`sudden_decel`)
- **Mantık:** Kırmızı ışıkta normal duran araçları karıştırmamak için **3 şartı birden** isteriz:
  1. Araç öncesinde gerçekten hareketli olmalı (`speed_prev >= 0.80 bl/s`),
  2. Sert negatif ivme yaşamalı (`accel <= -1.50 bl/s²`),
  3. Son `0.60 sn` içinde hızının en az `%35`'ini kaybetmeli (`rel_speed_drop >= 0.35`).
- **Örnek senaryo:** Kavşağa hızlı giren araç önüne çıkan araca çarpmamak için frene asılır → hız `2.5 → 0.4 bl/s`'ye çöker, ivme `-2.8 bl/s²` olur → `sudden_decel`.

### 3) Kıl Payı Atlatma (`near_miss`)
- **Benzetme:** İki futbolcu sahada aynı topa doğru koşarken *"Bu hızla devam ederlerse 1 saniye sonra tam şu noktada kafa kafaya çarpışacaklar!"* dersiniz. Tam o anda biri son saniyede frene basıp yön kırar ve santim farkla kurtulur.
- **Mantık:**
  - **TTC (Time-to-Collision):** İki aracın mevcut hız ve yönüyle en yakın geçeceği ana kalan süre (`<= 1.50 sn`).
  - **CPA (Closest Point of Approach):** O andaki tahmini en yakın mesafe (`<= 0.35 araç boyu`).
  - İki araç da hareketli olmalı, gerçekten yaklaşmalı (`v_close >= 1.0 bl/s`) ve en az biri **kaçınma freni** veya **ani direksiyon savrulması (`>= 25°`)** yapmalı.

### 4) Çarpışma (`collision`) ve Lokal Klasik DIP (`src/local_dip.py`)
- **En kritik soru:** Yan açıdan bakan bir kamerada iki araç ayrı şeritlerden yan yana geçerken 2 boyutlu kutuları üst üste biner (`IoU > 0`). Sistem bunu gerçek çarpışmadan nasıl ayırır?
- **3 Katmanlı Kanıt:**
  1. **Temas + Hız Çöküşü:** İki araç temas mesafesine girer ve hızlı aracın hızı olay sonrasında çöker (veya araç ekran ortasında izden düşer).
  2. **Lokal Farnebäck Optical Flow & Sobel Kenar Enerjisi (`src/local_dip.py`):** Yalnızca o küçük olay kutusunun etrafında ardışık gri karelerin **piksel akış vektörleri (`Farnebäck`)** ve **kenar enerjisi (`Sobel`)** ölçülür. Gerçek çarpışmada düzenli akan piksel alanı bir anda kaosa döner (`of_delta` ve `of_chaos` sıçrar) ve çarpışma/savrulma/parça kenarları yüzünden Sobel kenar değişimi (`grad_delta`) patlar. Sadece santim kala fren yapan bir `near_miss`'te ise bu patlama olmaz!
  3. **Gece/Parlama Enkaz Kurtarması (`blind_dip`):** Gece far parlamasında YOLO çarpma anındaki 1–2 saniyeyi kaçırsa bile, hemen sonrasında yol ortasında kalıcı duran araç/enkaz belirdiğinde sistem o bölgenin 6 saniye gerisine dönüp Farnebäck + Sobel darbe patlamasını yakalar ve çarpışmayı tam yerinden işaretler.

---

## Katman 6 — Sunum Videosu ve Otomatik Değerlendirme (`src/visualizer.py` & `src/eval.py`)

- **`src/visualizer.py`:** Her karede araç kutularını, araç ID/sınıfını, canlı `v` (hız) ve `a` (ivme) bilgisini, yörünge izini, `0.45 sn` tahmini yön okunu, üst HUD zaman çizelgesini (test videolarında cyan renkli `GT` referans şeridiyle birlikte) ve aktif çarpışma/near-miss anında sağ altta canlı **Farnebäck Optical Flow** ısı haritasını çizer.
- **`src/eval.py`:** Sistem tahminlerini insan etiketli `ground_truth.csv` ile **birebir aynı 6 sütunda** (`system_truth.csv`) yazar ve şu ölçütleri otomatik çıkarır:
  - **Video Seviyesi:** Normal/Anormal tespit oranı (**DR / Recall**), **Precision**, **F1** ve normal videolardaki **False Alarm Rate (FAR)**.
  - **Olay Seviyesi (`±2.0 sn` 1'e-1 eşleşme):** Genel + 4 sınıf bazlı **Precision / Recall / F1** ve zamanı tutturup sınıfı karıştırdığı durumları gösteren **Karışıklık Matrisi (Confusion Matrix)**.
  - **Ekler:** Ortalama zaman sapması (**MAE, sn**), gerçek uçtan uca **FPS** ve sunuma doğrudan konulabilecek 2 PNG grafik.
