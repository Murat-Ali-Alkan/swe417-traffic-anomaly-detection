# Hoca Soru-Cevap Hazırlık Rehberi (16 Kritik Savunma Sorusu)

> **Kullanım:** Sunum öncesi tüm ekip bu 16 soruyu bir kez okusun. Her sorunun altında **2–3 cümlelik net savunma cevabı** ve hoca *"kodda göster"* derse tıklayabileceğiniz **doğrudan satır linki** vardır.

---

### S1. "Bu bir Digital Image Processing dersi; sadece hazır YOLO mu kullandınız, klasik DIP nerede?"
**Cevap:** Hayır — YOLO yalnızca araçların ham konumlarını veren bir ön-algılayıcıdır. Asıl karar mekanizması klasik görüntü işleme ve sinyal işleme yöntemlerine dayanır: ardışık kare farkıyla donmuş kare eleme (`cv2.absdiff`), Medyan + Savitzky-Golay sinyal yumuşatma, OpenCV morfolojisiyle (`MORPH_CLOSE` + `dilate`) otomatik yol maskesi çıkarma ve çarpışma doğrulamasında lokal **Farnebäck Optical Flow** + **Sobel kenar enerjisi**.  
**Kod kanıtı:** [`preprocess.py#L49`](../src/preprocess.py#L49) · [`roi.py#L52`](../src/roi.py#L52) · [`local_dip.py#L137`](../src/local_dip.py#L137)

---

### S2. "Neden hızı `piksel/sn` değil de `araç boyu/sn (body-lengths/s)` cinsinden ölçtünüz?"
**Cevap:** Sabit CCTV kameraları farklı açılarda ve kalibrasyonsuzdur; kameraya yakın bir araç `200 px/s`, uzaktaki aynı hızdaki araç `30 px/s` gider. Piksel hızını aracın kendi yumuşatılmış kutu ölçeğine (`sqrt(w*h)`) ve araç sınıf faktörüne bölerek kamera kalibrasyonu gerekmeden perspektif etkisini büyük ölçüde dengeledik.  
**Kod kanıtı:** [`kinematics.py#L79`](../src/kinematics.py#L79)

---

### S3. "Araç konumunu neden kutunun ortasından değil alt kenarından (`y2 - 0.10*h`) aldınız?"
**Cevap:** Yüksek araçlarda (otobüs/kamyon) kutunun üst kısmı perspektif nedeniyle yandaki şeride taşmış gibi görünür. Tekerleklerin asfalta bastığı alt kenara yakın noktayı (`y2 - 0.10*h`) seçmek araçların gerçek şerit konumunu ve iki araç arasındaki yer mesafesini çok daha doğru verir.  
**Kod kanıtı:** [`kinematics.py#L45`](../src/kinematics.py#L45)

---

### S4. "Neden doğrudan `konum(t) - konum(t-1)` yapıp hız ve ivme almadınız da Savitzky-Golay kullandınız?"
**Cevap:** Dedektör kutuları her karede 2–5 piksel titrer. Ham konumdan ardışık fark alınca bu küçük titreme 1. türevde (hız) 30 kat, 2. türevde (ivme) 900 kat büyüyüp sürekli sahte fren alarmı üretir. Önce kısa Medyan filtreyle tek karelik sıçramayı kesip sonra Savitzky-Golay polinom filtresiyle hem gürültüyü süzüyor hem pürüzsüz türev alıyoruz.  
**Kod kanıtı:** [`kinematics.py#L63`](../src/kinematics.py#L63)

---

### S5. "Kırmızı ışıkta normal duran araçlar neden `sudden_decel` (ani yavaşlama) vermiyor?"
**Cevap:** Tek başına negatif ivmeye bakmıyoruz; **3 şartı birden** arıyoruz: aracın öncesinde gerçekten hareketli olması (`>= 0.80 bl/s`), ivmenin sert eşiği aşması (`<= -1.50 bl/s²`) ve son `0.60 sn` içinde hızının en az `%35`'ini kaybetmesi (`rel_speed_drop >= 0.35`). Kırmızı ışıkta yavaşça duran araç bu bileşik eşiği aşmaz. Ayrıca ekran kenarından giren/çıkan araçlardaki kutu kırpılması sahte fren sanılmasın diye kenar maskesi (`border_margin_px`) uyguluyoruz.  
**Kod kanıtı:** [`kinematics.py#L92`](../src/kinematics.py#L92) · [`anomalies.py#L122`](../src/anomalies.py#L122)

---

### S6. "Her yeni kavşak kamerası için yolu ve şerit yönünü elle mi çiziyorsunuz?"
**Cevap:** Hayır, sistem tamamen **otomatik (sıfır ayar)**. Hareketli araçların geçtiği noktaları OpenCV morfolojisiyle (`MORPH_CLOSE` + `dilate`) birleştirip aktif yol maskesini kendisi çıkarıyor; şerit yönlerini ise her aracın çevresindeki **kendisi hariç en az 3 farklı aracın** hareket yönlerini oylayarak (**Leave-One-Track-Out — LOTO**) öğreniyor.  
**Kod kanıtı:** [`roi.py#L52`](../src/roi.py#L52) · [`roi.py#L57`](../src/roi.py#L57)

---

### S7. "Çift yönlü yolda veya kavşak ortasında sistem neden yanlışlıkla ters yön (`wrong_way`) demiyor?"
**Cevap:** LOTO akış haritasında yerel komşu araçların yön tutarlılığı `R` (0 ile 1 arası) hesaplanır. Çift yönlü veya kesişen kavşak göbeğinde araçlar zıt/dik yönlere gittiği için yön vektörleri birbirini götürür, `R < 0.75` düşer ve sistem o noktada bilerek çekimser kalır. Ayrıca en az `3` komşu araç şartı sayesinde seyrek gece yollarında 1–2 araca bakıp yanlış alarm verilmez.  
**Kod kanıtı:** [`roi.py#L57`](../src/roi.py#L57) · [`anomalies.py#L62`](../src/anomalies.py#L62)

---

### S8. "Park hâlindeki araçlar neden yanlış alarm üretmiyor?"
**Cevap:** `src/roi.py` içinde video boyunca toplam yer değiştirmesi kendi boyunun `%80`'inden az olan ve 95. yüzdelik hızı `0.25 bl/s`'nin altında kalan araçlar otomatik olarak `is_parked=True` işaretlenir; aktif yol maskesi, akış oylaması, ters yön ve sert fren kurallarından hariç tutulur.  
**Kod kanıtı:** [`roi.py#L21`](../src/roi.py#L21)

---

### S9. "İki aracın 2D kutusu yan açıdan üst üste bindiğinde (IoU > 0) bunu gerçek çarpışmadan nasıl ayırıyorsunuz?"
**Cevap:** 2D kutu örtüşmesi tek başına çarpışma sayılmaz. Gerçek çarpışma için **3 katmanlı doğrulama** gerekir: (1) temas + yaklaşma hızı, (2) hızlı aracın olay sonrasında momentumunun çökmesi veya izinin kaybolması, (3) olay kutusu etrafında lokal **Farnebäck Optical Flow + Sobel kenar enerjisi** sıçraması (veya kutu şekil bozulması OSD). Yan şeritten geçip giden araçlarda momentum çöküşü ve akış kaosu olmadığı için elenir.  
**Kod kanıtı:** [`anomalies.py#L390`](../src/anomalies.py#L390) · [`local_dip.py#L137`](../src/local_dip.py#L137)

---

### S10. "`near_miss` ile `collision` arasındaki sınırı nasıl çiziyorsunuz?"
**Cevap:** `near_miss`'te iki hareketli araç kısa sürede kesişecek bir rotaya girer (`TTC <= 1.05s`, `CPA <= 0.25 bl`) ve en az biri kaçınma freni/savrulması yapar ama fiziksel darbe (lokal Optical Flow + Sobel patlaması) oluşmaz. Eğer aynı zaman ve araçlarda `collision` doğrulandıysa, NMS aşaması `near_miss`'i otomatik bastırır ve olayı tek bir `collision` olarak raporlar.  
**Kod kanıtı:** [`anomalies.py#L206`](../src/anomalies.py#L206) · [`anomalies.py#L302`](../src/anomalies.py#L302)

---

### S11. "Gece far parlaması veya hareket bulanıklığında YOLO çarpışan araçları göremezse sistem kör mü kalıyor?"
**Cevap:** Hayır. Bu durum için `src/local_dip.py` içinde **`blind_dip` (enkaz kurtarma)** mekanizması var. Çarpma anında YOLO 0 tespit verse bile hemen ardından aktif yol ortasında kalıcı duran araç/enkaz belirdiğinde, sistem o bölgenin 6 saniye öncesine dönüp piksel tabanlı **Farnebäck Optical Flow + Sobel** darbe patlamasını yakalıyor ve en yüksek akış enerjisinin (`92. yüzdelik`) olduğu noktayı kaza bölgesi olarak işaretliyor.  
**Kod kanıtı:** [`local_dip.py#L27`](../src/local_dip.py#L27) · [`local_dip.py#L137`](../src/local_dip.py#L137)

---

### S12. "Neden Optical Flow'u tüm kareye değil de sadece aday kutulara uyguladınız?"
**Cevap:** Tüm 1080p karede yoğun Farnebäck akışı hesaplamak hem çok yavaştır (FPS'i düşürür) hem rüzgârda sallanan ağaçlar/far parlamaları yüzünden gürültü üretir. Yalnızca temas/enkaz şüphesi olan küçük bölgede (`max 160 px` kırpma) çalıştırarak hem gerçek zamanlı hızı koruduk hem sinyal-gürültü oranını çok yükselttik.  
**Kod kanıtı:** [`local_dip.py#L137`](../src/local_dip.py#L137)

---

### S13. "Neden `YOLO26m @ 960` ve `ByteTrack` seçtiniz? Başka modeller denediniz mi?"
**Cevap:** Evet, `data/dev/` üzerinde nicel kıyaslama (benchmark) yaptık. `YOLO26m @ 960` çözünürlükte uzaktaki gece araçlarını `640`'a kıyasla belirgin biçimde daha iyi yakaladı (`~34–35 FPS`, `~166 MB` VRAM). 6 tracker konfigürasyonu arasında `ByteTrack + agnostic_nms=True` en düşük ID değişimi (ID switch) ve sıfır ikiz-kutu ile kazandı. *(Deney scriptleri ve raporları `development/` arşivinde saklıdır.)*  
**Kod kanıtı:** [`src/default.yaml`](../src/default.yaml) · [`detect_track.py#L65`](../src/detect_track.py#L65)

---

### S14. "Eşikleri test setine bakarak mı ayarladınız? Değerlendirmeyi nasıl adil yaptınız?"
**Cevap:** Kesinlikle hayır — veri sızıntısını (data leakage) önlemek için tüm parametreler yalnızca 6 videoluk `data/dev/` geliştirme setinde kalibre edilip donduruldu. 25 videoluk `data/test_25/` seti yalnızca final değerlendirme için tek seferde çalıştırıldı ve sistemin ürettiği 6 sütunlu `system_truth.csv` tablosu `ground_truth.csv` ile otomatik kıyaslanarak Video DR/FAR, Olay F1, Zaman-Eşleşmeli Confusion Matrisi, MAE ve ortalama FPS raporlandı.  
**Kod kanıtı:** [`eval.py#L134`](../src/eval.py#L134)

---

### S15. "Videoda yazan `score=0.84` / `0.94` puanları nereden geliyor? Yapay zeka olasılığı mı?"
**Cevap:** Hayır, bu bir sinir ağı olasılığı değil; **kural tabanlı şiddet/güven puanıdır (0–1)**. Sistem önce katı fizik + DIP kurallarıyla olayın varlığına karar verir, ardından olayın eşikleri ne kadar güçlü aştığını ağırlıklı toplamla özetler: `wrong_way` için açı×akış tutarlılığı×süre; `sudden_decel` için `%55` ivme + `%45` hız kaybı; `near_miss` için `%35` TTC + `%30` CPA + `%35` kaçınma freni; `collision` için taban puan + lokal Farnebäck/Sobel darbe şiddeti (+ IoU).  
**Kod kanıtı:** [`anomalies.py#L91`](../src/anomalies.py#L91) · [`#L162`](../src/anomalies.py#L162) · [`#L415`](../src/anomalies.py#L415) · [`#L421`](../src/anomalies.py#L421) · [`#L429`](../src/anomalies.py#L429) · [`#L436`](../src/anomalies.py#L436)

---

### S16. "Hangi 3 literatür baseline'ıyla nasıl kıyasladınız?"
**Cevap:** MOG2 + Blob Hareketi, Isolation Forest ve Basit YOLO + IoU yöntemlerini trafik videolarımıza uyarladık. MOG2 ham kareleri bağımsız işlerken diğer iki yöntem ve sistemimiz aynı YOLO26m + ByteTrack geçişinden çıkan ham araç izlerini kullanıyor. MOG2 ve Isolation Forest genel `anomaly` etiketi ürettiği için Tablo 1'de dört yöntemi aynı Ground Truth üzerinde sınıftan bağımsız zaman eşleşmeli olay F1, video DR, Precision, F1, FAR ve FPS ile karşılaştırıyoruz. Tablo 2'de dört sınıfı da üreten Basit YOLO + IoU ile sistemimiz için sınıf bazlı F1, Micro F1 ve Macro F1 hesaplıyoruz.

**Akademik dayanaklar ve sınırlılıklar**

- **MOG2 + Blob Hareketi** — [Zivkovic (2004), Improved Adaptive Gaussian Mixture Model for Background Subtraction](https://doi.org/10.1109/ICPR.2004.1333992) arka plan çıkarımının dayanağıdır. Blob alanı ve merkez değişimine dayalı karar kurallarını biz ekledik. İki aracın ön plan bölgeleri birleştiğinde alan aniden büyüyebilir.
- **Isolation Forest** — [Liu, Ting ve Zhou (2008), Isolation Forest](https://doi.org/10.1109/ICDM.2008.17) yöntemini her videoda dört ham iz özelliğiyle etiketsiz olarak eğitiyoruz. Model araç başına karar verdiği için tüm iz süresini olay aralığı olarak kullanıyoruz. Bu geniş aralık gerçek olayla örtüşme olasılığını artırarak zaman eşleşmeli F1 skoruna avantaj sağlayabilir.
- **Basit YOLO + IoU** — [Ijjina ve arkadaşları (2019), Computer Vision-based Accident Detection in Traffic Surveillance](https://doi.org/10.1109/ICCCNT45670.2019.8944469) çalışmasından esinlenerek dört sınıflı kuralları projemiz için oluşturduk. Görüntüde kutular fiziksel temas olmadan da örtüşebilir. Tek karelik gürültünün karşılaştırmayı etkilemesini azaltmak için ters yönde en az 2 px hareket ve sınıfa göre 3 kare veya 0,2 sn kalıcılık arıyoruz ve ani yavaşlamada ilk düşüşten sonra hızın düşük kalmasını kontrol ediyoruz. Sabit piksel mesafesi perspektife duyarlıdır ve tek genel yön çok yönlü kavşakları temsil etmekte zorlanabilir.

**Kod kanıtı:** [2×2 karşılaştırma](../src/baseline_viz.py#L202) · [MOG2](../src/baselines.py#L53) · [Isolation Forest](../src/baselines.py#L130) · [Basit YOLO + IoU](../src/baselines.py#L201) · [Ortak takip](../src/eval.py#L349) · [Tablo 1](../src/eval.py#L390) · [Sayım grafiği](../src/eval.py#L402) · [Tablo 2](../src/eval.py#L159) · [Zaman eşleşmesi notu](../src/eval.py#L529)
