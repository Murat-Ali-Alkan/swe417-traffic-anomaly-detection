# Sunum Özeti

## Adım 3 — Hız & İvme (Medyan + Savitzky-Golay)

- "YOLO’nun çizdiği kutular sürekli hafifçe titrediği için, ham konumdan direkt hız-ivme alırsak sistem sahte fren alarmı üretir."
- "Bunu önlemek için önce 1D Medyan filtreyle tek karelik saçma sıçramaları atıyor, ardından Savitzky-Golay filtresiyle gerçek ani fren eğrisini bozmadan veriyi yumuşatıp piksel hızını ve ivmesini hesaplıyoruz."

### Piksel Hızından Perspektifsiz Hıza (`bl/s`) Geçiş

1. **Savitzky-Golay** bize aracın saniyede kaç piksel gittiğini (**piksel hızı**, örn. `200 piksel/sn`) verir.
2. Aynı anda aracın ekrandaki **kutu boyutunu** da (`genişlik × yükseklik` kökü) yine Medyan + Savitzky-Golay ile yumuşatıp sabit bir **araç boyu** (örn. `100 piksel`) elde ederiz; motosiklet/kamyon farkını eşitlemek için sınıf katsayısıyla dengeleriz.
3. Sonra **piksel hızını bu yumuşatılmış araç boyuna böleriz** (`200 ÷ 100 = 2.0 bl/s`) — böylece kamera mesafesinden bağımsız *"saniyede 2 araç boyu"* hızına ulaşırız.

## Adım 4 — Otomatik Yol Maskesi (Morfoloji)

### Yol Maskesi Nasıl Oluşturuluyor?

1. **Sadece hareketli araçları seçiyoruz:** Önce park halindeki ve çok kısa (<0.5 sn) gürültü izlerini dışarıda bırakıyoruz.
2. **Siyah tuvale beyaz izler çiziyoruz:** Video boyutunda simsiyah bir maske açıp, hareketli araçların geçtiği her zemin noktasına kendi kutu boyutuna orantılı beyaz daireler (`cv2.circle`) basıyoruz *(taze karda tekerlek izi bırakmak gibi)*.
3. **Morfolojik kapama (`MORPH_CLOSE`):** İzlerin arasında kalan kopuk siyah delikleri elips çekirdekle (`MORPH_ELLIPSE`) kapatıp tek parça bir yol yüzeyine çeviriyoruz *(4. hafta dersindeki delikli "j" harfi örneği gibi)*.
4. **Hafif genişletme (`dilate`) ve etiketleme:** Yol kenarlarında küçük bir güvenlik payı bırakmak için maskeyi biraz şişiriyor, sonra her aracın zemin noktası beyaz bölgenin içindeyse `in_roi = True`, dışındaysa `False` diye işaretliyoruz.

### Morfolojik Kapama (`MORPH_CLOSE`) Ne Yapar?

- **Genişletme (*Dilation*):** Beyaz araç izlerini dışa doğru şişirir. Birbirine yakın izler birleşir, aradaki siyah delikler ve kopukluklar kapanır. *(Yan etkisi: Yolun dış kenarları da fazla kalınlaşır.)*
- **Aşındırma (*Erosion*):** Aynı çekirdekle şeklin dış sınırını tekrar içeri doğru tıraşlar. İçeride birleşen delikler kapalı kalır, dış kenar ise gerçek yol boyutuna geri döner.
- **Neden `MORPH_ELLIPSE` (elips çekirdek)?** Kavşaklar ve dönüşler kavisli olduğu için kare çekirdek yerine elips kullanıp yol kenarlarını doğal ve pürüzsüz bırakıyoruz.

### Neden `MORPH_CLOSE` Sonrası Tekrar `dilate` Yapıyoruz?

1. **`MORPH_CLOSE` (Büyük çekirdek — ~%3.5):** İçerideki geniş siyah boşlukları kapatır ama hemen ardından aşındırma yaptığı için yolun dış sınırını şişirmeden gerçek boyutunda bırakır. *(Sadece büyük `dilate` yapsaydık yol kaldırımı ve otoparkı da yutardı.)*
2. **Ardından gelen `dilate` (Küçük çekirdek — ~%1.2):** Artık içi dolmuş olan yola sadece ince bir kenar güvenlik payı ekler. Böylece şeridin tam kenarından geçen veya kazadan kaçarken hafif kenara taşan bir araç yanlışlıkla "yol dışı" sayılıp elenmez.

### LOTO (Şerit Akış Yönü — *Leave-One-Track-Out*)

1. **Kendini dışarıda bırakıp komşu arama (`cKDTree`):** İncelenen aracın etrafında boyutuna orantılı bir çember açılır ve oradan geçen en az 3 farklı komşu araç bulunur. İncelenen aracın kendisi oylamaya katılmaz *(çünkü ters giden araç kendisi olabilir, oylamayı bozmasın diye dışarıda bırakılır)*.
2. **Eşit yön oylaması:** Her komşu araç (yavaş ya da hızlı fark etmeksizin) kendi gidiş yönüyle 1 eşit oy verir.
3. **Çift yönlü ve seyrek yolda bilinçli çekimserlik:** Komşular yüksek tutarlılıkla (`≥ 0.75`) aynı yöne gidiyorsa şerit yönü kesinleşir. Çift yönlü yolda oklar birbirini sıfırlıyorsa ya da 3’ten az komşu varsa sistem bilinçli olarak çekimser kalır — böylece sahte ters yön alarmı üretmez.
4. **Kosinüs benzerliği ile kıyaslama:** Aracın kendi yönü komşuların bu baskın yönüyle karşılaştırılır; açı 120°’den fazla tersse ters yön (`wrong_way`) olarak işaretlenir.

## Adım 5 — Anomali Tespiti

### Ani Yavaşlama (`sudden_decel`) — 3'lü Bileşik Kural

1. **Olay öncesi yeterli hız (`min_speed_prev`):** Araç frenden hemen önce gerçekten seyir halinde olmalı — zaten çok yavaş ilerleyen bir aracın durması ani fren sayılmaz.
2. **Sert boylamasına negatif ivme (`accel_thresh`):** Güçlü bir *"öne yığılma"* ivmesi ölçülmeli — yumuşak normal frenler bu eşiği geçemez.
3. **Kısa sürede yüksek yüzdesel hız düşüşü (`min_rel_speed_drop`):** Araç son ~0.6 saniyede hızının ciddi bir oranını kaybetmiş olmalı — anlık hafif bir gaz kesme değil, gerçek sert hız kaybı aranır.

### Kıl Payı (`near_miss`)

1. **Doğrusal Yörünge Kestirimi (`TTC` ve `CPA`):**
   - Aktif yoldaki iki hareketli aracın hız vektörlerini geleceğe uzatıyoruz.
   - **`TTC` (*Time-to-Collision*):** Bu gidişle en yakın noktaya kaç saniye kaldığını hesaplar.
   - **`CPA` (*Closest Point of Approach*):** O andaki en yakın geçiş mesafesini araç boyu (`bl`) cinsinden ölçer.
2. **Kaçınma Manevrası Doğrulaması (*Evasive Action*):**
   - 2D kamerada yan şeritten normal geçen araçlar da yakın görünebilir; sahte alarmı önlemek için mutlaka gerçek bir kaçınma tepkisi arıyoruz:
     - **Sert kaçınma freni** *(boylamasına negatif ivme + ciddi hız düşüşü)* **VEYA**
     - **Ani direksiyon savrulması** *(yüksek yanal ivme + ani yön açısı sapması)*.
3. **Hiyerarşik Olay Birleştirme (`NMS`):**
   - Aynı araç çiftindeki tekrarlı alarmlar tek olayda birleştirilir; eğer olay gerçek bir `collision` (çarpışma) ise `near_miss` otomatik baskılanır.

### Çarpışma (`collision`) — 3 Aşamalı Doğrulama

1. **Yakın Temas / Örtüşme:** İki aracın zemin mesafesi çok kısalır veya kutuları belirgin şekilde örtüşür (`IoU` / `IoMin`).
2. **Hız Çöküşü:** Çarpan araç temas öncesi hızlıyken temas sonrası hızı sertçe çöker ya da izi ekran ortasında aniden kaybolur *(kırmızı ışıkta duran veya park halindeki araca çarpmayı da yakalar)*.
3. **Lokal Klasik DIP Piksel Onayı (`local_dip.py`):** Tüm ekranda değil, yalnızca olay kutusunun içindeki ham piksellerde görsel darbe kanıtı aranır:
   - **Farnebäck Optical Flow + Sobel:** Çarpışma anında piksel akış vektörlerinde ani yön kaosu ve kaporta kırışmasıyla oluşan Sobel kenar enerjisi patlaması.
   - **OSD (*Object Shape Distortion*):** Uzak veya bulanık kazalarda kutunun boyut / en-boy oranında ani şekil bozulması.

## Literatür Baseline Karşılaştırması

### Isolation Forest (Liu vd., 2008)

1. "Isolation Forest (Liu vd., 2008), YOLO + ByteTrack'in ham izlerinden her araç için 4 basit özellik çıkarır: ortalama piksel hızı, en büyük hız düşüşü, ortalama kutu alanı ve genel trafik yönüyle uyum."
2. "Başka bir veri setinde ya da etiketle eğitilmez; her kameranın açısı farklı olduğu için her videoda yalnızca o videonun kendi araçlarıyla anlık ve gözetimsiz olarak 100 rastgele ağaç kurulur."
3. "Model, rastgele bölmelerle çoğunluktan en az kesmede hemen yalnız kalan (*izole olan*) sıra dışı araçları aykırı (`-1`) kabul edip genel anomali olarak işaretler."
4. "Ancak 4 sınıfı ayıramadığı, olay saniyesini bulamayıp aracın tüm izini işaretlediği ve tamamen normal videolarda bile sürüden farklı tek bir aracı sahte alarm sayabildiği için kendi hibrit sistemimizin gerisinde kalır."

### MOG2 + Blob (Zivkovic, 2004) — Saf Klasik DIP (Yapay Zekâ Yok)

- Arka plan çıkarımıyla (`MOG2`) hareketli beyaz lekeleri (*blob*) bulur; bir lekenin alanı aniden iki kat değişirse veya konumu sert sıçrarsa *"genel anomali"* üretir.
- **Zayıf yanı:** 4 sınıfı ayıramaz; gece far parlaması ve gölgelerde sahte alarm verir.

### Simple YOLO + IoU (Ijjina vd., 2019 esinli) — DIP'siz Basit Kurallar

Bizim sistemle aynı YOLO + ByteTrack ham izlerini kullanır ama Medyan/Savitzky-Golay, `bl/s`, Morfoloji, LOTO ve Lokal DIP olmadan 4 sınıfı düz piksel kurallarıyla ölçer:

1. **Çarpışma (`collision`):** İki aracın kutusu `IoU ≥ 0.15` oranında örtüşürse doğrudan çarpışma der *(hız çöküşü veya lokal DIP onayı yok)*.
2. **Kıl Payı (`near_miss`):** Örtüşme `0.15`'in altındaysa ama iki kutunun merkezi `50 pikselden` daha yakınsa kıl payı der *(TTC/CPA ve kaçınma freni/savrulması yok)*.
3. **Ani Yavaşlama (`sudden_decel`):** Ham piksel hızı bir adımda `100 piksel/sn`'den fazla düşerse ani yavaşlama der *(perspektifsiz `bl/s` ve yumuşatma yok)*.
4. **Ters Yön (`wrong_way`):** Tüm hareketli araçların yönlerini toplayıp tüm ekran için tek bir genel yön çıkarır; bu tek yöne `> 120°` ters düşerse ters yön der *(LOTO ve çift yön çekimserliği yok)*.

- **Zayıf yanı:** 2D kamera açısında yan yana geçen araçlarda kutular üst üste bindiği için sahte `collision`/`near_miss` patlar; piksel eşikleri uzak/yakın araçta şaşar ve çift yönlü kavşaklarda tek genel yön sahte ters yön alarmı üretir.
