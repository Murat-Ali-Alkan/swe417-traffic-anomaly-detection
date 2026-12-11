# `ACCIDENT` Makalesi Değerlendirme Metriği — İleriye Yönelik Tasarım Notları (`accident-metric-design-notes.md`)

> **Durum:** Tasarım Notu / Hatırlatıcı *(Henüz kesinleşmiş bir uygulama kararı değildir; değerlendirme aşamasında bu metriği kullanmaya karar verirsek dikkate alınacak noktaları unutmamak için kayıt altına alınmıştır.)*  
> **İlgili Kaynaklar:**
> - `Proje/Project-related-docs/ACCIDENT-DATASEt.pdf` *(Picek et al., CVPR Workshop — Bölüm 3.1, 3.2 ve 5.1–5.4)*
> - `Proje/Codes/data/test_25/ground_truth.csv`

---

## 1. `ACCIDENT` Makalesinde Ground Truth ve Metrikler Nasıl Tanımlanıyor?

Makale trafik kazalarını **3W** yaklaşımıyla ele alır: **When** (zamansal yerelleştirme), **Where** (uzamsal yerelleştirme) ve **What** (çarpışma türü sınıflandırması).

### 1.1. Bölüm 5.1 — Temporal Localization ("When") Ground Truth Mantığı
- **Etiketlenen an:** Başlangıç–bitiş aralığı (*interval*) değil, **tek bir zaman anı (timestamp / peak)** etiketlenir.
- **Kriter:** Çarpışma karesi (*impact frame*), yani araçlar arasındaki **ilk görünür temas anı (*first visible contact*)** esas alınır (Bölüm 3.1, s. 687 / PDF s. 3).
- **Gerçek CCTV videoları ($ACCIDENT^R$):**
  - Düşük çözünürlük, hareket bulanıklığı (*motion blur*) ve kapanmalar (*occlusion*) nedeniyle her klip **3–5 bağımsız insan etiketleyici** tarafından etiketlenir.
  - Etiketleyicilerin işaretleri tek bir ground-truth zaman değerine ($t_i^*$, saniye cinsinden) indirgenir. Kare indeksi kullanılıyorsa $\hat{t}_i = \hat{f}_i / \text{fps}_i$ ile saniyeye dönüştürülür.
  - *Makaledeki küçük ifade farkı:* Bölüm 3.1 (s. 687) uzlaşma kuralının etiketlenen çarpışma karelerinin **medyanı** (*median of annotated impact frames*) olduğunu belirtirken, Bölüm 5.1 Dipnot 3 (s. 689) GT'nin etiketleyiciler üzerinden **saniye cinsinden ortalaması** (*averaged over multiple annotators in seconds*) olduğunu ifade eder.
- **Sentetik videolar ($ACCIDENT^S$):**
  - CARLA simülasyonunun ürettiği çarpışma kayıtlarından (*collision logs / impact metadata*) otomatik olarak alınır (Bölüm 3.2, s. 688 / PDF s. 4).

### 1.2. Bölüm 5.1 — Gaussian Benzerlik Skoru ($\mathcal{T}$)
CCTV'de tam kare/milisaniye tutturmak zor olduğu için katı eşik yerine yumuşak ceza veren Gaussian benzerlik skoru kullanılır (Bölüm 5.1, Denk. 1–2, s. 689):

$$\hat{t}_i = \arg\max_{t} s(t), \qquad \mathcal{T}_i = \exp\left(-\frac{(t_i^* - \hat{t}_i)^2}{2\sigma_t^2}\right), \qquad \mathcal{T} = \frac{1}{N}\sum_{i=1}^{N}\mathcal{T}_i$$

- $t_i^*$: Video $i$ için ground-truth kaza anı (saniye).
- $\hat{t}_i$: Modelin güven skoru eğrisi $s(t)$ üzerinde tahmin ettiği en yüksek olasılıklı kaza anı (saniye).
- $\sigma_t$: Saniye cinsinden zamansal tolerans parametresi (makalede $\sigma_t \in \{0.5, 1, 2\}$ kullanılır).

### 1.3. Diğer İki Görev (Referans Özeti)
- **Bölüm 5.2 — Spatial Localization ($\mathcal{S}$):** Kaza kutusunun merkezi $(x_i^*, y_i^*)$ ile tahmin noktası $(\hat{x}_i, \hat{y}_i)$ arasında, kutunun normalize genişlik ve yüksekliğini ($\sigma_x, \sigma_y$) kullanan anizotropik 2D Gaussian benzerlik skoru.
- **Bölüm 5.3 — Collision Type Classification ($\mathcal{C}$):** 5 çarpışma geometrisi sınıfı (`head-on`, `rear-end`, `t-bone`, `sideswipe`, `single-vehicle`) üzerinde Top-1 Accuracy.
- **Bölüm 5.4 — Unified Score ($\text{ACC}^S$):** $\mathcal{T}$, $\mathcal{S}$ ve $\mathcal{C}$ skorlarının harmonik ortalaması.

---

## 2. Mevcut `data/test_25/ground_truth.csv` Yapımızla Karşılaştırma

Mevcut dosyamız şu şemayı kullanıyor:
`video_name, video_labels, event_type, start_sec, end_sec, notes`

Öne çıkan gözlemler:
- Olaylar zaman aralığı (`start_sec`, `end_sec`) olarak kayıtlı; bazı çarpışmalar zaten nokta şeklinde verilmiş (`test_01_collision.mp4`: `7.0–7.0`, `test_06_collision.mp4` `first_collision`: `11.0–11.0`).
- `test_07`, `test_08`, `test_17`, `test_18` gibi videolarda önceki olay (`sudden_decel` veya `wrong_way`) bittiği saniyede `collision` başladığı için `start_sec` değerleri büyük ölçüde olayın/çarpışmanın başlangıç anını (*onset*) yansıtıyor.
- Dosyada ayrıca 4 adet negatif (`normal`) video (`test_19`–`test_22`), aynı videoda birden fazla olay/çarpışma (`test_06` vb.) ve süreye yayılan anomali türleri (`wrong_way`, `sudden_decel`) bulunuyor.

---

## 3. İleride Bu Metriği Kullanırsak Verilmesi Gereken Tasarım Kararları

### Karar 1: `ground_truth.csv` içeriği değişmeli mi? (Interval vs. Tek Zaman Noktası)
Mevcut `start_sec` / `end_sec` aralığını **silmeye gerek yoktur**; üç olası yaklaşım vardır:
1. **CSV'yi değiştirmeden doğrudan `start_sec` kullanmak:** `start_sec` değerleri ilk temas / olay başlangıcı olarak doğrulanırsa, değerlendirme kodunda doğrudan $t_i^* = \text{start\_sec}$ alınır. Böylece `start_sec`–`end_sec` aralığı da interval tabanlı metrikler (ör. tIoU) için korunur.
2. **Mevcut sütunları koruyup ayrı `impact_sec` sütunu eklemek:** Özellikle uzun aralıklı çarpışmalarda (`test_05`: `3.0–13.0`, `test_09`: `3.0–11.0` vb.) `start_sec` tam ilk temas anından erkense, mevcut sütunları bozmadan ayrı bir `impact_sec` (veya `peak_sec`) sütunu eklenebilir.
3. **Aralık-duyarlı (modifiye) Gaussian kullanmak:** Tahmin $\hat{t}_i \in [\text{start\_sec}, \text{end\_sec}]$ ise hata `0`, dışındaysa en yakın sınıra olan uzaklık üzerinden Gaussian hesaplanabilir. *(Not: Bu makalenin birebir formülü değil, aralığa uyarlanmış halidir; kullanılırsa raporda açıkça belirtilmelidir.)*

### Karar 2: Normal (Negatif) Videolar Nasıl Değerlendirilecek? (`test_19`–`test_22`)
- `ACCIDENT` veri setinde negatif/normal video yoktur; her klipte bir $t_i^*$ vardır.
- Bizdeki `normal` videolarda $t_i^*$ bulunmadığı için Bölüm 5.1 Gaussian skoru bu videolarda hesaplanamaz.
- **Öneri:** $\mathcal{T}$ metriği yalnızca olay içeren (pozitif) videolarda (veya doğru tespit edilen pozitiflerde) hesaplanmalı; normal/anormal ayrımı için **Precision, Recall, F1, Detection Rate (DR) ve False Alarm Rate (FAR / FPR)** paralel olarak raporlanmalıdır.

### Karar 3: Çoklu Olaylar ve Süreye Yayılan Olaylar
- **Aynı videoda birden fazla çarpışma:** Örneğin `test_06_collision.mp4` içinde `first_collision` (`11.0`) ve `second_collision` (`13.0–15.0`) olmak üzere iki ayrı satır vardır. Değerlendirme kodunda sabit bir kural seçilmelidir:
  - Ya **en erken çarpışma anı** baz alınır (makalenin *earliest change point / first contact* yaklaşımıyla uyumlu),
  - Ya da tahminin o videodaki çarpışmalar arasından **en yakın olana göre** maksimum Gaussian skoru ($\max_j \mathcal{T}_{i,j}$) alınır.
- **Süreye yayılan olay türleri (`wrong_way`, `sudden_decel`):** Örneğin `test_25_wrong_way.mp4` (`3.0–18.0`) gibi uzun süreli ihlallerde tek bir peak anı yerine interval metrikleri (tIoU, kare bazlı F1/AUC vb.) daha anlamlıdır. Bölüm 5.1 Gaussian peak metriği öncelikle **ani olaylar (`collision`, kısmen `near_miss`)** için uygundur.

### Karar 4: 5.2 (Spatial) ve 5.3 (Collision Type) Metrikleri Dahil Edilecek mi?
- **Yalnızca 5.1 (Temporal)** kullanılacaksa yeni uzamsal veya alt-sınıf etiketine gerek yoktur.
- **5.2 (Spatial — $\mathcal{S}$)** kullanılacaksa: `ground_truth.csv`'ye (veya ek bir JSON/CSV'ye) kaza anındaki bounding box merkezi $(x_i^*, y_i^*)$ ve normalize genişlik/yükseklik ($\sigma_x, \sigma_y$) bilgileri eklenmelidir.
- **5.3 (Collision Type — $\mathcal{C}$)** kullanılacaksa:
  - Makaledeki birebir sınıflandırma isteniyorsa 5 çarpışma geometrisi alt sınıfı (`head-on`, `rear-end`, `t-bone`, `sideswipe`, `single-vehicle`) etiketlenmelidir.
  - Alternatif olarak Top-1 Accuracy / Macro-F1 doğrudan mevcut kendi anomali sınıflarımız (`collision`, `near_miss`, `sudden_decel`, `wrong_way`, `normal`) üzerinde hesaplanabilir.
