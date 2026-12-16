# 05 — v2 İyileştirmeler, Genişletilmiş `data/dev/` ve 3 Yeni Fizik Kuralı

> **Amaç:** Sistemin 6 kliplik ilk geliştirme setinden (**v1**) 25 kliplik dengeli `data/dev/` seti üzerinde kalibre edilmiş **v2** sürümüne geçişini, eklenen 3 yapısal fizik kuralını ve hem takım arkadaşlarının sunum savunması hem de AI agent'ların (özellikle Öğrenme Koçu'nun) teknik bağlamını tek yerde toplamak.

---

## Bölüm 1 — Neden v2 Yaptık? (Bilimsel Hikâye)

İlk çalışan sürüm (**v1**), yalnızca 6 geliştirme videosunda (`dev_01`–`dev_06`) kalibre edilmişti. Bu küçük set 3 kritik kör nokta barındırıyordu:
1. **Gündüz & Tek Araçlı Çarpışma Eksikliği:** İlk `data/dev/` içinde yalnızca 1 gece parlamalı çarpışma (`dev_02`) vardı; hiç gündüz çiftli çarpışma (T-bone, sideswipe, motosiklet) ve hiç **tek araçlı çarpışma** (direk/bariyer/otobüs) yoktu.
2. **Kalabalık / Kırmızı Işıklı Normal Kavşak Eksikliği:** İlk `dev` setinde yalnızca 1 sakin normal video (`dev_01`) vardı; yoğun kavşaklarda kırmızı ışıkta toplu yavaşlama ve perspektif örtüşmesi test edilememişti.
3. **Aynı Olayda Çifte Alarm:** Bir araç kaza yaparken sert fren yaptığı için sistem aynı araca hem `collision` hem de ikinci kez `sudden_decel` alarmı yazıyordu.

### Genişletilmiş `data/dev/` Kurgusu (6 Klip → 25 Sabit CCTV Klibi, `test_25` ile 0 Çakışma)
`data/test_25/` setine **hiç dokunulmadan (Zero Data Leakage)** `data/dev/` klasörüne 19 yeni sabit CCTV klibi (`dev_07`–`dev_26`, `dev_12` çıkarıldı) eklendi ve [`data/dev/ground_truth.csv`](../data/dev/ground_truth.csv) + [`data/dev/sources.csv`](../data/dev/sources.csv) oluşturuldu:
- **6 `normal` video** (yoğun kavşak, otoyol, normal şehir yolu; `dev_24` görsel doğrulamayla `normal` olarak düzeltildi)
- **10 `collision` olayı** (gece, gündüz T-bone, sideswipe, motosiklet, **2 tek araçlı çarpışma**)
- **5 `near_miss` olayı** · **3 `sudden_decel` olayı** · **3 `wrong_way` olayı** *(toplam 21 anomali olayı, 25 video)*

### Genişletilmiş `data/dev/` Üzerinde v1 vs v2.1 Nicel Gelişim (`±2.0s`, `YOLO26m @ 960`)

| Metrik | v1 (6 kliplik eşikler) | v2.1 (3 yeni kural + 25 klip kalibrasyonu) | Değişim |
|---|---:|---:|---:|
| **Video Seviyesi F1 / Precision** | `0.6857` / `0.8000` | **`0.7097` / `0.9167`** | `+0.0240` / **`+0.1167`** |
| **False Alarm Rate (FAR — normal videolar)** | `0.6000` *(3/5 normal)* | **`0.1667`** *(1/6 normal; 0 `collision` / 0 `sudden_decel` FP)* | **`3.6× azaldı (-0.4333)`** |
| **Çoklu Etiket Exact / Macro-F1** | `0.3600` / `0.4838` | **`0.5200` / `0.6833`** | **`+0.1600` / `+0.1995`** |
| **Olay Seviyesi Micro F1** | `0.3667` *(TP=11, FP=27)* | **`0.6154`** *(TP=12, FP=6)* | **`+0.2487` (%78 daha az FP)** |
| **Olay Seviyesi Macro F1** | `0.3677` | **`0.6126`** | **`+0.2449`** |
| **Zaman Sapması (Başlangıç / Aralık MAE)** | `2.054s` / `0.263s` | **`1.680s` / `0.108s`** | **`-0.374s` / `2.4× keskin`** |
| `collision` F1 (`TP / FP`) | `0.2500` (`2 / 4`) | **`0.6667`** (`5 / 0`) | **`+0.4167` (1.00 Prec, 0 FP)** |
| `near_miss` F1 (`TP / FP`) | `0.5263` (`5 / 9`) | **`0.5455`** (`3 / 3`) | `+0.0192` (`-6 FP`) |
| `sudden_decel` F1 (`TP / FP`) | `0.2500` (`2 / 10`) | **`0.5714`** (`2 / 2`) | **`+0.3214` (0 normal FP)** |
| `wrong_way` F1 (`TP / FP`) | `0.4444` (`2 / 4`) | **`0.6667`** (`2 / 1`) | **`+0.2223` (-3 FP)** |

> **v2.1 Cilalama Özeti:** Çiftli `collision` hız çöküşünde `or → and` ile gerçek duruş şartı sıkılaştırıldı, `min_duration_sec: 0.20` ve `contact_iomin_min_iou: 0.20` korumasıyla `dev_08` ve `dev_21`'deki tüm sahte çiftli çarpışmalar sıfırlandı (`collision FP: 3 → 0`, `Prec = 1.00`). `sudden_decel` eşikleri hafifçe kalibre edilerek (`accel_thresh: -1.80`, `min_rel_speed_drop: 0.36`, `min_duration_sec: 0.25`) 6 normal videoda 0 yeni FP ile `dev_05` geri kazanıldı (`Event Micro F1: 0.5500 → 0.6154`). Ayrıca [`src/visualizer.py#L156`](../src/visualizer.py#L156) içinde `blind_dip` dışındaki sabit dış çerçeve yalnızca `peak_sec ± 0.40s` penceresinde çizilecek şekilde temizlendi.

### Sınırlılıklar & Hata Analizi (Mimari / Eşik Dışı Klipler)
Aşağıdaki `data/dev/` klipleri teşhisle dedektör/kamera veya eşik dışı fiziksel sınır olarak doğrulandığı için aşırı uyumu (overfitting) önlemek amacıyla kodla zorlanmamıştır:
- **`dev_18` (`single-vehicle bus`):** `YOLO26m` otobüsü hareketli olarak takip etmedi (dedektör sınırı).
- **`dev_26` (`wrong_way_2`):** Uzak çift-yönlü otoyolda LOTO akış haritası yön tutarlılığı düşük kaldığı için tüm karelerde bilerek çekimser kaldı (`vf=0`, seyrek çift-yönlü kamera sınırı).
- **`dev_13` (`collision_nov1`):** Çarpışma sonrası duruşsuz hafif sürtme (`post_v=1.03 bl/s`, `iou=0.07`).
- **`dev_15` (`collision_nov3_moto`):** Motosiklet izi çarpma öncesi yalnızca `0.47s < 0.50s` sürdü (`is_short_track` sınırı).
- **`dev_14` / `dev_16` / `dev_17` / `dev_09`:** Ön-kuyruk enkaz karışması veya zayıf lokal piksel/ivme sinyali *(not: `dev_17` doğrudan çiftli temas yerine `blind_dip` enkaz kurtarma dalından yakalanmaktadır)*.

---

## Bölüm 2 — 3 Yeni Fizik Kuralının Sade Anlatımı (Takım Arkadaşları İçin)

### Kural 1 — Kırmızı Işık / Toplu Yavaşlama Filtresi + `in_roi` (`sudden_decel`)
- **Hangi problemi çözer?**
  Otoyolda tek bir aracın aniden köküne kadar frene basması acil durumdur; ancak kavşakta kırmızı ışık yandığında 4–5 aracın aynı anda yavaşlaması normal trafiktir. Ayrıca yol dışındaki otoparkta duran araçların kutu titremeleri sahte fren alarmı üretebiliyordu.
- **Nasıl çalışır?**
  1. Önce adayın aktif yol maskesi içinde (`in_roi=True`) olması şartı aranır; yol dışı/otopark araçları doğrudan elenir.
  2. Aday frenin tepe anı (`pk_t ± 1.0s`) etrafında, aynı yönde (`cos(Δθ) >= 0.30`) yavaşlayan (`accel_long_norm <= -0.75 bl/s²`) diğer benzersiz araçlar sayılır.
  3. Aynı yönde en az `group_decel_min_count` (3) başka araç eşzamanlı yavaşlıyorsa olay **kırmızı ışık / trafik kuyruğu** sayılır ve elenir.
- **Kodda nerede?**
  [`src/anomalies.py#L122`](../src/anomalies.py#L122) (`detect_sudden_decel_events`) · [`src/default.yaml#L68`](../src/default.yaml#L68) (`anomalies.sudden_decel`)
- **Silsek ne bozulur & Hoca sorarsa 30 sn cevap?**
  Silinirse kalabalık kavşaklarda kırmızı ışık kuyrukları ve yol kenarı araçları onlarca sahte `sudden_decel` alarmı üretir. *30 sn cevap:* *"Acil fren bireysel bir olaydır, kırmızı ışık ise kolektif bir olaydır. Bu yüzden fren anında aynı yönde 3 veya daha fazla başka aracın da eşzamanlı yavaşlayıp yavaşlamadığını kontrol edip trafik kuyruğunu acil frenden ayırıyoruz."*

### Kural 2 — Tek Araçlı Çarpışma (`source="single_vehicle"`)
- **Hangi problemi çözer?**
  v1'de çarpışma yalnızca **iki aracın** birbirine yaklaşmasıyla (çiftli etkileşim) veya gece enkaz kümesiyle yakalanıyordu. Oysa tek bir araç kontrolünü kaybedip direğe, bariyere veya kaldırıma vurduğunda ortada ikinci bir araç yoktur; bu kazalar tamamen kaçıyordu.
- **Nasıl çalışır?**
  1. `_find_single_vehicle_candidates()` aktif yol içinde (`in_roi=True`) hızlı gelen (`pre_v >= 1.20 bl/s`), sert fren/darbe ivmesi yaşayan (`<= -1.80 bl/s²`, en az `0.25s`) ve darbe sonrası gerçekten duran (`post_v <= 0.48 bl/s` ve hızı `%25` altına çöken) veya ekran ortasında izi kaybolan tek araçları aday çıkarır.
  2. Bu adaylar [`src/local_dip.py#L87`](../src/local_dip.py#L87) içindeki mevcut **tek-geçişli `specs` listesine** eklenir; video fazladan okunmadan darbe anında `Farnebäck` + `Sobel` hesaplanır.
  3. Güçlü piksel darbesi (`of_delta >= 5.0`, `grad_delta >= 5.0`, `of_chaos >= 0.45`) veya sert şekil bozulması + savrulma (OSD) doğrulanırsa `collision` (`source="single_vehicle"`) üretilir ve NMS ile varsa çiftli olayla birleştirilir.
- **Kodda nerede?**
  [`src/anomalies.py#L330`](../src/anomalies.py#L330) (`_find_single_vehicle_candidates`) · [`src/anomalies.py#L424`](../src/anomalies.py#L424) (`detect_pairwise_anomalies` içi karar) · [`src/local_dip.py#L87`](../src/local_dip.py#L87) (`run_local_dip_checks`) · [`src/default.yaml#L132`](../src/default.yaml#L132)
- **Silsek ne bozulur & Hoca sorarsa 30 sn cevap?**
  Silinirse `dev_19_collision_sep4_single.mp4` gibi tek araçlı kazalar ve ikinci aracın takip edilemediği T-bone çarpışmaları (`dev_11`) kaçar (`collision` Recall `%50 → %30` düşer). *30 sn cevap:* *"İkinci araç olmadan da çarpışmayı yakalamak için, hızlı gelip yol ortasında aniden sıfıra çöken tek araçları aynı tek-geçişli Farnebäck + Sobel darbe kontrolüne sokuyoruz; sıradan bir sert frende piksel kaosu düşükken bariyer/direk darbesinde akış ve kenar enerjisi patlıyor."*

### Kural 3 — Çapraz-Sınıf Baskılama (`sudden_decel` vs `collision`)
- **Hangi problemi çözer?**
  Bir araç başka bir araca veya bariyere çarparken doğal olarak hızı bir anda sıfıra iner. Bu fiziksel duruş aynı zamanda `sudden_decel` kuralını da tetikler; oysa bir kaza sırasında aynı araca hem "çarpışma" hem "ani yavaşlama" demek çifte alarm (FP) oluşturur.
- **Nasıl çalışır?**
  1. `detect_all_anomalies()` tüm 4 sınıfı topladıktan sonra `_suppress_cross_class_decel()` fonksiyonunu çağırır.
  2. Her `sudden_decel` olayının zaman penceresi (`±1.80s`), üst sınıf olaylarıyla (`suppress_by_classes: ["collision"]`) karşılaştırılır.
  3. Aynı `track_id` paylaşılıyorsa veya olay kutuları belirgin örtüşüyorsa (`IoU >= 0.15`), `sudden_decel` alarmı bastırılır *(kaza dışı bağımsız frenler ve `near_miss + sudden_decel` ikilileri korunur)*.
- **Kodda nerede?**
  [`src/anomalies.py#L443`](../src/anomalies.py#L443) (`_suppress_cross_class_decel`) · [`src/anomalies.py#L468`](../src/anomalies.py#L468) (`detect_all_anomalies`) · [`src/default.yaml#L145`](../src/default.yaml#L145)
- **Silsek ne bozulur & Hoca sorarsa 30 sn cevap?**
  Silinirse çarpışma anında duran araçlar fazladan `sudden_decel` FP'si üretir ve `sudden_decel` Precision düşer. *30 sn cevap:* *"Hiyerarşik bir olay önceliğimiz var: bir araç aynı saniyede çarpışma yaşıyorsa hızının sıfırlanması ayrı bir ani fren olayı değil, çarpışmanın doğal sonucudur. Bu yüzden zaman ve kimlik/kutu örtüşmesiyle kaza anındaki ikincil fren alarmını bastırıyoruz."*

---

## Bölüm 3 — AI Agent'lar İçin Teknik Bağlam (Agent Brief)

### Yeni `src/default.yaml` Anahtarları
- `anomalies.sudden_decel`: `accel_thresh: -1.80`, `min_rel_speed_drop: 0.36`, `min_duration_sec: 0.25`, `require_in_roi` (`true`), `group_decel_window_sec` (`1.00`), `group_decel_accel_thresh` (`-0.75`), `group_decel_min_count` (`3`), `group_decel_cos_thresh` (`0.30`).
- `anomalies.collision`: `min_duration_sec` (`0.20`), `contact_iomin_min_iou` (`0.20`), `post_collapse_require_both` (`true` → v2.1 `AND`, `src/v1.yaml` içinde `false` → v1 `OR`) ([`src/anomalies.py#L298`](../src/anomalies.py#L298), [`src/anomalies.py#L409`](../src/anomalies.py#L409), [`src/default.yaml#L108`](../src/default.yaml#L108)).
- `anomalies.near_miss`: `min_duration_sec` (`0.25`) + kalibre edilen eşikler (`ttc_thresh: 1.05`, `cpa_dist_bl: 0.25`, `max_iou: 0.30`, `evasive_lat_thresh: 2.60`, `evasive_turn_deg: 40.0`, `merge_gap_sec: 3.50`).
- `anomalies.single_vehicle_collision`: `enabled`, `min_scale_px`, `min_duration_sec`, `min_pre_speed`, `post_stop_speed`, `post_collapse_ratio`, `min_accel_thresh`, `osd_scale_thresh`, `osd_aspect_thresh`, `dip_of_delta_thresh`, `dip_grad_delta_thresh`, `dip_chaos_thresh`.
- `anomalies.cross_class_suppression`: `enabled`, `suppress_window_sec`, `suppress_iou_thresh`, `suppress_by_classes`.

### Fonksiyon Giriş / Çıkış Sözleşmesi & Kırmızı Çizgiler
- `_find_single_vehicle_candidates(roi_df, frame_size, sv_cfg, col_cfg) -> list[dict]`: Her eleman `tid, cls, start_sec, peak_sec, end_sec, bbox, pre_v, post_v, min_accel, max_turn_deg, osd_sc, osd_asp` içerir; `run_local_dip_checks(..., single_candidates=...)` tarafından yerinde `of_delta, of_mag, of_chaos, grad_delta, dip_peak_sec` alanlarıyla zenginleştirilir.
- `_suppress_cross_class_decel(events, sup_cfg) -> list[dict]`: `detect_all_anomalies(..., mode="all")` sonunda çalışır; ortak olay şemasını değiştirmez.
- **Dokunulmayacaklar:** `src/preprocess.py`, `src/detect_track.py`, `src/kinematics.py`, `src/roi.py`, `src/visualizer.py`, `src/eval.py`, `src/baselines.py` ve `data/test_25/` (kalibrasyon sadece `data/dev/` üzerinde yapılır).

### Öğrenme Koçu (`04_ogrenme_kocu_agent.md` Mod 3) İçin +3 Kısa v2 Savunma Sorusu
1. **Kırmızı ışık filtresi:** *"`src/anomalies.py` içindeki `group_decel_cos_thresh` (yön kosinüsü) kontrolünü kaldırsak ve sadece sahnedeki toplam yavaşlayan araç sayısına baksak hangi senaryoda hata yaparız?"* *(Beklenen cevap: Karşı şeritte veya dik yolda ışıkta bekleyen araçlar yüzünden kendi şeridimizde tek başına acil fren yapan gerçek bir aracı yanlışlıkla eleyebiliriz.)*
2. **Tek araçlı çarpışma hız çöküşü:** *"`_find_single_vehicle_candidates` içinde neden `post_v <= post_stop_speed` ve oran şartını `OR` değil `AND` ile bağlıyoruz?"* *(Beklenen cevap: `OR` kullanıldığında `10 bl/s`'den `2.3 bl/s`'ye yavaşlayan ama hâlâ hızla giden araçlar `%25` oran şartını geçip sahte tek-araç çarpışması üretir; gerçek darbede araç gerçekten durmalıdır.)*
3. **Veri sızıntısı (Zero Data Leakage):** *"v1 sonuçlarını `test_25`'te gördükten sonra eşikleri neden `test_25` üzerinde değil de 25 kliplik `data/dev/` üzerinde kalibre ettiniz?"* *(Beklenen cevap: Test setine bakarak eşik ayarlamak veri sızıntısı ve aşırı uyum yaratır; bilimsel değerlendirme için yeni senaryoları `data/dev/` içine toplayıp `test_25`'i son tek seferlik mühürlü sınav olarak koruduk.)*
