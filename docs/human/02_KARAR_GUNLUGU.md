# Ortak Mimari & Tasarım Karar Günlüğü

> **Amaç:** Ekip içinde *"Bunu kim, ne zaman, neden böyle seçmişti?"* sorusuna 10 saniyede cevap bulmak.
> **Durum Etiketleri:** `Aktif` | `Tamamlandı` | `Güncellendi → Karar XXX` | `İptal`

---

### Karar 001 — `MOG2 + Saf IoU` Yerine Hibrit Mimari (`YOLO26 + Modern Tracker` + Klasik DIP)
- **Tarih:** 2026-11-20 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Araç tespit ve kimlik takibinde `YOLO26 + Modern Tracker` (`ByteTrack` / `TrackTrack` / `BoT-SORT`), veri hijyeni/sinyal işleme/ROI ve çarpışma doğrulamasında ise klasik DIP (`cv2.absdiff`, Medyan + Savitzky-Golay, OpenCV ROI, lokal `Farnebäck Optical Flow` & OSD) kullanılacak.
- **Gerekçe & Elenen Alternatifler:** Çarpışma anında temas eden iki araç `MOG2`'de tek bir ön plan lekesine (*blob*) birleşerek kimlik kaybına yol açar; gece farı ve gölgeler de `MOG2`'yi bozar. 7B VLM'ler (`Qwen2.5-VL-7B`, `Molmo-7B`) 4 GB VRAM'e sığmaz ve `ACCIDENT` makalesinde çarpışma sınıflandırmasında zayıf kalmıştır.

---

### Karar 002 — Sıfır Örtüşmeli Veri Bölümü (`6 dev` + Mühürlü `25 test_25`) ve Data Leakage Yasağı
- **Tarih:** 2026-11-21 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Tüm eşik kalibrasyonu, dedektör/tracker seçimi ve demo geliştirme **yalnızca `data/dev/` (6 sabit CCTV klibi)** üzerinde yapılır. 25 orijinal test videosu (`data/test_25/`, `0` ortak ID, `ground_truth.csv` 32 olay satırı) Faz 7 final değerlendirmesine kadar mühürlü tutulur.
- **Gerekçe & Elenen Alternatifler:** Dersin *"use these only for test"* kuralını %100 korumak ve test setine aşırı uyum (*data leakage*) riskini sıfırlamak için veri havuzu Faz 1'de ayrılıp sabitlenmiştir.

---

### Karar 003 — Katman 0: Çalışma Zamanı Donmuş Kare Filtresi (`cv2.absdiff`, `duplicate_diff_thresh: 0.02`, Gerçek `dt`)
- **Tarih:** 2026-11-21 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** Donmuş CCTV kareleri videoları yeniden kodlamadan çalışma zamanında `src/preprocess.py` (`iter_clean_frames`) içinde `duplicate_diff_thresh: 0.02` eşiğiyle atlanır ve atlanan süre gerçek `dt` olarak bir sonraki temiz kareye yansıtılır.
- **Gerekçe & Elenen Alternatifler:** Çevrimdışı `ffmpeg` temizliği klipleri kısaltıp `≥ 15 sn` şartını ve GT saniyelerini bozar. İlk tahmin edilen `0.50` eşiği gece videosu `dev_06_dark`'ta geçerli karelerin `%85.6`'sını yanlışlıkla sildiği için `data/dev/` ölçümüyle `0.02`'ye çekildi (`dev_05_decel`'de 58 donmuş karenin tamamı `%12.06` temizlendi, ham hız zikzağı `86.5 → 55.8 px/s`, `-%35.5` düştü).

---

### Karar 004 — Faz 2A Dedektör & NMS Seçimi: `yolo26m.pt @ imgsz=960` (`nms=None, iou=0.70`)
- **Tarih:** 2026-11-22 | **Sorumlu:** `@mur` | **Durum:** `Aktif (Kilit: Karar 007)`
- **Karar:** `data/dev/` (4.271 temiz kare, RTX 3050 Ti FP16) benchmark sonucuna göre dedektör **`yolo26m.pt @ imgsz=960, iou=0.70, nms=None`** olarak seçildi (`configs/default.yaml` kilidi Faz 2C'de kazanan tracker ile birlikte yapılacak). `agnostic_nms=True` Faz 2B tracker benchmark'ında doğrulanacak.
- **Gerekçe & Elenen Alternatifler:** `yolo26s @ 640`'a kıyasla yalnızca `166 MB` VRAM (`%4`) ve `34.3 FPS` ile gece tespitinde `+%43.2`, motosiklet tespitinde `2.77×` artış ve en düşük sınıf titremesi (`%28.9`) sağladı. `nms=False` (`end2end=True`) modu aynı araç üzerinde 6'ya kadar sahte çift kutu ürettiği için (`dev_03_nearmiss`'te `14 → 912`) elendi.

---

### Karar 005 — İki Katmanlı Motorlu Araç Sınıf Tasarımı (`entity_group` + `dominant_class`)
- **Tarih:** 2026-11-22 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Kapsam yalnızca motorlu araçlardır (`[2, 3, 5, 7]`: `car, motorcycle, bus, truck`). Takip ve anomali akışında ortak üst-sınıf **`entity_group = "vehicle"`** kullanılır; her `track_id` için yaşam boyu çoğunluk oylamasıyla sabit **`dominant_class`** atanır.
- **Gerekçe & Elenen Alternatifler:** En iyi dedektör `yolo26m @ 960` bile yoğun `dev_04_wrongway` sahnesinde izlerin `%43.8`'inde `car ↔ truck` titremesi gösterdi. Ham sınıf bazlı takip/kural yazmak ID ve kural kopmasına yol açacağı için iki katmanlı tasarım deneysel olarak kesinleştirildi.

---

### Karar 006 — 3 Geliştiricili Dokümantasyon ve Git Çalışma Akışı (`@mur`, `@cey`, `@sud`)
- **Tarih:** 2026-12-03 | **Sorumlu:** `@mur` / `Ortak` | **Durum:** `Aktif`
- **Karar:** Agent hafızası İngilizce `docs/agent/` altında, insan ekip panosu Türkçe `docs/human/` altında tutulur; her geliştirici yalnızca kendi `docs/agent/handoffs/HANDOFF_<handle>.md` dosyasını günceller. Ortak `src/`, `configs/`, `docs/` dosyalarında feature branch (`feat/<handle>/<slug>`) + PR kullanılır; `colab-notebooks/` ve `experiments/` için opsiyonel `_<handle>` / `_shared/` isimlendirmesi etkindir. Multi-agent `work_orders/` şimdilik kapalıdır; mevcut akademik/faz/sunum/onboarding belgeleri yerinde korunmuştur.
- **Gerekçe & Elenen Alternatifler:** 3 kişinin paralel çalışırken `.ipynb` JSON çatışması, ortak doküman ezilmesi ve agent bağlam şişmesi yaşamasını engellemek için sıfır çakışmalı handoff + Scope kilit düzeni benimsendi.

---

### Karar 007 — Faz 2B–2C Tracker & NMS Kilidi: `bytetrack.yaml` + `agnostic_nms=True` (Sabit CCTV `gmc=none`)
- **Tarih:** 2026-12-03 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `configs/default.yaml` ve `src/detect_track.py` içinde **`yolo26m.pt @ imgsz=960, conf=0.20, iou=0.70, agnostic_nms=True`** + **`bytetrack.yaml`** kilitlendi; `half` deprecation uyarı spam'i için `quantize` kullanıldı.
- **Gerekçe & Elenen Alternatifler:** 6 yerleşik Ultralytics tracker (`tracktrack`, `bytetrack`, `botsort`, `ocsort`, `deepocsort`, `fasttrack`) + ablasyon + adil finalist turu (`data/dev/`, 4.271 temiz kare) sonucunda: (1) `agnostic_nms=True` 347 `car+truck` ikiz kutusunu sıfırlayıp medyan izi `21 → 90` kareye çıkardı ve `14/14` near-miss örtüşmesini korudu; (2) varsayılan `tracktrack.yaml` (`new_track_thresh=0.70`) tespitlerin `%30.5`'ini düşürdü, eşitlenmiş `tracktrack_fair` ise `411` kopma ve `0/14` near-miss ile elendi; (3) `gmc_method: none` sabit CCTV'de `+%36–38` hız kazandırdı; (4) `bytetrack` (`35.50 E2E FPS`, `241` kopma, `%33.3` olay sonrası koruma, sıfır özel YAML) `ocsort_byte`'ı (`33.29 FPS`, `243` kopma, `%31.1`) geride bıraktı.

---

### Karar 008 — Faz 3 Kinematik Tasarımı: Adaptif Zaman Penceresi, Perspektifsiz İvme (`d(v_norm)/dt`), `rel_speed_drop` & Kenar Koruması
- **Tarih:** 2026-12-03 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `src/kinematics.py` içinde zemin temas noktası `(x_c, y2 - 0.10*h)`, `<= 0.35 sn` kısa boşluklarda eşit aralıklı `frame_idx` ızgarasında `np.interp` (uzun kopmalarda `segment_id` bölme), saniye bazlı adaptif `median_filter(..., mode="nearest")` (`~0.16 sn`) + `savgol_filter` (`0.60 sn` hareket, `1.00 sn` sakin ölçek), **doğrudan `d(speed_norm)/dt` boylamasına ivme**, kamera açısından bağımsız boyutsuz **`rel_speed_drop`** (`0.60 sn`), kenar kırpma (`border_margin_px: 12` + `half_w` genişletme) / segment giriş-çıkış koruması (`accel_valid`) ve yumuşak `class_scale_factors` (`car: 1.0, motorcycle: 0.65, truck: 1.35, bus: 1.50`) benimsendi.
- **Gerekçe & Elenen Alternatifler:** `dev_01_normal` üzerinde yapılan tanı deneyi (`experiments/phase3_kinematics_diagnostics.py`), eski `a_px / eff_scale` hesabındaki sahte sert frenlerin `%84.3`'ünün arkadan uzaklaşan araçların perspektif küçülmesinden ($\dot{s} < 0$), `%21.5`'inin ekran kenarı/giriş kırpılmasından kaynaklandığını kanıtladı. Nihai `d(speed_norm)/dt` + sakin ölçek (`1.0 sn`) + kenar maskesi + `rel_speed_drop` ile `dev_01_normal` bileşik sert freni **`0` kare (`0/87` araç)** olurken `dev_05_decel` gerçek ani freni (**`14` kare, yalnızca gümüş pikap `#77`, `-3.21 bl/s²`**) eksiksiz korundu.

---

### Karar 009 — Faz 4 Hibrit ROI Tasarımı: Yörünge + Morfoloji Otomatik Yol Maskesi ve Leave-One-Track-Out Akış Alanı
- **Tarih:** 2026-12-04 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `src/roi.py` varsayılan olarak **%100 otomatik (zero-config)** çalışacak: (1) hareketli araçların zemin temas noktalarına `(gx, gy)` araç ölçeğiyle (`scale_px`) orantılı diskler basıp klasik DIP morfolojisi (`cv2.dilate` + `cv2.morphologyEx(MORPH_CLOSE)`) ile **otomatik aktif yol maskesi** + baştan sona hareketsiz araçlar için **park filtresi (`is_parked`)** üretilecek; (2) her aracın bulunduğu noktadaki beklenen trafik yönü, aracın kendi yörüngesini hariç tutan **Leave-One-Track-Out uzamsal akış alanı** ve yön tutarlılığı ($R$) ile hesaplanacak (kavşak göbeği gibi çift/çok yönlü hücrelerde `NaN` çekimser kalacak). Video-özel `configs/roi/<video>.json` çokgen ROI dosyası yalnızca **opsiyonel override** olarak desteklenecek.
- **Gerekçe & Elenen Alternatifler:** 25 test videosu farklı kameralardan geldiği ve mühürlü olduğu için manuel kamera-bazlı ROI ölçeklenmez ve data leakage riski taşır. Dashcam verisiyle (Cityscapes/BDD100K) eğitilmiş hazır road-segmentation modelleri (SegFormer/DeepLabV3) yüksek açılı/gece CCTV görüntülerinde alan kayması (*domain shift*) yaşar, ekstra model/VRAM yükü getirir ve tek kareden şerit akış yönünü çıkaramaz. Yörünge + morfoloji yaklaşımı ek model gerektirmeden tüm kamera açılarına, geceye ve sağdan/soldan trafiğe genellenir ve dersin klasik DIP morfoloji kazanımını doğrudan pipeline'a taşır.

---

### Karar 010 — Faz 5A Tekil Araç Anomalileri (`wrong_way` & `sudden_decel`) ve Ortak Olay Şeması
- **Tarih:** 2026-12-04 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `src/anomalies.py` ve `configs/default.yaml` (`anomalies:`) içinde Faz 5–6–7 ortak olay şeması (`video_id, event_type, start_sec, peak_sec, end_sec, track_ids, dominant_classes, bbox, score, details`) kuruldu. **`wrong_way`** için ardışık süreklilik (`>= 0.70 sn`, kopma `<= 0.35 sn`), iz genelinde çoğunluk oylaması (`>= %55` ve `med_cos <= -0.50`), minimum net yer değiştirme (`>= 1.0` araç boyu) ve yakın parçalanmış ID birleştirme (`<= 1.50 sn`, `<= 3.5` ölçek); **`sudden_decel`** için bileşik sert fren (`accel <= -1.50`, `rel_speed_drop >= 0.35`, `speed_prev >= 0.80`, `>= 0.25 sn`, `<= 1.0 sn` cooldown) kilitlendi.
- **Gerekçe & Elenen Alternatifler:** Yalnızca kare-bazlı `cos < -0.50` kontrolü kısa kesişme/çıkış geçişlerinde (`dev_04` `#461`, `#11`, `#12`) geçici kırmızı yanıp sönmelere yol açıyordu. Süreklilik + çoğunluk oylaması + yer değiştirme ile `dev_01_normal` = **`0` olay**, `dev_04_wrongway` = yalnızca gerçek ters yön aracı (`#2`, `#570`, `score=0.98+`), `dev_05_decel` = yalnızca `#77` (`t=8.03–8.47s`, `score=0.661`) olarak videoda gözle doğrulandı.

---

### Karar 011 — Faz 6 Çift-Bazlı Anomaliler (`near_miss`, `collision`), Lokal Farnebäck/Sobel & `blind_dip` Kurtarması
- **Tarih:** 2026-12-05 | **Sorumlu:** `@mur` | **Durum:** `Aktif`
- **Karar:** `src/anomalies.py` (Katman 5B) ve `configs/default.yaml` içine 2 aşamalı etkileşim + klasik DIP katmanı eklendi: (1) **`near_miss`:** kenar/ufuk ve paralel şerit korumalı TTC/CPA (`ttc <= 1.50s`, `cpa <= 0.35 bl`, `min_d <= 2.0 bl`, `v_close >= 1.0 bl/s`, `min_pre >= 0.45`) + hareketli araçta bileşik kaçınma freni/savrulması (`sudden_decel` bağımsız olarak ayrıca raporlanır); (2) **`collision`:** çift-bazlı fiziksel temas + hızlı aracın momentum çöküşü (`fast_collapsed`) + trend-artığı lokal OSD veya sabit union-bbox (`+%20` marj) lokal `Farnebäck Optical Flow` + `Sobel` darbesi; ayrıca gece/parlama/düşük FPS yüzünden dedektörün çarpma anını kaçırdığı vakalar için yol içi kalıcı duran enkaz + geriye dönük lokal Farnebäck/Sobel **`blind_dip`** kurtarması (darbe odak kutusu %92 akış kırılmasıyla hizalanır) ve zaman-konum NMS.
- **Gerekçe & Elenen Alternatifler:** `experiments/phase6_pairwise_diagnostics.py` röntgeni 3 kritik gerçeği kanıtladı: (a) yan açı kameralarda (`dev_04`, `dev_06`) 2D IoU örtüşmesi tek başına çarpışma değildir — `dev_06_dark`'ta santim kala duran `4-70` (`IoU=0.32`, `a=-3.39`) lokal DIP'te `ofD=0.68, grD=0.95` vererek temiz biçimde `near_miss`'e ayrıldı; (b) `-1.5s` tabanlı OSD kameraya yaklaşan araçlarda perspektif yüzünden `4.18`'e şiştiği için `scale_smooth` trend-artığı OSD'ye geçildi; (c) `dev_02_collision` (`10 FPS` gece parlaması) çarpma anında YOLO 0 tespiti üretmesine rağmen `blind_dip` (`ofD=12.58, ofMag=49.67, grD=14.37`) kazayı `18.97–24.27s` aralığında doğrudan piksel akışıyla yakaladı. Tüm 6 `data/dev/` klibi (`dev_01`: `0`, `dev_02`: `1 collision`, `dev_03`: `1 near_miss`, `dev_04`: `2 wrong_way`, `dev_05`: `near_miss`+`sudden_decel`, `dev_06`: `near_miss`+`sudden_decel`) `07_phase6_all_anomalies_demo.ipynb` MP4 çıktılarıyla doğrulandı.
