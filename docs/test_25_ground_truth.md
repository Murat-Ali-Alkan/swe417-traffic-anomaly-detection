# SWE 417 — Project-9: `test_25` Ground Truth Tablosu

> **İsimlendirme Standardı:** `test_XX_<etiketler>.mp4`  
> **Standart Etiket Kümesi:** `collision`, `sudden_decel`, `near_miss`, `wrong_way`, `normal`  
> **Teknik Bilgiler:** `Proje/Codes/data/test_25/` içindeki kesinleşmiş 25 `.mp4` dosyasından OpenCV ile ölçülmüştür.

---

## 1. Ana Ground Truth Tablosu (Video Bazlı)

| # | Dosya Adı | Etiket(ler) | Olay Zaman Aralığı | Teknik Bilgi |
|---:|---|---|---|---|
| 1 | `test_01_collision.mp4` | `collision` | `0:07` | 1920×1080 \| 10.0 fps \| 21.1 sn |
| 2 | `test_02_collision.mp4` | `collision` | `0:06 – 0:09` | 1920×1080 \| 25.0 fps \| 29.8 sn |
| 3 | `test_03_collision.mp4` | `collision` | `0:10 – 0:12` | 1920×1080 \| 25.0 fps \| 40.9 sn |
| 4 | `test_04_collision_sudden_decel.mp4` | `collision`, `sudden_decel` | `0:13 – 0:15` (çarpma) `– 0:18` | 1920×1080 \| 30.0 fps \| 60.0 sn |
| 5 | `test_05_collision.mp4` | `collision` | `0:03 – 0:13` | 1280×720 \| 30.0 fps \| 16.0 sn |
| 6 | `test_06_collision.mp4` | `collision` | `0:11` & `0:13 – 0:15` | 1280×720 \| 30.0 fps \| 24.2 sn |
| 7 | `test_07_sudden_decel_collision.mp4` | `sudden_decel`, `collision` | `sudden_decel`: `0:06 – 0:07`<br>`collision`: `0:07 – 0:12` | 1280×720 \| 30.0 fps \| 21.8 sn |
| 8 | `test_08_wrong_way_collision.mp4` | `wrong_way`, `collision` | `wrong_way`: `0:00 – 0:04`<br>`collision`: `0:04 – 0:10` | 864×576 \| 30.0 fps \| 17.4 sn |
| 9 | `test_09_collision.mp4` | `collision` | `0:03 – 0:11` | 1920×1080 \| 30.0 fps \| 16.2 sn |
| 10 | `test_10_collision.mp4` | `collision` | `0:14 – 0:16` | 1920×1080 \| 12.5 fps \| 24.2 sn |
| 11 | `test_11_near_miss.mp4` | `near_miss` | `0:11 – 0:13` | 1920×1080 \| 20.0 fps \| 24.2 sn |
| 12 | `test_12_near_miss.mp4` | `near_miss` | `0:16 – 0:18` | 1920×1080 \| 30.0 fps \| 23.0 sn |
| 13 | `test_13_near_miss.mp4` | `near_miss` | `0:04 – 0:07` | 768×576 \| 25.0 fps \| 15.6 sn |
| 14 | `test_14_near_miss.mp4` | `near_miss` | `0:13 – 0:14` | 1920×1056 \| 30.0 fps \| 38.7 sn |
| 15 | `test_15_collision.mp4` | `collision` | `0:04 – 0:07` | 1280×720 \| 30.0 fps \| 14.4 sn |
| 16 | `test_16_sudden_decel_collision.mp4` | `sudden_decel`, `collision` | `sudden_decel`: `0:03 – 0:08`<br>`collision`: `0:12 – 0:14` | 1920×1080 \| 25.0 fps \| 18.6 sn |
| 17 | `test_17_sudden_decel_collision.mp4` | `sudden_decel`, `collision` | `sudden_decel`: `0:03 – 0:05`<br>`collision`: `0:05 – 0:09` | 1920×1080 \| 15.0 fps \| 19.1 sn |
| 18 | `test_18_sudden_decel_collision.mp4` | `sudden_decel`, `collision` | `sudden_decel`: `0:02 – 0:05`<br>`collision`: `0:05 – 0:09` | 1920×1080 \| 15.0 fps \| 17.9 sn |
| 19 | `test_19_normal.mp4` | `normal` | — | 1920×1080 \| 30.0 fps \| 48.1 sn |
| 20 | `test_20_normal.mp4` | `normal` | — | 1920×1080 \| 25.0 fps \| 30.0 sn |
| 21 | `test_21_normal.mp4` | `normal` | — | 1920×1080 \| 30.0 fps \| 17.0 sn |
| 22 | `test_22_normal.mp4` | `normal` | — | 1920×1080 \| 30.0 fps \| 17.0 sn |
| 23 | `test_23_wrong_way.mp4` | `wrong_way` | `0:00 – 0:04` | 1910×1080 \| 20.0 fps \| 20.0 sn |
| 24 | `test_24_wrong_way.mp4` | `wrong_way` | `0:08 – 0:16` | 864×576 \| 30.0 fps \| 17.0 sn |
| 25 | `test_25_wrong_way.mp4` | `wrong_way` | `0:03 – 0:18` | 1280×720 \| 30.0 fps \| 18.0 sn |

---

## 2. Olay Bazlı Düz (Flat) Zaman Çizelgesi — `ground_truth.csv` Adayı

Çoklu olay içeren videolarda değerlendirme kodunun (`Faz 7`) her olayı ayrı ölçebilmesi için her olay ayrı satır olarak listelenmiştir:

| `video_name` | `event_type` | `start_sec` | `end_sec` | `notes` |
|---|---|---:|---:|---|
| `test_01_collision.mp4` | `collision` | 7.0 | 7.0 | carpma ani |
| `test_02_collision.mp4` | `collision` | 6.0 | 9.0 | gece carpma |
| `test_03_collision.mp4` | `collision` | 10.0 | 12.0 | carpma |
| `test_04_collision_sudden_decel.mp4` | `sudden_decel` | 13.0 | 18.0 | ani yavaslama |
| `test_04_collision_sudden_decel.mp4` | `collision` | 15.0 | 18.0 | carpma |
| `test_05_collision.mp4` | `collision` | 3.0 | 13.0 | carpma |
| `test_06_collision.mp4` | `collision` | 11.0 | 11.0 | 1. carpma |
| `test_06_collision.mp4` | `collision` | 13.0 | 15.0 | 2. carpma |
| `test_07_sudden_decel_collision.mp4` | `sudden_decel` | 6.0 | 7.0 | ani yavaslama |
| `test_07_sudden_decel_collision.mp4` | `collision` | 7.0 | 12.0 | multiple collision |
| `test_08_wrong_way_collision.mp4` | `wrong_way` | 0.0 | 4.0 | ters yon |
| `test_08_wrong_way_collision.mp4` | `collision` | 4.0 | 10.0 | carpma |
| `test_09_collision.mp4` | `collision` | 3.0 | 11.0 | multiple collision |
| `test_10_collision.mp4` | `collision` | 14.0 | 16.0 | carpma |
| `test_11_near_miss.mp4` | `near_miss` | 11.0 | 13.0 | near_miss |
| `test_12_near_miss.mp4` | `near_miss` | 16.0 | 18.0 | near_miss |
| `test_13_near_miss.mp4` | `near_miss` | 4.0 | 7.0 | near_miss |
| `test_14_near_miss.mp4` | `near_miss` | 13.0 | 14.0 | near_miss |
| `test_15_collision.mp4` | `collision` | 4.0 | 7.0 | carpma |
| `test_16_sudden_decel_collision.mp4` | `sudden_decel` | 3.0 | 8.0 | ani yavaslama |
| `test_16_sudden_decel_collision.mp4` | `collision` | 12.0 | 14.0 | carpma |
| `test_17_sudden_decel_collision.mp4` | `sudden_decel` | 3.0 | 5.0 | ani yavaslama |
| `test_17_sudden_decel_collision.mp4` | `collision` | 5.0 | 9.0 | carpma |
| `test_18_sudden_decel_collision.mp4` | `sudden_decel` | 2.0 | 5.0 | ani yavaslama |
| `test_18_sudden_decel_collision.mp4` | `collision` | 5.0 | 9.0 | carpma |
| `test_19_normal.mp4` | `normal` | — | — | normal trafik |
| `test_20_normal.mp4` | `normal` | — | — | normal trafik |
| `test_21_normal.mp4` | `normal` | — | — | normal trafik |
| `test_22_normal.mp4` | `normal` | — | — | normal trafik |
| `test_23_wrong_way.mp4` | `wrong_way` | 0.0 | 4.0 | ters yon |
| `test_24_wrong_way.mp4` | `wrong_way` | 8.0 | 16.0 | ters yon |
| `test_25_wrong_way.mp4` | `wrong_way` | 3.0 | 18.0 | ters yon |

---

## 3. Etiket Dağılım Özeti (Güncel Gerçek Dağılım)

### Video Bazlı Kombinasyonlar (Toplam: 25 Video)

| Etiket Kombinasyonu | Video Sayısı | Videolar |
|---|---:|---|
| `collision` (tekil) | 8 | `test_01, 02, 03, 05, 06, 09, 10, 15` |
| `sudden_decel` + `collision` (çoklu) | 5 | `test_04, 07, 16, 17, 18` |
| `wrong_way` + `collision` (çoklu) | 1 | `test_08` |
| `near_miss` (tekil) | 4 | `test_11, 12, 13, 14` |
| `normal` | 4 | `test_19, 20, 21, 22` |
| `wrong_way` (tekil) | 3 | `test_23, 24, 25` |
| **TOPLAM** | **25** | |

### Olay Türüne Göre Kapsama (Toplam: 32 Olay Satırı)

| Olay Türü | Video Sayısı | Olay Satırı Sayısı | Videolar |
|---|---:|---:|---|
| `collision` | 14 | 15 | `test_01–10`, `test_15–18` (`test_06` iki ayrı çarpışma) |
| `sudden_decel` | 5 | 5 | `test_04`, `test_07`, `test_16–18` |
| `near_miss` | 4 | 4 | `test_11–14` |
| `wrong_way` | 4 | 4 | `test_08`, `test_23–25` |
| `normal` | 4 | 4 | `test_19–22` |
