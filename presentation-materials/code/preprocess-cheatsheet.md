# `src/preprocess.py` (Katman 0) — Hızlı Cheatsheet

> **Kaynak:** `Proje/Codes/src/preprocess.py` & `Proje/Codes/configs/default.yaml`

## 1. High-Level Ne Yapar? (Tek Bakışta)

| Özellik | Detay |
| :--- | :--- |
| **Rolü** | Projenin **Katman 0 (Veri Hijyeni)** modülü — dedektör ve takipçiden önceki ilk kapı |
| **2 Ana Görevi** | 1) Videoları ders teknik şartlarına (`≥ 512×512`, `≥ 15 sn`, geçerli FPS) göre **denetler**.<br>2) Çalışma anında **donmuş/tekrarlı kareleri atlayarak** temiz kare akışı üretir. |
| **Neden Gerekli?** | CCTV kayıtlarında kodlama hatasıyla donmuş kareler olur. Bunlar temizlenmezse araç iki kare arasında "durmuş" görünür ve sistem sahte **ani fren** alarmı üretir. |
| **Varsayılan Ayarlar** | `min_res: 512×512` · `min_duration: 15.0 sn` · `duplicate_diff_thresh: 0.02` · `diff_resize_width: 320 px` |

---

## 2. Donmuş Kare Filtresi Akışı

```mermaid
flowchart LR
    V["Ham CCTV Video"] --> G["Gri Ton + 320px Küçült (_to_diff_gray)"]
    G --> D{"Önceki Geçerli Kare ile Fark >= 0.02?"}
    D -- "Hayır (Donmuş)" --> S["Kareyi Atla"]
    D -- "Evet (Geçerli)" --> Y["Orijinal BGR Kare + Gerçek timestamp & dt Üret"]
```

---

## 3. Metotlar Özeti (Ne İşe Yararlar?)

| Metot | Tür | Ne Yapar? |
| :--- | :---: | :--- |
| **`iter_clean_frames()`** | Ana API *(Generator)* | Videoyu kare kare okur, donmuş kareleri atlar; bellek dostu biçimde `(frame_idx, timestamp_sec, dt, frame)` döndürür. |
| **`inspect_video()`** | Ana API *(Denetçi)* | Tek videonun çözünürlük, FPS, süre ve şartlara uygunluk (`meets_spec`) kontrolünü yapar; `check_duplicates=True` ise donmuş kare oranını ve fark istatistiklerini hesaplar. |
| **`load_preprocess_config()`** | Yardımcı *(Ayar)* | `configs/default.yaml` içindeki `preprocess` ayarlarını okur; eksikse güvenli varsayılan değerleri döndürür. |
| **`_to_diff_gray()`** | İç Yardımcı *(DIP)* | Hızlı karşılaştırma için kareyi gri tona çevirip en-boy oranını koruyarak `320 px` genişliğe küçültür. |
| **`_status_label()` / `_print_report_table()` / `_save_report()`** | İç Yardımcı *(Rapor)* | Sonuçlara `[OK]` / `[UYARI]` / `[HATA]` etiketi verir, terminalde özet tablo basar ve istenirse `.csv` / `.json` kaydeder. |
| **`main()`** | CLI | Verilen klasördeki tüm videoları topluca denetleyip raporlar. |

---

## 4. Kilit Tasarım Notları (Sunumluk Hap Bilgiler)

- **Dosyaya dokunmaz:** Orijinal `.mp4` dosyalarını değiştirmez/yeniden kodlamaz; filtrelemeyi anlık (*on-the-fly*) yapar ve sonraki aşamalara **orijinal çözünürlükte** kare verir.
- **Gerçek zaman adımı (`dt`):** Donmuş kare atlandığında hız hesabının şaşmaması için sabit `1/fps` yerine bir önceki geçerli kareden geçen **gerçek süre (`dt`)** üretilir.
- **Hızlı Çalıştırma (CLI):**
  ```bash
  python -m src.preprocess --dir data/dev --check-duplicates
  ```
