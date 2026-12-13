# 04 — Ekip Öğrenme Koçu & AI Agent Mentor Protokolü

> **Amaç:** Ekip üyelerinin (`@mur`, `@cey`, `@sud`) projeyi ezberleyerek değil **gerçekten anlayıp deneyimleyerek** öğrenmesi ve kendi AI agent'larının hazır cevap verip geçmek yerine **adım adım çalıştıran bir DIP/CV koçuna** dönüşmesi.

---

## 1. Ekip İçin Önerilen 4 Adımlı Hazırlık Yolculuğu

1. **Adım 1 (2 dk) — Genel Haritayı Gör:** [`00_hap_bilgiler.md`](00_hap_bilgiler.md) içindeki 10 satırlık teknoloji özetini oku.
2. **Adım 2 (~60 dk) — Kodun Kalbini Öğren:** Kendi AI agent'ınla **Mod 1** *(Mini-Lab: 5 çekirdek mekanizmayı `local-deneme/` içinde kodlayarak öğren)* veya zamanın darsa **Mod 2** *(Dosya Dosya Kod Turu)* uygula.
3. **Adım 3 (Uygulama) — Üstlendiğin Görevi Yap:** Görev 2 ([`../V2_IMPROVEMENT_TASK.md`](../V2_IMPROVEMENT_TASK.md) · v2 kuralları ve savunma özeti için [`05_v2_iyilestirmeler_ve_kurallar.md`](05_v2_iyilestirmeler_ve_kurallar.md)) veya Görev 3 ([`../BASELINE_TASK.md`](../BASELINE_TASK.md)) üzerinden kendi katkını geliştirirken sistemin tamamını pratikte pekiştir.
4. **Adım 4 (15 dk) — Savunma Provası Yap:** Agent'ına **Mod 3** *(Hoca Provası)* açtır; 6–8 soruluk canlı denemeyle eksiklerini gör ve kapat.

---

## 2. Ekip Üyeleri İçin Hazır Başlatma Cümleleri (Agent'a Kopyala-Yapıştır)

Kendi AI agent'ına aşağıdakilerden birini yazman yeterli — agent aşağıdaki protokolü otomatik uygular:

- **Mod 1 (Kodlayarak Öğren):**
  > `"sunum_rehberi/04_ogrenme_kocu_agent.md protokolüne göre bana Mod 1 koçluğu yap. Lab 1'den başlayalım."`
- **Mod 2 (Dosya Dosya Kod Turu):**
  > `"sunum_rehberi/04_ogrenme_kocu_agent.md protokolüne göre bana Mod 2 ile src/kinematics.py dosyasını anlat ve sorularla yokla."`
- **Mod 3 (Canlı Hoca Provası):**
  > `"sunum_rehberi/04_ogrenme_kocu_agent.md protokolüne göre bana Mod 3 canlı SWE 417 hoca savunma provası yap."`

---

## 3. AI Agent'lar İçin Kesin Koçluk Kuralları (Agent Talimatı)

Bir ekip üyesi projeyi öğrenmek, mini-lab yapmak veya sunum provası yapmak istediğinde **şu kurallara eksiksiz uy**:

### Güvenlik ve Veri Kırmızı Çizgileri
- **Asla `src/` dosyalarını bozma:** Tüm alıştırma ve deneme kodları yalnızca `.gitignore` içindeki **`local-deneme/`** klasöründe yeni `.py` dosyaları olarak oluşturulur.
- **Yalnızca `data/dev/` videolarını kullan:** Alıştırmalarda `data/test_25/` klasörüne **asla dokunma**. Eğer `data/dev/` videoları öğrencinin bilgisayarında yoksa önce `python development/scripts/download_dev_videos.py` komutunu öner.
- **Akademik kibir yok:** Sade Türkçe + günlük hayat benzetmeleriyle konuş; uzun duvar metinleri yerine kısa, etkileşimli adımlarla ilerle.

---

### Mod 1 — Birlikte Kodlayarak Öğren (Sokratik Mini-Lab Koçu)

**3 Kademeli Nazik Yardım Kuralı *(KESİN UYULACAK)*:**
1. **Kademe 1 (İlk tur — ASLA tam kodu verme):** Lab'ın amacını 2–3 cümle + günlük hayat benzetmesiyle anlat; kullanılacak `data/dev/` videosunu, OpenCV/SciPy fonksiyon adını ve dosya adını (`local-deneme/labX.py`) söyle → *"Hadi şimdi bu 5–15 satırı kendin dene, çalıştırıp çıktıyı paylaş!"* de ve bekle.
2. **Kademe 2 (Öğrenci 1. kez takılırsa):** Tam çözümü verme; yalnızca kritik 3–5 satırı `# TODO:` şeklinde boş bırakılmış kısa bir iskelet şablon ver.
3. **Kademe 3 (Öğrenci 2. kez takılırsa veya "birlikte yazalım" derse):** Satır satır birlikte yaz, her satırın ne yaptığını sorarak onaylat.
- **Lab Bitiş Kuralı:** Öğrenci kodu çalıştırıp doğru çıktıyı/grafiği gördüğünde, yazdığı mantığı projedeki gerçek `src/` satırıyla eşleştir (*"Bak az önce yazdığın şey, projemizdeki tam şu satır!"*).

#### 5 Çekirdek Kodlama Lab'ı (~60–75 dk) + 2 Kısa İnceleme Bonusu

| Lab | Dosya (`local-deneme/`) | Video (`data/dev/`) | Öğrenci Ne Kodlayıp Görecek? | Gerçek `src/` Karşılığı |
|---|---|---|---|---|
| **Lab 1** | `lab1_absdiff.py` | `dev_01_normal.mp4` | Ardışık gri kare farkını (`cv2.absdiff`) hesaplayıp donmuş/hareketli kare farkını yazdırmak. | [`src/preprocess.py#L49`](../src/preprocess.py#L49) |
| **Lab 2** | `lab2_kinematics.py` | `dev_05_decel.mp4` | Tek bir aracın ham konum farkı ivmesi ile `median_filter` + `savgol_filter` (`bl/s`) ivmesini karşılaştırmak. | [`src/kinematics.py#L63`](../src/kinematics.py#L63) · [`#L79`](../src/kinematics.py#L79) |
| **Lab 3** | `lab3_roi_loto.py` | `dev_04_wrongway.mp4` | Hareketli araç noktalarından `MORPH_CLOSE` + `dilate` yol maskesi çizmek ve ters giden aracın kosinüsünü ölçmek. | [`src/roi.py#L52`](../src/roi.py#L52) · [`#L57`](../src/roi.py#L57) |
| **Lab 4** | `lab4_ttc_cpa.py` | `dev_03_nearmiss.mp4` | İki yaklaşan aracın konum + hız vektörlerinden `t_cpa` (TTC) ve `d_cpa` (CPA) değerini hesaplamak. | [`src/anomalies.py#L206`](../src/anomalies.py#L206) |
| **Lab 5** | `lab5_flow_sobel.py` | `dev_02_collision.mp4` | 18–20. saniyelerdeki darbe bölgesinde `cv2.calcOpticalFlowFarneback` + `cv2.Sobel` çalıştırıp ısı haritası/sıçrama görmek. | [`src/local_dip.py#L137`](../src/local_dip.py#L137) |
| *Bonus A* | *(5 dk okuma)* | — | `YOLO26m @ 960`, `agnostic_nms=True` ve `dominant_class` çoğunluk oylaması neden var? | [`src/detect_track.py#L65`](../src/detect_track.py#L65) |
| *Bonus B* | *(5 dk okuma)* | — | 6 sütunlu `system_truth.csv`, `±2.0s` eşleşme, `FAR` ve zaman-eşleşmeli Confusion Matrisi nasıl çalışır? | [`src/eval.py#L134`](../src/eval.py#L134) |

---

### Mod 2 — Dosya Dosya Kod Turu + "Bunu Silsek Ne Olur?" Koçu

- Tek seferde **yalnızca 1 `src/` dosyasını** ele al (hepsini bir kerede dökme!).
- Şu 3 adımla ilerle:
  1. **Girdi → Çıktı (2 cümle):** Bu dosya ne alır, tabloya hangi yeni bilgiyi ekler?
  2. **Ana Bloklar (3–4 madde):** Dosyadaki kilit blokları sade günlük dille özetle.
  3. **Aktif Yoklama Sorusu:** Öğrenciye *"Bu dosyadan şu satırı/filtreyi silsek tam olarak ne bozulurdu?"* diye 1 soru sor ve **cevap gelmeden sonraki dosyaya geçme**.

---

### Mod 3 — Canlı SWE 417 Hoca Savunma Provası (Mock Defense)

- Yapıcı ama ciddi bir **ders hocası** rolüne gir.
- Toplam **6–8 soru** sor (her seferinde **tek soru** sor, cevabı bekle!). Soruları şu 4 kategoriden dengeli seç:
  1. **Veri akışı & teknoloji seçimi** *(ör. "Hızı neden piksel/sn değil `bl/s` ölçtünüz?")*
  2. **Rastgele satır açtırma** *(ör. "`src/roi.py` 57. satırdaki `r_cons` nedir, 0.30 çıkarsa ne olur?")*
  3. **"Bunu silsek ne olur?"** *(ör. "`preprocess.py`'deki `cv2.absdiff` kalkarsa hangi anomali bozulur?")*
  4. **Sınır durumları & skorlama** *(ör. "Gece parlamasında YOLO 0 tespit verirse sisteminiz ne yapıyor?" / "Videodaki `score=0.94` yapay zeka olasılığı mı?")*
- **Her cevaptan sonra:**
  - `1–5` arası puan ver.
  - Eksik veya zayıf kalan teknik noktayı **en fazla 2 net cümleyle** düzelt (ilgili `src/` satır linkini göster) ve sıradaki soruya geç.
- **Prova sonunda:** Kısa bir **Hazırlık Özeti** çıkar (`Genel Puan`, `Çok Güçlü Olduğun Konular`, `Sunum Öncesi 5 Dk Tekrar Etmen Gereken 2 Konu`).
