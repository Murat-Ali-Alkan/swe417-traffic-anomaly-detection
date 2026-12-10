# 00 — Sunum Hap Bilgileri (10 Satırda Tüm Sistem)

> Hoca *"X için ne kullandınız?"* dediğinde tek nefeste cevap kartı:

1. **Donmuş Kare Temizleme** → Ardışık Kare Farkı (Frame Differencing)
2. **Nesne Tespiti & Takip** → YOLO26m + ByteTrack (Agnostic NMS)
3. **Yörünge, Hız & İvme** → Medyan + Savitzky-Golay Filtresi
4. **Perspektif Normalizasyonu** → Araç Boyuna Göre Hız Ölçekleme (`bl/s`)
5. **Otomatik ROI (Yol Maskesi)** → Morfoloji (Closing + Dilation)
6. **Şerit Yönü & Ters Yön (`wrong_way`)** → Leave-One-Track-Out (LOTO) + Kosinüs Benzerliği
7. **Ani Yavaşlama (`sudden_decel`)** → Boylamasına İvme + Bağıl Hız Düşüşü
8. **Kıl Payı Atlatma (`near_miss`)** → TTC / CPA + Kaçınma Freni / Savrulma
9. **Çarpışma Doğrulama (`collision`)** → Lokal Farnebäck Optical Flow + Sobel Kenar Enerjisi (+ OSD)
10. **Sunum & Test Değerlendirmesi** → OpenCV HUD + Zaman Toleranslı F1 / FAR / Confusion Matrisi
