# Kurulum, Çalıştırma ve Ekip Başlangıç Rehberi

> **Not:** Projenin 10 dakikalık görsel turu, deneysel bulguları ve ara sunum 6 soru-cevap rehberi yerinde korunan [team-onboarding.md](../team-onboarding.md) dosyasında yer alır. Bu rehber, her ekip üyesinin (`@mur`, `@cey`, `@sud`) yeni bir bilgisayarda hızlı kurulum ve günlük ekip ritmi için tek başvuru sayfasıdır.

## 1. Yeni Bilgisayarda İlk Kurulum (5 Dakika — GPU Şart Değil!)

1. **Depoyu klonla ve `Proje/Codes/` klasörüne geç:**
   ```powershell
   cd Proje\Codes
   ```
2. **Yerel ekip kimlik dosyanı oluştur** *(Git'e gitmez, `.gitignore` içindedir)*:
   - `Proje/Codes/` köküne `.agent-me` adında tek satırlık bir dosya aç ve sadece kendi küçük harf kısa etiketini yaz (`mur`, `cey` veya `sud`).
3. **İzole `dip-project` Conda ortamını (Python 3.12) kur:**
   ```powershell
   conda create -n dip-project python=3.12 -y
   conda activate dip-project
   conda env config vars set PYTHONNOUSERSITE=1
   conda deactivate
   conda activate dip-project
   ```
4. **PyTorch, `ffmpeg` ve proje bağımlılıklarını kur:**
   - **NVIDIA GPU varsa (CUDA — FP16):**
     ```powershell
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
     ```
   - **GPU yoksa (CPU veya Apple Silicon Mac):**
     ```powershell
     pip install torch torchvision
     ```
   - **Herkes için ortak paketler:**
     ```powershell
     conda install -c conda-forge ffmpeg -y
     pip install -r requirements.txt
     ```

## 2. Doğrulama & Çalıştırma Komutları (DoD)

- **Kurulum ve Donanım Doğrulama (Otomatik `cuda → mps → cpu`):**
  ```powershell
  python smoke_test.py
  # İsteğe bağlı CPU testi:
  python smoke_test.py --device cpu
  ```
  *(Çıktının sonunda `FAZ 0 SMOKE TEST BASARILI` görünmelidir.)*
- **6 Geliştirme Videosunu İndir (`data/dev/`):**
  ```powershell
  python download_dev_videos.py
  ```
- **25 Mühürlü Test Videosunu İndir (`data/test_25/` — Faz 7'ye kadar geliştirme/ayar yasak!):**
  ```powershell
  python download_test25_videos.py
  ```
- **Katman 0 Ön İşleme Denetimi (`data/dev/`):**
  ```powershell
  python -m src.preprocess --dir data/dev --check-duplicates
  ```
- **Faz 2A & 2B Benchmark Scriptleri (`data/dev/`):**
  ```powershell
  python experiments/phase2a_detector_benchmark.py
  python experiments/phase2b_tracker_benchmark.py
  ```
- **Katman 1–2 Tespit & Takip (`src.detect_track`):**
  ```powershell
  python -m src.detect_track --video data/dev/dev_04_wrongway.mp4 --save-csv outputs/dev_04_tracks.csv
  ```
- **Katman 3 Kinematik (`src.kinematics`):**
  ```powershell
  python -m src.kinematics --tracks-csv outputs/dev_04_tracks.csv --save-csv outputs/dev_04_kinematics.csv
  ```

## 3. Günlük Ekip Ritmi & Çakışma Kuralları
1. İşe başlarken `git pull origin main` çek ve agent'a **`!teamdocs-sync`** yazarak diğer ekip üyelerinin değişikliklerini ve aktif `Scope` kilitlerini gör.
2. Ortak dosyalarda (`src/`, `configs/`, `docs/`) çalışırken mutlaka kendi feature branch'ini aç (`feat/<handle>/<slug>` veya `fix/<handle>/<slug>`) ve PR ile birleştir.
3. `colab-notebooks/` ve `experiments/` içindeki kişisel/deneysel çalışmalarda çakışmayı önlemek için opsiyonel `_<handle>` eki veya `_<handle>/` + `_shared/` klasörü kullanabilirsin. **Tüm `.ipynb` dosyalarında push öncesi mutlaka `Clear All Outputs` yap!**
4. Yalnızca kendi bilgisayarında kalacak çalışma notlarını gitignored `local-notes/` klasörüne koyabilirsin.
5. Oturum bitince **`!teamdocs-handoff`** yaz → yalnızca kendi `docs/agent/handoffs/HANDOFF_<handle>.md` dosyan ve kendi görev satırın çakışmasız güncellensin.
