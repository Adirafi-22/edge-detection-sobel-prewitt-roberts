# Implementasi dan Analisis Perbandingan Operator Diferensiasi Numerik (Sobel, Prewitt, dan Roberts) untuk Deteksi Tepi Citra Digital

Repositori ini berisi implementasi mandiri (*from scratch*) algoritma deteksi tepi citra digital berbasis diferensiasi numerik dua dimensi—meliputi **Operator Sobel (3×3)**, **Operator Prewitt (3×3)**, dan **Operator Roberts (2×2)**—beserta tujuh skenario eksperimen kuantitatif (termasuk uji Monte Carlo multi-seed, ragam derau Gaussian/Salt-and-Pepper/Nyquist, serta kurva 'V' galat pemotongan vs galat pembulatan), pembangkit visualisasi 300 DPI, notebook demo interaktif, dan rangkaian pengujian otomatis (`pytest`).

Seluruh algoritma inti (konversi *grayscale* ITU-R BT.601, *padding* 2D manual, penapisan/konvolusi spasial 2D *nested-loop* & vektorisasi irisan array, komputasi gradien `float64`, *thresholding*, dan metrik evaluasi termasuk Pratt's Figure of Merit) dibangun tanpa memanggil fungsi konvolusi maupun deteksi tepi instan dari pustaka eksternal (`cv2`, `scipy`, atau `skimage`).

## Anggota Kelompok (Kelas 3A - D4)

Program Studi D4 Teknik Informatika, Jurusan Teknik Komputer dan Informatika, Politeknik Negeri Bandung (2026):

| Nama Lengkap | NIM |
| :--- | :---: |
| Adi Rafi Chaerufarizki | 241524001 |
| Amalia Khoerina | 241524003 |
| Ivan Setiawan Ihsan | 241524012 |
| Nauval Khairiyan | 241524021 |

---

## Struktur Direktori

```text
edge-detection-sobel-prewitt-roberts/
├── main.py                              # Antarmuka CLI (run-all & live demo + opsi --show)
├── pyproject.toml                       # Konfigurasi proyek dan dependensi Python
├── requirements.txt                     # Dependensi minimal untuk instalasi pip standar
├── uv.lock                              # Lockfile versi dependensi (uv)
├── notebooks/
│   └── demo.ipynb                       # Notebook demo interaktif (slider threshold, derau, padding)
├── src/
│   ├── __init__.py
│   ├── image_io.py                      # I/O citra, konversi grayscale BT.601, pembangkit citra & derau (Gaussian, S&P, Nyquist)
│   ├── numerical_diff.py                # Padding 2D manual, konvolusi 2D (loop & vektorisasi), Sobel/Prewitt/Roberts
│   ├── metrics.py                       # MSE, RMSE, MAE, PSNR, galat L2, galat sudut, orde p, F1, PFOM
│   ├── experiments.py                   # Orkestrator Skenario 1–5 & penggabung hasil eksperimen
│   ├── experiments_extra.py             # Skenario 6 (Monte Carlo & ragam derau) & Skenario 7 (Kurva 'V' round-off)
│   └── visualization.py                 # Generator 14 diagram hitam-putih & grafik 300 DPI
├── data/
│   ├── citra_geometris_sintetis.png     # Citra uji sintetis geometris (512×512)
│   ├── citra_geometris_ground_truth.png # Peta tepi ground truth eksak
│   ├── citra_medan_analitik.png         # Medan analitik mulus C∞ (512×512)
│   ├── citra_gedung_sate.png            # Foto nyata arsitektur Gedung Sate Bandung (512×512)
│   └── citra_potret_alami.png           # Foto nyata potret NASA Eileen Collins, Public Domain (512×512)
├── outputs/
│   ├── figures/                         # 14 berkas visualisasi & diagram resolusi 300 DPI
│   └── metrics/                         # Rekapitulasi hasil kuantitatif (results.json & *.csv)
└── tests/
    ├── test_numerical_diff.py           # 18 unit test akurasi matematis & edge cases
    ├── test_experiments.py              # 3 integration test pipeline eksperimen
    └── test_crosscheck.py               # Validasi silang (SciPy opsional, brute-force EDT, Skenario 6 & 7)
```

---

## Prasyarat & Langkah Setup

Pastikan **Python 3.11 atau lebih baru** sudah terpasang di perangkat Anda. Pilih salah satu dari dua cara instalasi berikut:

### Opsi 1: Menggunakan `uv` *(Direkomendasikan — cepat dan deterministik)*

1. Clone repositori dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/Adirafi-22/edge-detection-sobel-prewitt-roberts.git
   cd edge-detection-sobel-prewitt-roberts
   ```
2. Pasang seluruh dependensi ke lingkungan virtual `.venv` sesuai `uv.lock`:
   ```bash
   uv sync
   ```
3. Jalankan perintah menggunakan `uv run` (atau aktifkan `.venv`):
   - **Windows PowerShell**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     source .venv/bin/activate
     ```

### Opsi 2: Menggunakan `venv` dan `pip` Standar Python

1. Clone repositori dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/Adirafi-22/edge-detection-sobel-prewitt-roberts.git
   cd edge-detection-sobel-prewitt-roberts
   ```
2. Buat dan aktifkan virtual environment:
   - **Windows PowerShell**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Pasang paket yang dibutuhkan untuk menjalankan eksperimen, visualisasi, dan pengujian:
   ```bash
   pip install -r requirements.txt
   ```

---

## Cara Menjalankan Program

### 1. Menjalankan Pengujian Otomatis (`pytest`)
Verifikasi kesetaraan konvolusi *nested-loop* vs vektorisasi, pemulihan turunan eksak bidang linier, anti-overflow `uint8`, serta orde konvergensi $O(h)$ vs $O(h^2)$:

```bash
pytest -v
```

### 2. Menjalankan Seluruh 7 Skenario Eksperimen & Visualisasi 300 DPI
Perintah ini menjalankan seluruh eksperimen numerik secara deterministik (`seed=42` untuk skenario tunggal dan 20 *seed* independen `100..119` untuk Monte Carlo), memperbarui berkas metrik di `outputs/metrics/`, serta membangkitkan kembali seluruh 14 gambar di `outputs/figures/`:

```bash
python main.py run-all
```

### 3. Menjalankan Mode Live Demo pada Satu Citra Uji (CLI & Notebook)
Mode CLI memudahkan demonstrasi cepat dengan variasi ambang batas (`--threshold`), jenis derau (`--noise-type`: `gaussian`, `salt_pepper`, `nyquist`), level derau (`--noise`), mode padding (`--pad-mode`), serta tampilan jendela langsung (`--show`):

```bash
# Contoh 1: Citra bersih Gedung Sate dengan threshold T = 50
python main.py demo --image data/citra_gedung_sate.png --threshold 50 --noise 0 --out outputs/demo_gedung_sate

# Contoh 2: Citra Potret Alami dengan derau Gaussian sigma = 15 dan tampilkan jendela visual
python main.py demo --image data/citra_potret_alami.png --threshold 45 --noise 15 --show --out outputs/demo_potret_noise

# Contoh 3: Citra Geometris dengan derau impuls Salt-and-Pepper 2%
python main.py demo --image data/citra_geometris_sintetis.png --noise-type salt_pepper --noise 0.02 --threshold 50 --show
```

Untuk demo interaktif berbasis slider (Jupyter / Google Colab), buka `notebooks/demo.ipynb`.

Hasil demo (citra *grayscale*, peta magnitudo, dan peta tepi biner untuk Sobel, Prewitt, dan Roberts) akan disimpan ke direktori tujuan yang ditentukan pada parameter `--out`.

---

## Ringkasan Hasil Eksperimen Utama

| Pengujian Numerik | Sobel (3×3) | Prewitt (3×3) | Roberts (2×2) |
| :--- | :---: | :---: | :---: |
| Orde Konvergensi Empiris $p$ (di simpul piksel) | **1,9915** ($O(h^2)$) | **1,9906** ($O(h^2)$) | **1,0012** ($O(h)$) |
| Galat Sudut Rata-rata pada Kisi $513 \times 513$ | **0,0014°** | 0,0017° | 0,8439° |
| F1-Score Monte Carlo Gaussian ($\sigma = 20, N = 20$ seed) | $0{,}8170 \pm 0{,}0028$ | **$0{,}8202 \pm 0{,}0027$** | $0{,}4128 \pm 0{,}0022$ |
| F1-Score Monte Carlo Salt-and-Pepper (1%, $N = 20$ seed) | $0{,}6838 \pm 0{,}0059$ | **$0{,}6840 \pm 0{,}0059$** | $0{,}6655 \pm 0{,}0063$ |
| F1-Score Interferensi Nyquist pada Citra ($A = 40, T = 25$) | **0,9522** (interior RMSE $3{,}7 \times 10^{-15}$) | 0,1933 (*sidelobe* 1/3) | 0,1338 |
| F1-Score Ambang Gradien Fisik Tetap ($\sigma = 15, |\nabla I| \ge 25$) | 0,9941 | **0,9962** | 0,2319 |
| Rasio Variansi Derau Putih $\mathrm{Var}(G)/\sigma^2$ | 0,1888 (teori 0,1875) | 0,1677 (teori 0,1667) | 1,0037 (teori 1,0000) |
| Kebocoran Frekuensi Nyquist (RMS) | **3,42 × 10⁻¹⁵** (nol penuh) | 0,9421 (*sidelobe* 1/3) | 39,92 |
| Percepatan Vektorisasi vs *Nested-Loop* ($256 \times 256$) | **273,3×** (`max_diff = 0`) | **235,4×** (`max_diff = 0`) | **169,0×** (`max_diff = 0`) |

Selain itu, **Skenario 7 (Kurva 'V' Galat Pemotongan vs Pembulatan)** pada $f(x)=\sin(x)$ ($x_0=1{,}0$) memverifikasi presisi ganda IEEE 754 (`float64`): beda terpusat mencapai galat minimum $3{,}76 \times 10^{-13}$ pada $h_{\mathrm{opt}} \approx 5{,}62 \times 10^{-6}$, jauh lebih teliti dibanding beda maju ($2{,}53 \times 10^{-9}$ pada $h_{\mathrm{opt}} \approx 5{,}62 \times 10^{-9}$) maupun presisi tunggal `float32` ($9{,}24 \times 10^{-7}$ pada $h_{\mathrm{opt}} \approx 4{,}64 \times 10^{-4}$).

Seluruh data lengkap dapat dilihat pada `outputs/metrics/results.json`, berkas CSV di `outputs/metrics/`, dan 14 grafik 300 DPI di `outputs/figures/`.

## Atribusi Citra Uji Publik
- `data/citra_gedung_sate.png`: Diadaptasi dari foto *Gedung Sate Bandung* karya Gunawan Kartapranata melalui Wikimedia Commons (lisensi CC BY-SA).
- `data/citra_potret_alami.png`: Diadaptasi dari potret *Commander Eileen Collins (GPN-2000-001177)* milik NASA melalui Wikimedia Commons (Public Domain).
