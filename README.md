# Implementasi dan Analisis Perbandingan Operator Diferensiasi Numerik (Sobel, Prewitt, dan Roberts) untuk Deteksi Tepi Citra Digital

Repositori ini berisi implementasi mandiri (*from scratch*) algoritma deteksi tepi citra digital berbasis diferensiasi numerik dua dimensi—meliputi **Operator Sobel (3×3)**, **Operator Prewitt (3×3)**, dan **Operator Roberts (2×2)**—beserta lima skenario eksperimen kuantitatif, pembangkit visualisasi 300 DPI, dan rangkaian pengujian otomatis (`pytest`).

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
├── main.py                              # Antarmuka CLI (run-all & live demo)
├── pyproject.toml                       # Konfigurasi proyek dan dependensi Python
├── uv.lock                              # Lockfile versi dependensi (uv)
├── src/
│   ├── __init__.py
│   ├── image_io.py                      # I/O citra, konversi grayscale BT.601, pembangkit citra & derau
│   ├── numerical_diff.py                # Padding 2D manual, konvolusi 2D (loop & vektorisasi), Sobel/Prewitt/Roberts
│   ├── metrics.py                       # MSE, RMSE, MAE, PSNR, galat L2, galat sudut, orde p, F1, PFOM
│   ├── experiments.py                   # Orkestrator 5 skenario eksperimen numerik
│   └── visualization.py                 # Generator 12 diagram hitam-putih & grafik 300 DPI
├── data/
│   ├── citra_geometris_sintetis.png     # Citra uji sintetis geometris (512×512)
│   ├── citra_geometris_ground_truth.png # Peta tepi ground truth eksak
│   ├── citra_medan_analitik.png         # Medan analitik mulus C∞ (512×512)
│   ├── citra_gedung_sate.png            # Foto nyata arsitektur Gedung Sate Bandung (512×512)
│   └── citra_potret_alami.png           # Foto nyata potret NASA Eileen Collins, Public Domain (512×512)
├── outputs/
│   ├── figures/                         # 12 berkas visualisasi & diagram resolusi 300 DPI
│   └── metrics/                         # Rekapitulasi hasil kuantitatif (results.json & *.csv)
└── tests/
    ├── test_numerical_diff.py           # 18 unit test akurasi matematis & edge cases
    └── test_experiments.py              # 3 integration test pipeline eksperimen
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
   pip install numpy matplotlib pillow pytest
   ```

---

## Cara Menjalankan Program

### 1. Menjalankan Pengujian Otomatis (`pytest`)
Verifikasi kesetaraan konvolusi *nested-loop* vs vektorisasi, pemulihan turunan eksak bidang linier, anti-overflow `uint8`, serta orde konvergensi $O(h)$ vs $O(h^2)$:

```bash
pytest -v
```

### 2. Menjalankan Seluruh 5 Skenario Eksperimen & Visualisasi 300 DPI
Perintah ini menjalankan seluruh eksperimen numerik secara deterministik (`seed=42`), memperbarui berkas metrik di `outputs/metrics/`, serta membangkitkan kembali seluruh 12 gambar di `outputs/figures/`:

```bash
python main.py run-all
```

### 3. Menjalankan Mode Live Demo pada Satu Citra Uji
Mode ini memudahkan demonstrasi cepat pada satu citra masukan dengan variasi ambang batas (`--threshold`) dan derau Gaussian (`--noise`):

```bash
# Contoh 1: Citra bersih Gedung Sate dengan threshold T = 50
python main.py demo --image data/citra_gedung_sate.png --threshold 50 --noise 0 --out outputs/demo_gedung_sate

# Contoh 2: Citra Potret Alami dengan derau Gaussian sigma = 15 dan threshold T = 45
python main.py demo --image data/citra_potret_alami.png --threshold 45 --noise 15 --out outputs/demo_potret_noise
```

Hasil demo (citra *grayscale*, peta magnitudo, dan peta tepi biner untuk Sobel, Prewitt, dan Roberts) akan disimpan ke direktori tujuan yang ditentukan pada parameter `--out`.

---

## Ringkasan Hasil Eksperimen Utama

| Pengujian Numerik | Sobel (3×3) | Prewitt (3×3) | Roberts (2×2) |
| :--- | :---: | :---: | :---: |
| Orde Konvergensi Empiris $p$ (di simpul piksel) | **1,9915** ($O(h^2)$) | **1,9906** ($O(h^2)$) | **1,0012** ($O(h)$) |
| Galat Sudut Rata-rata pada Kisi $513 \times 513$ | **0,0014°** | 0,0017° | 0,8439° |
| F1-Score Citra Geometris Berderau ($\sigma = 20, T = 50$) | **0,8123** | **0,8192** | 0,4133 |
| Rasio Variansi Derau Putih $\mathrm{Var}(G)/\sigma^2$ | 0,1888 (teori 0,1875) | 0,1677 (teori 0,1667) | 1,0037 (teori 1,0000) |
| Kebocoran Frekuensi Nyquist (RMS) | **3,42 × 10⁻¹⁵** (nol penuh) | 0,9421 (*sidelobe* 1/3) | 39,92 |
| Percepatan Vektorisasi vs *Nested-Loop* ($256 \times 256$) | **273,3×** (`max_diff = 0`) | **235,4×** (`max_diff = 0`) | **169,0×** (`max_diff = 0`) |

Seluruh data lengkap dapat dilihat pada `outputs/metrics/results.json`, berkas CSV di `outputs/metrics/`, dan 12 grafik 300 DPI di `outputs/figures/`.

## Atribusi Citra Uji Publik
- `data/citra_gedung_sate.png`: Diadaptasi dari foto *Gedung Sate Bandung* karya Gunawan Kartapranata melalui Wikimedia Commons (lisensi CC BY-SA).
- `data/citra_potret_alami.png`: Diadaptasi dari potret *Commander Eileen Collins (GPN-2000-001177)* milik NASA melalui Wikimedia Commons (Public Domain).
