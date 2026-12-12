"""Modul implementasi diferensiasi numerik 2D secara mandiri (from scratch).

Mencakup:
- Padding 2D manual (mode replicate dan zero) tanpa np.pad.
- Operasi filter/konvolusi spasial 2D dalam dua varian:
  1. convolve2d_loop: nested-loop Python murni sebagai referensi & benchmark.
  2. convolve2d_vectorized: vektorisasi array slicing NumPy tanpa fungsi
     konvolusi bawaan pustaka.
- Operator turunan numerik Sobel (3x3), Prewitt (3x3), dan Roberts (2x2).
- Perhitungan magnitudo gradien Euclidean (L2), aproksimasi L1, arah gradien,
  normalisasi ke [0, 255], serta binerisasi ambang batas (thresholding).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# Matriks kernel standar sesuai spesifikasi Topik 09
SOBEL_GX: np.ndarray = np.array(
    [
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

SOBEL_GY: np.ndarray = np.array(
    [
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ],
    dtype=np.float64,
)

PREWITT_GX: np.ndarray = np.array(
    [
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

PREWITT_GY: np.ndarray = np.array(
    [
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

ROBERTS_GX: np.ndarray = np.array(
    [
        [1.0, 0.0],
        [0.0, -1.0],
    ],
    dtype=np.float64,
)

ROBERTS_GY: np.ndarray = np.array(
    [
        [0.0, 1.0],
        [-1.0, 0.0],
    ],
    dtype=np.float64,
)

# Faktor pembagi normalisasi agar respons terhadap bidang linier I(x, y) = ax + by
# tepat menghasilkan magnitudo turunan analitik sqrt(a^2 + b^2) pada langkah kisi h.
OPERATOR_SCALE_DIVISORS: Dict[str, float] = {
    "sobel": 8.0,
    "prewitt": 6.0,
    "roberts": float(np.sqrt(2.0)),
}

SUPPORTED_OPERATORS: Tuple[str, ...] = ("sobel", "prewitt", "roberts")


@dataclass(frozen=True)
class GradientResult:
    """Struktur data tak-terubah untuk keluaran perhitungan gradien citra."""

    operator: str
    gx: np.ndarray
    gy: np.ndarray
    cartesian_gx: np.ndarray
    cartesian_gy: np.ndarray
    magnitude: np.ndarray
    magnitude_l1: np.ndarray
    angle: np.ndarray
    normalized: bool


@dataclass(frozen=True)
class EdgeDetectionOutput:
    """Struktur data tak-terubah untuk hasil lengkap deteksi tepi citra."""

    operator: str
    gradient: GradientResult
    magnitude_display: np.ndarray
    binary_edge: np.ndarray
    threshold: float


def get_operator_kernels(operator: str) -> Tuple[np.ndarray, np.ndarray]:
    """Mengembalikan salinan pasangan kernel (Gx, Gy) untuk operator terpilih."""
    key = operator.strip().lower()
    if key == "sobel":
        return SOBEL_GX.copy(), SOBEL_GY.copy()
    if key == "prewitt":
        return PREWITT_GX.copy(), PREWITT_GY.copy()
    if key == "roberts":
        return ROBERTS_GX.copy(), ROBERTS_GY.copy()
    raise ValueError(
        f"Operator tidak dikenal: '{operator}'. Pilihan valid: {SUPPORTED_OPERATORS}"
    )


def pad_image_2d(
    image: np.ndarray,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
    mode: str = "replicate",
) -> np.ndarray:
    """Menambahkan padding tepi pada citra 2D secara mandiri tanpa np.pad.

    Parameter:
        image: Citra 2D masukan (H, W).
        pad_top, pad_bottom, pad_left, pad_right: Jumlah baris/kolom padding >= 0.
        mode: 'replicate' (duplikasi piksel tepi) atau 'zero' (nilai nol).
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Citra untuk padding harus 2D, diterima bentuk: {arr.shape}")
    if min(pad_top, pad_bottom, pad_left, pad_right) < 0:
        raise ValueError("Seluruh parameter ukuran padding harus bernilai >= 0.")

    h_in, w_in = arr.shape
    if h_in == 0 or w_in == 0:
        raise ValueError("Citra masukan tidak boleh kosong.")

    h_out = h_in + pad_top + pad_bottom
    w_out = w_in + pad_left + pad_right
    padded = np.zeros((h_out, w_out), dtype=np.float64)

    y_end = pad_top + h_in
    x_end = pad_left + w_in
    padded[pad_top:y_end, pad_left:x_end] = arr

    pad_mode = mode.strip().lower()
    if pad_mode == "zero":
        return padded
    if pad_mode != "replicate":
        raise ValueError(f"Mode padding tidak didukung: '{mode}'. Gunakan 'replicate' atau 'zero'.")

    # Isi tepi atas dan bawah pada rentang kolom isi
    if pad_top > 0:
        padded[:pad_top, pad_left:x_end] = arr[0:1, :]
    if pad_bottom > 0:
        padded[y_end:, pad_left:x_end] = arr[-1:, :]

    # Isi tepi kiri dan kanan (termasuk empat sudut sekaligus)
    if pad_left > 0:
        padded[:, :pad_left] = padded[:, pad_left : pad_left + 1]
    if pad_right > 0:
        padded[:, x_end:] = padded[:, x_end - 1 : x_end]

    return padded


def _compute_padding_sizes(kernel_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """Menentukan ukuran padding asimetris/simetris untuk kernel ganjil (3x3) dan genap (2x2).

    Untuk kernel 3x3 -> (1, 1, 1, 1) berpusat pada (y, x).
    Untuk kernel 2x2 -> (0, 1, 0, 1) sehingga jendela mencakup [y..y+1, x..x+1].
    """
    kh, kw = kernel_shape
    if kh < 1 or kw < 1:
        raise ValueError(f"Dimensi kernel harus >= 1, diterima: {kernel_shape}")
    pad_top = (kh - 1) // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = (kw - 1) // 2
    pad_right = kw - 1 - pad_left
    return pad_top, pad_bottom, pad_left, pad_right


def _validate_2d_inputs(
    image: np.ndarray,
    kernel: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Memvalidasi citra 2D dan kernel 2D lalu mengonversi ke float64."""
    img = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Citra masukan harus 2D, diterima bentuk: {img.shape}")
    if ker.ndim != 2:
        raise ValueError(f"Kernel harus 2D, diterima bentuk: {ker.shape}")
    return img, ker


def convolve2d_loop(
    image: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "replicate",
    flip_kernel: bool = False,
) -> np.ndarray:
    """Menerapkan filter spasial 2D menggunakan nested-loop Python murni (from scratch).

    Bawaan flip_kernel=False menjalankan korelasi spasial sesuai konvensi
    masker diferensiasi citra (Gonzalez & Woods, 2018); set flip_kernel=True
    untuk konvolusi matematis murni dengan pembalikan kernel 180 derajat.
    """
    img, ker = _validate_2d_inputs(image, kernel)
    if flip_kernel:
        ker = ker[::-1, ::-1]

    h_in, w_in = img.shape
    kh, kw = ker.shape
    pad_top, pad_bottom, pad_left, pad_right = _compute_padding_sizes((kh, kw))
    padded = pad_image_2d(img, pad_top, pad_bottom, pad_left, pad_right, mode=pad_mode)

    output = np.zeros((h_in, w_in), dtype=np.float64)
    for y in range(h_in):
        for x in range(w_in):
            acc = 0.0
            for ky in range(kh):
                for kx in range(kw):
                    acc += padded[y + ky, x + kx] * ker[ky, kx]
            output[y, x] = acc
    return output


def convolve2d_vectorized(
    image: np.ndarray,
    kernel: np.ndarray,
    pad_mode: str = "replicate",
    flip_kernel: bool = False,
) -> np.ndarray:
    """Menerapkan filter spasial 2D from scratch berbasis vektorisasi array slicing.

    Alih-alih meloop setiap piksel (H * W iterasi), fungsi ini hanya meloop
    elemen kernel (4 elemen untuk 2x2 atau 9 elemen untuk 3x3) dan mengakumulasi
    irisan matriks tergeser pada presisi float64. Hasilnya identik dengan
    convolve2d_loop hingga batas galat pembulatan mesin (~1e-12).
    """
    img, ker = _validate_2d_inputs(image, kernel)
    if flip_kernel:
        ker = ker[::-1, ::-1]

    h_in, w_in = img.shape
    kh, kw = ker.shape
    pad_top, pad_bottom, pad_left, pad_right = _compute_padding_sizes((kh, kw))
    padded = pad_image_2d(img, pad_top, pad_bottom, pad_left, pad_right, mode=pad_mode)

    output = np.zeros((h_in, w_in), dtype=np.float64)
    for ky in range(kh):
        for kx in range(kw):
            weight = ker[ky, kx]
            if weight != 0.0:
                output += weight * padded[ky : ky + h_in, kx : kx + w_in]
    return output


def compute_gradient(
    image: np.ndarray,
    operator: str,
    *,
    h: float = 1.0,
    normalized: bool = False,
    pad_mode: str = "replicate",
    method: str = "vectorized",
) -> GradientResult:
    """Menghitung komponen gradien, magnitudo, dan arah untuk operator terpilih.

    Parameter:
        image: Citra keabuan 2D (otomatis diproses sebagai float64).
        operator: Salah satu dari 'sobel', 'prewitt', atau 'roberts'.
        h: Jarak antar-simpul kisi piksel (bawaan 1.0 piksel).
        normalized: Jika True, gradien diskalakan dengan pembagi diferensiasi
            eksak (8*h untuk Sobel, 6*h untuk Prewitt, sqrt(2)*h untuk Roberts).
        pad_mode: 'replicate' atau 'zero'.
        method: 'vectorized' atau 'loop'.
    """
    if h <= 0.0:
        raise ValueError(f"Jarak langkah kisi h harus positif, diterima: {h}")

    op_key = operator.strip().lower()
    kx, ky = get_operator_kernels(op_key)

    conv_fn = (
        convolve2d_vectorized
        if method == "vectorized"
        else convolve2d_loop
        if method == "loop"
        else None
    )
    if conv_fn is None:
        raise ValueError(f"Metode konvolusi tidak valid: '{method}'. Gunakan 'vectorized' atau 'loop'.")

    raw_gx = conv_fn(image, kx, pad_mode=pad_mode, flip_kernel=False)
    raw_gy = conv_fn(image, ky, pad_mode=pad_mode, flip_kernel=False)

    if op_key == "roberts":
        # Pemulihan komponen gradien Kartesius (dI/dx, dI/dy) dari selisih diagonal 45 deg
        # raw_gx = I(y, x) - I(y+h, x+h)  ~ -h*(Ix + Iy)
        # raw_gy = I(y, x+h) - I(y+h, x)  ~  h*(Ix - Iy)
        cart_gx = (raw_gy - raw_gx) / (2.0 * h)
        cart_gy = -(raw_gx + raw_gy) / (2.0 * h)
        angle = np.arctan2(cart_gy, cart_gx)
    else:
        divisor = OPERATOR_SCALE_DIVISORS[op_key] * h
        cart_gx = raw_gx / divisor
        cart_gy = raw_gy / divisor
        angle = np.arctan2(cart_gy, cart_gx)

    if normalized:
        scale_div = OPERATOR_SCALE_DIVISORS[op_key] * h
        gx = raw_gx / scale_div
        gy = raw_gy / scale_div
    else:
        gx = raw_gx
        gy = raw_gy

    magnitude = np.sqrt(gx * gx + gy * gy)
    magnitude_l1 = np.abs(gx) + np.abs(gy)

    return GradientResult(
        operator=op_key,
        gx=gx,
        gy=gy,
        cartesian_gx=cart_gx,
        cartesian_gy=cart_gy,
        magnitude=magnitude,
        magnitude_l1=magnitude_l1,
        angle=angle,
        normalized=normalized,
    )


def normalize_to_uint8(
    array: np.ndarray,
    scale_max: float | None = None,
) -> np.ndarray:
    """Memetakan array float64 non-negatif ke rentang tampilan [0, 255]."""
    arr = np.asarray(array, dtype=np.float64)
    if scale_max is not None:
        if scale_max <= 0.0:
            raise ValueError(f"scale_max harus positif, diterima: {scale_max}")
        denom = float(scale_max)
    else:
        max_val = float(np.max(arr))
        if max_val <= 1e-12:
            return np.zeros_like(arr, dtype=np.float64)
        denom = max_val
    return np.clip((arr / denom) * 255.0, 0.0, 255.0)


def apply_threshold(magnitude: np.ndarray, threshold: float) -> np.ndarray:
    """Menerapkan binerisasi ambang batas (thresholding) pada peta magnitudo.

    Piksel dengan M(x, y) >= T diberi nilai 255 (tepi), selainnya 0 (latar).
    """
    if threshold < 0.0:
        raise ValueError(f"Nilai ambang batas T tidak boleh negatif: {threshold}")
    mag = np.asarray(magnitude, dtype=np.float64)
    return np.where(mag >= threshold, 255, 0).astype(np.uint8)


def detect_edges(
    image: np.ndarray,
    operator: str,
    threshold: float = 50.0,
    *,
    normalize_magnitude: bool = True,
    normalized_gradient: bool = False,
    pad_mode: str = "replicate",
    method: str = "vectorized",
) -> EdgeDetectionOutput:
    """Menjalankan pipeline lengkap deteksi tepi: gradien -> normalisasi -> thresholding."""
    grad = compute_gradient(
        image=image,
        operator=operator,
        h=1.0,
        normalized=normalized_gradient,
        pad_mode=pad_mode,
        method=method,
    )
    mag_disp = (
        normalize_to_uint8(grad.magnitude)
        if normalize_magnitude
        else np.clip(grad.magnitude, 0.0, 255.0)
    )
    binary = apply_threshold(mag_disp, threshold)
    return EdgeDetectionOutput(
        operator=grad.operator,
        gradient=grad,
        magnitude_display=mag_disp,
        binary_edge=binary,
        threshold=float(threshold),
    )
