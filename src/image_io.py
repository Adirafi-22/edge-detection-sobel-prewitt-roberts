"""Modul I/O citra, konversi grayscale manual, pembangkit citra uji, dan derau.

Seluruh fungsi bersifat murni (tidak memodifikasi array masukan di tempat)
dan mengembalikan citra numerik bertipe float64 untuk menjaga presisi
komputasi diferensiasi numerik.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

# Bobot luminansi standar ITU-R BT.601 untuk konversi RGB -> Grayscale
LUMA_WEIGHT_R: float = 0.299
LUMA_WEIGHT_G: float = 0.587
LUMA_WEIGHT_B: float = 0.114
MAX_INTENSITY: float = 255.0


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Membaca berkas citra dari disk sebagai array RGB uint8 (H, W, 3)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Berkas citra tidak ditemukan: {file_path}")

    with Image.open(file_path) as img:
        rgb_img = img.convert("RGB")
        return np.array(rgb_img, dtype=np.uint8, copy=True)


def rgb_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Mengonversi citra RGB (atau 2D) menjadi citra keabuan float64 secara mandiri.

    Menggunakan kombinasi linier luminansi ITU-R BT.601:
        Y = 0.299 * R + 0.587 * G + 0.114 * B
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr.copy()
    if arr.ndim == 3 and arr.shape[2] >= 3:
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        return LUMA_WEIGHT_R * r + LUMA_WEIGHT_G * g + LUMA_WEIGHT_B * b
    raise ValueError(
        f"Citra masukan harus berdimensi 2D atau 3D RGB/RGBA, diterima: {arr.shape}"
    )


def save_grayscale_image(image: np.ndarray, path: str | Path) -> None:
    """Menyimpan citra keabuan 2D ke berkas PNG dengan pemotongan aman [0, 255]."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Citra keabuan harus 2D, diterima bentuk: {arr.shape}")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.round(arr), 0.0, MAX_INTENSITY).astype(np.uint8)
    Image.fromarray(clipped, mode="L").save(out_path)


def extract_discrete_boundary(region_map: np.ndarray) -> np.ndarray:
    """Mengekstrak peta tepi biner (0/255) tepat pada batas perubahan label piksel.

    Sebuah piksel ditandai sebagai tepi ground-truth apabila nilainya berbeda
    dari minimal satu tetangga 4-terhubung (atas, bawah, kiri, kanan).
    """
    if region_map.ndim != 2:
        raise ValueError("region_map harus berupa array 2D.")

    edges = np.zeros(region_map.shape, dtype=np.uint8)
    diff_h = region_map[:, 1:] != region_map[:, :-1]
    diff_v = region_map[1:, :] != region_map[:-1, :]

    edges[:, 1:] |= diff_h.astype(np.uint8)
    edges[:, :-1] |= diff_h.astype(np.uint8)
    edges[1:, :] |= diff_v.astype(np.uint8)
    edges[:-1, :] |= diff_v.astype(np.uint8)
    return edges * 255


def generate_synthetic_geometric(
    size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Membangkitkan citra sintetis geometris 2D beserta ground-truth tepi eksak.

    Citra dirancang memuat empat kuadran karakteristik tepi berbeda:
    1. Kuadran kiri atas: Persegi bertingkat (tepi vertikal & horizontal murni).
    2. Kuadran kanan atas: Lingkaran dan cincin konsentris (tepi lengkung 0-360 deg).
    3. Kuadran kiri bawah: Segitiga sama kaki dan batang miring 45 derajat (tepi diagonal).
    4. Kuadran kanan bawah: Tangga kontras bertingkat (uji sensitivitas threshold).

    Mengembalikan tuple (citra_float64, ground_truth_edge_uint8).
    """
    if size < 128:
        raise ValueError(f"Ukuran citra sintetis minimal 128 piksel, diterima: {size}")

    yy, xx = np.mgrid[0:size, 0:size]
    canvas = np.full((size, size), 24.0, dtype=np.float64)
    labels = np.zeros((size, size), dtype=np.int32)

    s = float(size)

    # Kuadran 1 (Kiri Atas): Persegi bersarang untuk tepi ortogonal (0 & 90 deg)
    rect_outer = (
        (xx >= int(0.07 * s))
        & (xx < int(0.43 * s))
        & (yy >= int(0.07 * s))
        & (yy < int(0.43 * s))
    )
    rect_inner = (
        (xx >= int(0.15 * s))
        & (xx < int(0.35 * s))
        & (yy >= int(0.15 * s))
        & (yy < int(0.35 * s))
    )
    canvas[rect_outer] = 215.0
    labels[rect_outer] = 1
    canvas[rect_inner] = 65.0
    labels[rect_inner] = 2

    # Kuadran 2 (Kanan Atas): Lingkaran & cincin konsentris (segala sudut orientasi)
    cx, cy = 0.75 * s, 0.25 * s
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ring_outer = dist <= 0.18 * s
    ring_mid = dist <= 0.12 * s
    ring_core = dist <= 0.06 * s
    canvas[ring_outer] = 230.0
    labels[ring_outer] = 3
    canvas[ring_mid] = 45.0
    labels[ring_mid] = 4
    canvas[ring_core] = 185.0
    labels[ring_core] = 5

    # Kuadran 3 (Kiri Bawah): Segitiga & palang diagonal 45 derajat
    tri_y0, tri_y1 = int(0.56 * s), int(0.92 * s)
    tri_cx = 0.25 * s
    half_width = 0.18 * s * (yy - tri_y0) / max(1.0, float(tri_y1 - tri_y0))
    triangle = (
        (yy >= tri_y0)
        & (yy <= tri_y1)
        & (np.abs(xx - tri_cx) <= half_width)
    )
    canvas[triangle] = 225.0
    labels[triangle] = 6

    diag_bar = (
        (xx >= int(0.06 * s))
        & (xx <= int(0.22 * s))
        & (yy >= int(0.54 * s))
        & (yy <= int(0.70 * s))
        & (np.abs((xx - int(0.06 * s)) - (yy - int(0.54 * s))) <= int(0.025 * s))
    )
    canvas[diag_bar] = 175.0
    labels[diag_bar] = 7

    # Kuadran 4 (Kanan Bawah): Batang bertingkat dengan kontras rendah, sedang, tinggi
    bar_configs = [
        (0.55, 0.65, 240.0, 8),  # Kontras sangat tinggi (delta = 216)
        (0.69, 0.79, 145.0, 9),  # Kontras sedang (delta = 121)
        (0.83, 0.93, 78.0, 10),  # Kontras rendah (delta = 54)
    ]
    for y_start_f, y_end_f, intensity, label_id in bar_configs:
        bar_mask = (
            (xx >= int(0.56 * s))
            & (xx < int(0.93 * s))
            & (yy >= int(y_start_f * s))
            & (yy < int(y_end_f * s))
        )
        canvas[bar_mask] = intensity
        labels[bar_mask] = label_id

    ground_truth = extract_discrete_boundary(labels)
    return canvas, ground_truth


def evaluate_analytical_derivatives(
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Menghitung nilai fungsi analitik mulus I(x, y) beserta turunan eksaknya.

    Fungsi uji C-tak-hingga pada domain [0, 2*pi]^2:
        I(x, y) = 127.5 + 55*sin(2x)*cos(2y) + 65*exp(-((x-pi)^2 + (y-pi)^2)/(2*s^2))
    dengan s = 0.85.
    """
    sigma_g = 0.85
    inv_var = 1.0 / (sigma_g * sigma_g)
    dx_c = x - np.pi
    dy_c = y - np.pi
    gauss = np.exp(-0.5 * (dx_c * dx_c + dy_c * dy_c) * inv_var)

    intensity = 127.5 + 55.0 * np.sin(2.0 * x) * np.cos(2.0 * y) + 65.0 * gauss
    gx_exact = (
        110.0 * np.cos(2.0 * x) * np.cos(2.0 * y)
        - 65.0 * dx_c * inv_var * gauss
    )
    gy_exact = (
        -110.0 * np.sin(2.0 * x) * np.sin(2.0 * y)
        - 65.0 * dy_c * inv_var * gauss
    )
    mag_exact = np.sqrt(gx_exact * gx_exact + gy_exact * gy_exact)
    angle_exact = np.arctan2(gy_exact, gx_exact)

    return {
        "image": intensity,
        "gx": gx_exact,
        "gy": gy_exact,
        "magnitude": mag_exact,
        "angle": angle_exact,
    }


def generate_analytical_field(
    grid_n: int = 256,
    domain: Tuple[float, float] = (0.0, 2.0 * np.pi),
) -> Dict[str, np.ndarray | float]:
    """Membangkitkan citra fungsi analitik mulus pada kisi seragam N x N.

    Menyediakan nilai eksak baik pada simpul integer (x_j, y_i) maupun pada
    titik tengah sel (x_j + h/2, y_i + h/2) untuk menganalisis pergeseran
    setengah piksel pada Operator Roberts.
    """
    if grid_n < 16:
        raise ValueError(f"grid_n minimal 16, diterima: {grid_n}")

    a, b = domain
    h = (b - a) / float(grid_n - 1)
    coords = np.linspace(a, b, grid_n, dtype=np.float64)
    xx, yy = np.meshgrid(coords, coords)

    exact_nodes = evaluate_analytical_derivatives(xx, yy)
    exact_midpoints = evaluate_analytical_derivatives(xx + 0.5 * h, yy + 0.5 * h)

    return {
        "h": h,
        "x": xx,
        "y": yy,
        "image": exact_nodes["image"],
        "exact_gx": exact_nodes["gx"],
        "exact_gy": exact_nodes["gy"],
        "exact_magnitude": exact_nodes["magnitude"],
        "exact_angle": exact_nodes["angle"],
        "midpoint_gx": exact_midpoints["gx"],
        "midpoint_gy": exact_midpoints["gy"],
        "midpoint_magnitude": exact_midpoints["magnitude"],
        "midpoint_angle": exact_midpoints["angle"],
    }


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    seed: int = 42,
) -> np.ndarray:
    """Menambahkan derau Gaussian aditif N(0, sigma^2) secara deterministik.

    Tidak memodifikasi citra asli dan memotong keluaran ke rentang [0, 255].
    """
    if sigma < 0.0:
        raise ValueError(f"Simpangan baku derau sigma tidak boleh negatif: {sigma}")

    base = np.asarray(image, dtype=np.float64)
    if sigma == 0.0:
        return base.copy()

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=base.shape)
    return np.clip(base + noise, 0.0, MAX_INTENSITY)


def add_salt_pepper_noise(
    image: np.ndarray,
    density: float,
    seed: int = 42,
    salt_ratio: float = 0.5,
) -> np.ndarray:
    """Menambahkan derau impuls salt-and-pepper secara deterministik.

    Parameter:
        image: Citra keabuan 2D masukan.
        density: Proporsi piksel yang terkorupsi pada rentang [0, 1].
        seed: Seed RNG deterministik.
        salt_ratio: Proporsi piksel garam (255) terhadap total piksel terkorupsi.
    """
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"Kerapatan derau density harus pada [0, 1], diterima: {density}")
    if not (0.0 <= salt_ratio <= 1.0):
        raise ValueError(f"salt_ratio harus pada [0, 1], diterima: {salt_ratio}")

    out = np.asarray(image, dtype=np.float64).copy()
    if density == 0.0:
        return out

    rng = np.random.default_rng(seed)
    u = rng.random(size=out.shape)
    salt_thresh = density * salt_ratio
    out[u < salt_thresh] = MAX_INTENSITY
    out[(u >= salt_thresh) & (u < density)] = 0.0
    return out


def add_nyquist_patterned_noise(
    image: np.ndarray,
    amplitude: float,
    axis: str = "vertical",
) -> np.ndarray:
    """Menambahkan interferensi periodik frekuensi Nyquist (-1)^y atau (-1)^x.

    Digunakan untuk menguji secara langsung redaman frekuensi tinggi komponen
    penghalus Sobel [1, 2, 1]/4 (penguatan 0 di Nyquist) terhadap Prewitt
    [1, 1, 1]/3 (sidelobe 1/3 di Nyquist) dan Roberts (tanpa penghalus).
    """
    if amplitude < 0.0:
        raise ValueError(f"Amplitudo interferensi tidak boleh negatif: {amplitude}")

    base = np.asarray(image, dtype=np.float64)
    if amplitude == 0.0:
        return base.copy()

    h_in, w_in = base.shape
    yy, xx = np.mgrid[0:h_in, 0:w_in]
    axis_key = axis.strip().lower()
    if axis_key == "vertical":
        pattern = (-1.0) ** yy
    elif axis_key == "horizontal":
        pattern = (-1.0) ** xx
    elif axis_key == "checkerboard":
        pattern = (-1.0) ** (yy + xx)
    else:
        raise ValueError(f"Axis tidak valid: '{axis}'. Pilih 'vertical', 'horizontal', atau 'checkerboard'.")

    return np.clip(base + amplitude * pattern, 0.0, MAX_INTENSITY)
