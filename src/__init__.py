"""Paket inti deteksi tepi citra menggunakan operator diferensiasi numerik.

Seluruh algoritma inti (konversi grayscale, padding 2D, konvolusi 2D,
operator Sobel, Prewitt, Roberts, thresholding, serta metrik evaluasi)
diimplementasikan secara mandiri (from scratch) tanpa fungsi pustaka
deteksi tepi maupun konvolusi instan.
"""

from .image_io import (
    add_gaussian_noise,
    add_nyquist_patterned_noise,
    add_salt_pepper_noise,
    evaluate_analytical_derivatives,
    generate_analytical_field,
    generate_synthetic_geometric,
    load_image_rgb,
    rgb_to_grayscale,
    save_grayscale_image,
)
from .numerical_diff import (
    EdgeDetectionOutput,
    GradientResult,
    apply_threshold,
    compute_gradient,
    convolve2d_loop,
    convolve2d_vectorized,
    detect_edges,
    get_operator_kernels,
    normalize_to_uint8,
    pad_image_2d,
)

__all__ = [
    "EdgeDetectionOutput",
    "GradientResult",
    "add_gaussian_noise",
    "add_nyquist_patterned_noise",
    "add_salt_pepper_noise",
    "apply_threshold",
    "compute_gradient",
    "convolve2d_loop",
    "convolve2d_vectorized",
    "detect_edges",
    "evaluate_analytical_derivatives",
    "generate_analytical_field",
    "generate_synthetic_geometric",
    "get_operator_kernels",
    "load_image_rgb",
    "normalize_to_uint8",
    "pad_image_2d",
    "rgb_to_grayscale",
    "save_grayscale_image",
]
