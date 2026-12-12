"""Pengujian unit dan verifikasi akurasi matematis modul diferensiasi numerik."""

from __future__ import annotations

import numpy as np
import pytest

from src.image_io import (
    add_gaussian_noise,
    generate_analytical_field,
    generate_synthetic_geometric,
    rgb_to_grayscale,
)
from src.metrics import (
    compute_angular_error_deg,
    compute_edge_metrics,
    compute_mae,
    compute_mse,
    compute_pratt_fom,
    compute_psnr,
    compute_relative_l2_error,
    compute_rmse,
    estimate_convergence_order,
)
from src.numerical_diff import (
    SUPPORTED_OPERATORS,
    apply_threshold,
    compute_gradient,
    convolve2d_loop,
    convolve2d_vectorized,
    detect_edges,
    get_operator_kernels,
    normalize_to_uint8,
    pad_image_2d,
)


def test_rgb_to_grayscale_matches_bt601_and_is_immutable() -> None:
    rgb = np.array([[[100, 150, 200], [255, 0, 0]]], dtype=np.uint8)
    rgb_snapshot = rgb.copy()
    gray = rgb_to_grayscale(rgb)

    expected = np.array(
        [[0.299 * 100 + 0.587 * 150 + 0.114 * 200, 0.299 * 255]],
        dtype=np.float64,
    )
    assert gray.dtype == np.float64
    np.testing.assert_allclose(gray, expected, atol=1e-12)
    np.testing.assert_array_equal(rgb, rgb_snapshot)


def test_pad_image_2d_replicate_and_zero() -> None:
    img = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    padded_rep = pad_image_2d(img, 1, 1, 1, 1, mode="replicate")
    expected_rep = np.array(
        [
            [10.0, 10.0, 20.0, 20.0],
            [10.0, 10.0, 20.0, 20.0],
            [30.0, 30.0, 40.0, 40.0],
            [30.0, 30.0, 40.0, 40.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(padded_rep, expected_rep)

    padded_zero = pad_image_2d(img, 0, 1, 0, 1, mode="zero")
    expected_zero = np.array(
        [
            [10.0, 20.0, 0.0],
            [30.0, 40.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(padded_zero, expected_zero)


@pytest.mark.parametrize("operator", SUPPORTED_OPERATORS)
@pytest.mark.parametrize("pad_mode", ["replicate", "zero"])
def test_vectorized_convolution_matches_loop_exactly(
    operator: str,
    pad_mode: str,
) -> None:
    rng = np.random.default_rng(123)
    img = rng.uniform(0.0, 255.0, size=(37, 43))
    kx, ky = get_operator_kernels(operator)

    for kernel in (kx, ky):
        out_loop = convolve2d_loop(img, kernel, pad_mode=pad_mode)
        out_vec = convolve2d_vectorized(img, kernel, pad_mode=pad_mode)
        np.testing.assert_allclose(out_vec, out_loop, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("operator", SUPPORTED_OPERATORS)
def test_constant_image_produces_zero_gradient(operator: str) -> None:
    flat = np.full((32, 32), 128.0, dtype=np.float64)
    res = compute_gradient(flat, operator, normalized=True, pad_mode="replicate")
    np.testing.assert_allclose(res.magnitude, 0.0, atol=1e-12)


@pytest.mark.parametrize("operator", SUPPORTED_OPERATORS)
def test_linear_plane_exact_derivative_recovery(operator: str) -> None:
    """Seluruh operator ternormalisasi harus tepat pada fungsi linier I(x, y) = ax + by + c."""
    a, b, c = 3.5, -2.25, 40.0
    h = 0.25
    coords = np.arange(32, dtype=np.float64) * h
    xx, yy = np.meshgrid(coords, coords)
    plane = a * xx + b * yy + c

    res = compute_gradient(plane, operator, h=h, normalized=True, pad_mode="replicate")
    # Evaluasi wilayah interior bebas batas
    interior = (slice(2, -2), slice(2, -2))
    expected_mag = np.sqrt(a * a + b * b)
    expected_angle = np.arctan2(b, a)

    np.testing.assert_allclose(res.cartesian_gx[interior], a, atol=1e-10)
    np.testing.assert_allclose(res.cartesian_gy[interior], b, atol=1e-10)
    np.testing.assert_allclose(res.magnitude[interior], expected_mag, atol=1e-10)
    ang_err = compute_angular_error_deg(
        np.full_like(res.angle[interior], expected_angle),
        res.angle[interior],
        np.ones_like(res.angle[interior], dtype=bool),
    )
    assert ang_err < 1e-9


def test_negative_gradient_no_uint8_overflow() -> None:
    """Memastikan masukan uint8 tidak mengalami wrap-around pada turunan negatif."""
    img = np.zeros((16, 16), dtype=np.uint8)
    img[:, :8] = 200
    res = compute_gradient(img, "sobel", normalized=False)
    assert float(np.min(res.gx)) < -500.0
    assert float(np.max(res.gx)) == 0.0


def test_empirical_convergence_orders_match_theory() -> None:
    """Memverifikasi orde konvergensi O(h) untuk Roberts di simpul (x, y) dan O(h^2) untuk Prewitt/Sobel."""
    grid_sizes = [65, 129, 257]
    errors: dict[str, list[float]] = {op: [] for op in SUPPORTED_OPERATORS}
    roberts_midpoint_errors: list[float] = []
    h_vals: list[float] = []

    for n in grid_sizes:
        field = generate_analytical_field(grid_n=n)
        h = float(field["h"])
        h_vals.append(h)
        img = np.asarray(field["image"])
        exact_mag = np.asarray(field["exact_magnitude"])
        mid_mag = np.asarray(field["midpoint_magnitude"])
        interior = (slice(3, -3), slice(3, -3))

        for op in SUPPORTED_OPERATORS:
            grad = compute_gradient(img, op, h=h, normalized=True)
            err = compute_rmse(exact_mag[interior], grad.magnitude[interior])
            errors[op].append(err)
            if op == "roberts":
                err_mid = compute_rmse(mid_mag[interior], grad.magnitude[interior])
                roberts_midpoint_errors.append(err_mid)

    order_sobel = float(estimate_convergence_order(h_vals, errors["sobel"])["fitted_order"])
    order_prewitt = float(estimate_convergence_order(h_vals, errors["prewitt"])["fitted_order"])
    order_roberts = float(estimate_convergence_order(h_vals, errors["roberts"])["fitted_order"])
    order_roberts_mid = float(
        estimate_convergence_order(h_vals, roberts_midpoint_errors)["fitted_order"]
    )

    assert 1.90 <= order_sobel <= 2.10
    assert 1.90 <= order_prewitt <= 2.10
    assert 0.90 <= order_roberts <= 1.15
    assert 1.90 <= order_roberts_mid <= 2.10


def test_noise_determinism_and_metrics_sanity() -> None:
    img, gt = generate_synthetic_geometric(size=128)
    n1 = add_gaussian_noise(img, sigma=15.0, seed=42)
    n2 = add_gaussian_noise(img, sigma=15.0, seed=42)
    np.testing.assert_array_equal(n1, n2)

    assert compute_mse(img, img) == 0.0
    assert compute_psnr(img, img) == float("inf")
    assert compute_mae(img, n1) > 0.0
    assert compute_relative_l2_error(img, n1) > 0.0

    edge_out = detect_edges(img, "sobel", threshold=50.0)
    m = compute_edge_metrics(gt, edge_out.binary_edge, tolerance_px=1)
    assert m["f1_score"] > 0.85
    assert m["pfom"] > 0.80
    assert compute_pratt_fom(gt, gt) == pytest.approx(1.0)


def test_validation_guards() -> None:
    with pytest.raises(ValueError):
        compute_gradient(np.zeros((10, 10)), "canny")
    with pytest.raises(ValueError):
        apply_threshold(np.zeros((10, 10)), threshold=-1.0)
    with pytest.raises(ValueError):
        pad_image_2d(np.zeros((10, 10)), 1, 1, 1, 1, mode="invalid")
    with pytest.raises(ValueError):
        normalize_to_uint8(np.zeros((10, 10)), scale_max=0.0)
