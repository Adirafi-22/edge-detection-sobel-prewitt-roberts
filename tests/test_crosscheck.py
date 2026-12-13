"""Pengujian validasi silang, kasus batas, dan skenario tambahan (Skenario 6 & 7)."""

from __future__ import annotations

import numpy as np
import pytest

from src.experiments_extra import (
    _add_modulated_nyquist_noise,
    run_scenario_6_monte_carlo_and_noise_types,
    run_scenario_7_truncation_vs_roundoff,
)
from src.image_io import (
    add_nyquist_patterned_noise,
    add_salt_pepper_noise,
    generate_synthetic_geometric,
)
from src.metrics import euclidean_distance_transform
from src.numerical_diff import (
    apply_threshold,
    compute_gradient,
    convolve2d_vectorized,
    get_operator_kernels,
)


def _bruteforce_edt(mask: np.ndarray) -> np.ndarray:
    """Referensi brute-force O(H^2 W^2) untuk memvalidasi EDT Felzenszwalb-Huttenlocher."""
    pts = np.argwhere(mask)
    if pts.size == 0:
        return np.full(mask.shape, np.inf, dtype=np.float64)
    h_in, w_in = mask.shape
    yy, xx = np.mgrid[0:h_in, 0:w_in]
    out = np.full((h_in, w_in), np.inf, dtype=np.float64)
    for py, px in pts:
        d = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
        out = np.minimum(out, d)
    return out


@pytest.mark.parametrize("operator", ["sobel", "prewitt"])
@pytest.mark.parametrize(
    "pad_mode,scipy_mode",
    [("replicate", "nearest"), ("zero", "constant")],
)
def test_convolve2d_matches_scipy_if_installed(
    operator: str,
    pad_mode: str,
    scipy_mode: str,
) -> None:
    """Validasi silang opsional terhadap scipy.ndimage (dilewati jika SciPy tak terpasang)."""
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(77)
    img = rng.uniform(0.0, 255.0, size=(32, 40))
    kx, ky = get_operator_kernels(operator)

    for ker in (kx, ky):
        ours_corr = convolve2d_vectorized(img, ker, pad_mode=pad_mode, flip_kernel=False)
        ref_corr = ndimage.correlate(img, ker, mode=scipy_mode, cval=0.0)
        np.testing.assert_allclose(ours_corr, ref_corr, atol=1e-11, rtol=1e-11)

        ours_conv = convolve2d_vectorized(img, ker, pad_mode=pad_mode, flip_kernel=True)
        ref_conv = ndimage.convolve(img, ker, mode=scipy_mode, cval=0.0)
        np.testing.assert_allclose(ours_conv, ref_conv, atol=1e-11, rtol=1e-11)


def test_edt_matches_bruteforce_exact() -> None:
    """Memastikan transformasi jarak Euclidean buatan sendiri identik dengan brute-force."""
    rng = np.random.default_rng(2026)
    for density in (0.05, 0.25):
        mask = rng.random((16, 18)) < density
        mask[3, 5] = True  # jamin non-kosong
        ours = euclidean_distance_transform(mask)
        ref = _bruteforce_edt(mask)
        np.testing.assert_allclose(ours, ref, atol=1e-12, rtol=1e-12)

    empty = np.zeros((8, 8), dtype=bool)
    assert np.all(np.isinf(euclidean_distance_transform(empty)))


def test_apply_threshold_boundary_cases() -> None:
    """Menguji batas inklusif (>= T), T=0, T=255, dan peta nol."""
    mag = np.array([[0.0, 49.999, 50.0, 50.001, 255.0]], dtype=np.float64)
    edge_50 = apply_threshold(mag, threshold=50.0)
    np.testing.assert_array_equal(edge_50, np.array([[0, 0, 255, 255, 255]], dtype=np.uint8))

    edge_0 = apply_threshold(mag, threshold=0.0)
    np.testing.assert_array_equal(edge_0, np.full_like(edge_0, 255))

    edge_255 = apply_threshold(mag, threshold=255.0)
    np.testing.assert_array_equal(edge_255, np.array([[0, 0, 0, 0, 255]], dtype=np.uint8))


def test_salt_pepper_and_nyquist_noise_properties() -> None:
    """Memverifikasi determinisme derau baru serta redaman Nyquist nol mutlak Sobel."""
    base = np.full((64, 64), 120.0, dtype=np.float64)
    snap = base.copy()

    sp1 = add_salt_pepper_noise(base, density=0.10, seed=7)
    sp2 = add_salt_pepper_noise(base, density=0.10, seed=7)
    np.testing.assert_array_equal(sp1, sp2)
    np.testing.assert_array_equal(base, snap)

    corrupted_ratio = float(np.mean((sp1 == 0.0) | (sp1 == 255.0)))
    assert 0.07 <= corrupted_ratio <= 0.13

    with pytest.raises(ValueError):
        add_salt_pepper_noise(base, density=1.5)
    with pytest.raises(ValueError):
        add_nyquist_patterned_noise(base, amplitude=-1.0)
    with pytest.raises(ValueError):
        add_nyquist_patterned_noise(base, amplitude=10.0, axis="diagonal")

    # Interferensi Nyquist vertikal termodulasi harus teredam nol penuh oleh Sobel
    nyq = _add_modulated_nyquist_noise(base, amplitude=40.0)
    interior = (slice(3, -3), slice(3, -3))
    g_sobel = compute_gradient(nyq, "sobel", normalized=True)
    g_prewitt = compute_gradient(nyq, "prewitt", normalized=True)
    g_roberts = compute_gradient(nyq, "roberts", normalized=True)

    assert float(np.max(g_sobel.magnitude[interior])) < 1e-12
    assert float(np.mean(g_prewitt.magnitude[interior])) > 5.0
    assert float(np.mean(g_roberts.magnitude[interior])) > float(np.mean(g_prewitt.magnitude[interior]))


def test_scenario_6_and_7_numerical_consistency() -> None:
    """Memastikan Skenario 6 (Monte Carlo + Nyquist) & Skenario 7 (Kurva V) konsisten secara teori."""
    geom_img, geom_gt = generate_synthetic_geometric(size=128)
    mini_ds = {"geometris": {"gray": geom_img, "ground_truth": geom_gt}}
    sc6 = run_scenario_6_monte_carlo_and_noise_types(mini_ds, seeds=[100, 101, 102])

    assert len(sc6["mc_gaussian"]) > 0
    assert len(sc6["mc_salt_pepper"]) > 0
    assert len(sc6["nyquist_image"]) > 0
    assert len(sc6["threshold_modes"]) == 6

    # Pada interferensi Nyquist amplitudo 60, Sobel meredam penuh wilayah interior & unggul atas Prewitt/Roberts
    nyq_60 = {r["operator"]: r for r in sc6["nyquist_image"] if r["amplitude"] == 60.0}
    assert nyq_60["sobel"]["grad_rmse_interior"] < 1e-10
    assert nyq_60["sobel"]["grad_rmse_vs_clean"] < nyq_60["prewitt"]["grad_rmse_vs_clean"]
    assert nyq_60["sobel"]["f1_score"] > nyq_60["prewitt"]["f1_score"]
    assert nyq_60["prewitt"]["f1_score"] > nyq_60["roberts"]["f1_score"]

    # Skenario 7: h_opt beda terpusat > h_opt beda maju (float64), dan float32 > float64
    sc7 = run_scenario_7_truncation_vs_roundoff()
    emp = sc7["empirical_opt"]
    assert emp["float64"]["central"]["h_opt"] > emp["float64"]["forward"]["h_opt"]
    assert emp["float64"]["central"]["min_error"] < emp["float64"]["forward"]["min_error"]
    assert emp["float32"]["central"]["h_opt"] > emp["float64"]["central"]["h_opt"]
    assert emp["float32"]["central"]["min_error"] > emp["float64"]["central"]["min_error"]
