"""Modul eksperimen tambahan (Skenario 6 & Skenario 7) untuk melengkapi analisis numerik.

Mencakup:
- Skenario 6:
  (6A) Uji Monte Carlo derau Gaussian (N = 20 seed) dengan mean +/- std serta
       uji beda berpasangan Prewitt vs Sobel.
  (6B) Uji Monte Carlo derau impuls Salt-and-Pepper (N = 20 seed).
  (6C) Uji interferensi periodik frekuensi Nyquist (-1)^y * cos(pi*x/2) pada
       citra geometris untuk membuktikan keunggulan redaman binomial Sobel
       secara visual maupun kuantitatif (F1, PFOM, PSNR).
  (6D) Perbandingan mode ambang batas relatif (normalize_magnitude=True) versus
       skala gradien fisik tetap (normalized_gradient=True, tanpa penskalaan maks).
- Skenario 7:
  Kurva 'V' kompromi galat pemotongan (truncation error) versus galat pembulatan
  (round-off error) pada skema beda maju, beda mundur, dan beda terpusat dalam
  presisi float64 vs float32 beserta verifikasi langkah optimal h_opt.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from .image_io import (
    add_gaussian_noise,
    add_nyquist_patterned_noise,
    add_salt_pepper_noise,
)
from .metrics import (
    compute_edge_metrics,
    compute_psnr,
    compute_rmse,
    euclidean_distance_transform,
)
from .numerical_diff import (
    SUPPORTED_OPERATORS,
    apply_threshold,
    compute_gradient,
    detect_edges,
    normalize_to_uint8,
)

MC_SEEDS: List[int] = list(range(100, 120))  # 20 seed deterministik independen
MC_GAUSSIAN_SIGMAS: List[float] = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0]
MC_SP_DENSITIES: List[float] = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
NYQUIST_AMPLITUDES: List[float] = [0.0, 10.0, 20.0, 30.0, 40.0, 60.0]
DEFAULT_T: float = 50.0


def _add_modulated_nyquist_noise(image: np.ndarray, amplitude: float) -> np.ndarray:
    """Menambahkan interferensi Nyquist vertikal termodulasi (-1)^y * cos(pi*x/2).

    Pola ini merepresentasikan gangguan scanline berfrekuensi Nyquist searah
    vertikal dengan variasi horizontal, sehingga komponen penghalus vertikal
    Sobel [1, 2, 1]/4 meredamnya tepat nol, sedangkan Prewitt [1, 1, 1]/3
    meloloskan sidelobe sebesar 1/3.
    """
    if amplitude < 0.0:
        raise ValueError(f"Amplitudo tidak boleh negatif: {amplitude}")
    base = np.asarray(image, dtype=np.float64)
    if amplitude == 0.0:
        return base.copy()
    h_in, w_in = base.shape
    yy, xx = np.mgrid[0:h_in, 0:w_in]
    pattern = ((-1.0) ** yy) * np.cos(0.5 * np.pi * xx)
    return base + amplitude * pattern


def run_scenario_6_monte_carlo_and_noise_types(
    datasets: Dict[str, Dict[str, Any]],
    seeds: Sequence[int] = MC_SEEDS,
) -> Dict[str, Any]:
    """Skenario 6: Monte Carlo derau Gaussian & Salt-and-Pepper, Nyquist citra, dan mode threshold."""
    gray_clean = datasets["geometris"]["gray"]
    gt = datasets["geometris"]["ground_truth"]
    gt_dist_map = euclidean_distance_transform(np.asarray(gt) > 0)
    seed_list = list(seeds)

    clean_refs: Dict[str, Dict[str, Any]] = {}
    for op in SUPPORTED_OPERATORS:
        g_clean = compute_gradient(gray_clean, op, normalized=True)
        max_clean = float(np.max(g_clean.magnitude))
        disp_clean = normalize_to_uint8(g_clean.magnitude, scale_max=max_clean)
        clean_refs[op] = {
            "mag_norm": g_clean.magnitude,
            "max_clean": max_clean,
            "disp_clean": disp_clean,
        }

    # --- 6A: Monte Carlo Gaussian Noise (mean +/- std lintas seed) ---
    mc_gaussian_rows: List[Dict[str, Any]] = []
    paired_diff_rows: List[Dict[str, Any]] = []

    for sigma in MC_GAUSSIAN_SIGMAS:
        per_op_f1: Dict[str, List[float]] = {op: [] for op in SUPPORTED_OPERATORS}
        per_op_pfom: Dict[str, List[float]] = {op: [] for op in SUPPORTED_OPERATORS}
        per_op_psnr: Dict[str, List[float]] = {op: [] for op in SUPPORTED_OPERATORS}

        active_seeds = [seed_list[0]] if sigma == 0.0 else seed_list
        for sd in active_seeds:
            noisy = add_gaussian_noise(gray_clean, sigma=sigma, seed=sd)
            for op in SUPPORTED_OPERATORS:
                g_noisy = compute_gradient(noisy, op, normalized=True)
                ref_info = clean_refs[op]
                disp_noisy = normalize_to_uint8(g_noisy.magnitude, scale_max=ref_info["max_clean"])
                binary = apply_threshold(disp_noisy, DEFAULT_T)
                m = compute_edge_metrics(gt, binary, tolerance_px=1, dist_map=gt_dist_map)
                psnr_val = compute_psnr(ref_info["disp_clean"], disp_noisy, max_val=255.0)
                per_op_f1[op].append(m["f1_score"])
                per_op_pfom[op].append(m["pfom"])
                if np.isfinite(psnr_val):
                    per_op_psnr[op].append(psnr_val)

        for op in SUPPORTED_OPERATORS:
            f1_arr = np.asarray(per_op_f1[op], dtype=np.float64)
            pfom_arr = np.asarray(per_op_pfom[op], dtype=np.float64)
            psnr_arr = np.asarray(per_op_psnr[op], dtype=np.float64)
            ddof = 1 if f1_arr.size > 1 else 0
            mc_gaussian_rows.append(
                {
                    "sigma": sigma,
                    "n_seeds": int(f1_arr.size),
                    "operator": op,
                    "f1_mean": float(np.mean(f1_arr)),
                    "f1_std": float(np.std(f1_arr, ddof=ddof)),
                    "pfom_mean": float(np.mean(pfom_arr)),
                    "pfom_std": float(np.std(pfom_arr, ddof=ddof)),
                    "psnr_mean": float(np.mean(psnr_arr)) if psnr_arr.size > 0 else None,
                    "psnr_std": float(np.std(psnr_arr, ddof=ddof)) if psnr_arr.size > 1 else 0.0,
                }
            )

        if sigma > 0.0 and len(active_seeds) > 1:
            diff_f1 = np.asarray(per_op_f1["prewitt"]) - np.asarray(per_op_f1["sobel"])
            mean_d = float(np.mean(diff_f1))
            std_d = float(np.std(diff_f1, ddof=1))
            se_d = std_d / float(np.sqrt(diff_f1.size))
            paired_diff_rows.append(
                {
                    "sigma": sigma,
                    "n_seeds": int(diff_f1.size),
                    "prewitt_minus_sobel_f1_mean": mean_d,
                    "prewitt_minus_sobel_f1_std": std_d,
                    "ci95_low": mean_d - 1.96 * se_d,
                    "ci95_high": mean_d + 1.96 * se_d,
                }
            )

    # --- 6B: Monte Carlo Salt-and-Pepper (Impulse) Noise ---
    mc_sp_rows: List[Dict[str, Any]] = []
    for density in MC_SP_DENSITIES:
        per_op_f1 = {op: [] for op in SUPPORTED_OPERATORS}
        per_op_pfom = {op: [] for op in SUPPORTED_OPERATORS}
        per_op_psnr = {op: [] for op in SUPPORTED_OPERATORS}

        active_seeds = [seed_list[0]] if density == 0.0 else seed_list
        for sd in active_seeds:
            noisy = add_salt_pepper_noise(gray_clean, density=density, seed=sd)
            for op in SUPPORTED_OPERATORS:
                g_noisy = compute_gradient(noisy, op, normalized=True)
                ref_info = clean_refs[op]
                disp_noisy = normalize_to_uint8(g_noisy.magnitude, scale_max=ref_info["max_clean"])
                binary = apply_threshold(disp_noisy, DEFAULT_T)
                m = compute_edge_metrics(gt, binary, tolerance_px=1, dist_map=gt_dist_map)
                psnr_val = compute_psnr(ref_info["disp_clean"], disp_noisy, max_val=255.0)
                per_op_f1[op].append(m["f1_score"])
                per_op_pfom[op].append(m["pfom"])
                if np.isfinite(psnr_val):
                    per_op_psnr[op].append(psnr_val)

        for op in SUPPORTED_OPERATORS:
            f1_arr = np.asarray(per_op_f1[op], dtype=np.float64)
            pfom_arr = np.asarray(per_op_pfom[op], dtype=np.float64)
            psnr_arr = np.asarray(per_op_psnr[op], dtype=np.float64)
            ddof = 1 if f1_arr.size > 1 else 0
            mc_sp_rows.append(
                {
                    "density": density,
                    "n_seeds": int(f1_arr.size),
                    "operator": op,
                    "f1_mean": float(np.mean(f1_arr)),
                    "f1_std": float(np.std(f1_arr, ddof=ddof)),
                    "pfom_mean": float(np.mean(pfom_arr)),
                    "pfom_std": float(np.std(pfom_arr, ddof=ddof)),
                    "psnr_mean": float(np.mean(psnr_arr)) if psnr_arr.size > 0 else None,
                    "psnr_std": float(np.std(psnr_arr, ddof=ddof)) if psnr_arr.size > 1 else 0.0,
                }
            )

    # --- 6C: Interferensi Periodik Frekuensi Nyquist pada Citra Geometris ---
    # Menggunakan ambang T = 25 agar kebocoran sidelobe 1/3 Prewitt langsung
    # teruji pada metrik biner F1 maupun metrik kontinu RMSE/PSNR.
    nyquist_threshold = 25.0
    nyquist_image_rows: List[Dict[str, Any]] = []
    # Validasi tambahan utilitas add_nyquist_patterned_noise
    _ = add_nyquist_patterned_noise(gray_clean, amplitude=0.0, axis="vertical")

    interior = (slice(2, -2), slice(2, -2))
    for amp in NYQUIST_AMPLITUDES:
        corrupted = _add_modulated_nyquist_noise(gray_clean, amplitude=amp)
        for op in SUPPORTED_OPERATORS:
            g_cur = compute_gradient(corrupted, op, normalized=True)
            ref_info = clean_refs[op]
            disp_cur = normalize_to_uint8(g_cur.magnitude, scale_max=ref_info["max_clean"])
            binary = apply_threshold(disp_cur, nyquist_threshold)
            m = compute_edge_metrics(gt, binary, tolerance_px=1)
            rmse_grad = compute_rmse(ref_info["mag_norm"], g_cur.magnitude)
            rmse_grad_int = compute_rmse(ref_info["mag_norm"][interior], g_cur.magnitude[interior])
            psnr_val = compute_psnr(ref_info["disp_clean"], disp_cur, max_val=255.0)
            nyquist_image_rows.append(
                {
                    "amplitude": amp,
                    "threshold": nyquist_threshold,
                    "operator": op,
                    "grad_rmse_vs_clean": rmse_grad,
                    "grad_rmse_interior": rmse_grad_int,
                    "disp_psnr_vs_clean": psnr_val if np.isfinite(psnr_val) else None,
                    "f1_score": m["f1_score"],
                    "pfom": m["pfom"],
                    "edge_density_pct": m["edge_density_pct"],
                }
            )

    # --- 6D: Perbandingan Mode Threshold Relatif vs Skala Gradien Fisik Tetap ---
    threshold_mode_rows: List[Dict[str, Any]] = []
    noisy_15 = add_gaussian_noise(gray_clean, sigma=15.0, seed=42)
    for op in SUPPORTED_OPERATORS:
        # Mode 1: Relatif (dibagi nilai maks masing-masing operator ke [0, 255], T = 50)
        out_rel = detect_edges(
            noisy_15,
            op,
            threshold=50.0,
            normalize_magnitude=True,
            normalized_gradient=False,
        )
        m_rel = compute_edge_metrics(gt, out_rel.binary_edge, tolerance_px=1, dist_map=gt_dist_map)
        threshold_mode_rows.append(
            {
                "mode": "relatif_max_255",
                "threshold": 50.0,
                "operator": op,
                "f1_score": m_rel["f1_score"],
                "pfom": m_rel["pfom"],
                "edge_density_pct": m_rel["edge_density_pct"],
            }
        )

        # Mode 2: Absolut pada satuan gradien fisik ternormalisasi (|grad I| >= 25.0 intensitas/piksel)
        out_abs = detect_edges(
            noisy_15,
            op,
            threshold=25.0,
            normalize_magnitude=False,
            normalized_gradient=True,
        )
        m_abs = compute_edge_metrics(gt, out_abs.binary_edge, tolerance_px=1, dist_map=gt_dist_map)
        threshold_mode_rows.append(
            {
                "mode": "absolut_gradien_fisik",
                "threshold": 25.0,
                "operator": op,
                "f1_score": m_abs["f1_score"],
                "pfom": m_abs["pfom"],
                "edge_density_pct": m_abs["edge_density_pct"],
            }
        )

    return {
        "mc_gaussian": mc_gaussian_rows,
        "mc_gaussian_paired_diff": paired_diff_rows,
        "mc_salt_pepper": mc_sp_rows,
        "nyquist_image": nyquist_image_rows,
        "threshold_modes": threshold_mode_rows,
    }


def run_scenario_7_truncation_vs_roundoff(
    x0: float = 1.0,
) -> Dict[str, Any]:
    """Skenario 7: Kurva 'V' galat pemotongan vs galat pembulatan (float64 & float32).

    Mengevaluasi turunan f(x) = sin(x) di x0 = 1,0 rad (eksak: cos(1,0)) pada
    rentang h = 10^-1 hingga 10^-15 untuk skema beda maju, beda mundur, dan
    beda terpusat.
    """
    exact = float(np.cos(x0))
    eps64 = float(np.finfo(np.float64).eps)
    eps32 = float(np.finfo(np.float32).eps)

    # Langkah optimal teoritis untuk f(x) = sin(x) di x0 = 1.0:
    # |f(x0)| = |f''(x0)| = sin(1), |f'''(x0)| = cos(1)
    # Beda maju/mundur: h_opt ~ 2 * sqrt(eps)
    # Beda terpusat   : h_opt ~ (3 * eps * |tan(x0)|)^(1/3)
    tan_x0 = abs(float(np.tan(x0)))
    theoretical_opt = {
        "float64": {
            "eps": eps64,
            "h_opt_forward": 2.0 * float(np.sqrt(eps64)),
            "h_opt_central": float((3.0 * eps64 * tan_x0) ** (1.0 / 3.0)),
        },
        "float32": {
            "eps": eps32,
            "h_opt_forward": 2.0 * float(np.sqrt(eps32)),
            "h_opt_central": float((3.0 * eps32 * tan_x0) ** (1.0 / 3.0)),
        },
    }

    rows: List[Dict[str, Any]] = []
    empirical_opt: Dict[str, Dict[str, Dict[str, float]]] = {}

    precision_configs = [
        ("float64", np.float64, np.logspace(-1.0, -15.0, 57)),
        ("float32", np.float32, np.logspace(-1.0, -7.5, 40)),
    ]

    for prec_name, dtype, h_grid in precision_configs:
        x_val = dtype(x0)
        fx = dtype(np.sin(x_val))
        best: Dict[str, Dict[str, float]] = {
            "forward": {"h_opt": float("nan"), "min_error": float("inf")},
            "backward": {"h_opt": float("nan"), "min_error": float("inf")},
            "central": {"h_opt": float("nan"), "min_error": float("inf")},
        }

        for h_f64 in h_grid:
            h_val = dtype(h_f64)
            if float(h_val) == 0.0:
                continue

            fx_p = dtype(np.sin(dtype(x_val + h_val)))
            fx_m = dtype(np.sin(dtype(x_val - h_val)))

            d_fwd = float(dtype(fx_p - fx) / h_val)
            d_bwd = float(dtype(fx - fx_m) / h_val)
            d_ctr = float(dtype(fx_p - fx_m) / dtype(dtype(2.0) * h_val))

            err_fwd = max(abs(d_fwd - exact), 1e-17)
            err_bwd = max(abs(d_bwd - exact), 1e-17)
            err_ctr = max(abs(d_ctr - exact), 1e-17)

            rows.append(
                {
                    "precision": prec_name,
                    "h": float(h_val),
                    "err_forward": err_fwd,
                    "err_backward": err_bwd,
                    "err_central": err_ctr,
                }
            )

            for scheme_key, err_val in (
                ("forward", err_fwd),
                ("backward", err_bwd),
                ("central", err_ctr),
            ):
                if err_val < best[scheme_key]["min_error"]:
                    best[scheme_key] = {"h_opt": float(h_val), "min_error": float(err_val)}

        empirical_opt[prec_name] = best

    return {
        "x0": x0,
        "exact_derivative": exact,
        "theoretical_opt": theoretical_opt,
        "empirical_opt": empirical_opt,
        "rows": rows,
    }
