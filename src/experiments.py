"""Orkestrator lima skenario eksperimen komputasi numerik untuk Topik 09.

Menjalankan seluruh eksperimen secara deterministik dan menyimpan metrik
kuantitatif terstruktur ke outputs/metrics/results.json serta berkas CSV.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .image_io import (
    add_gaussian_noise,
    generate_analytical_field,
    generate_synthetic_geometric,
    load_image_rgb,
    rgb_to_grayscale,
    save_grayscale_image,
)
from .metrics import (
    compute_angular_error_deg,
    compute_edge_density,
    compute_edge_metrics,
    compute_mae,
    compute_mse,
    compute_psnr,
    compute_relative_l2_error,
    compute_rmse,
    estimate_convergence_order,
)
from .numerical_diff import (
    SUPPORTED_OPERATORS,
    apply_threshold,
    compute_gradient,
    convolve2d_loop,
    convolve2d_vectorized,
    detect_edges,
    get_operator_kernels,
    normalize_to_uint8,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
METRICS_DIR = ROOT_DIR / "outputs" / "metrics"

NOISE_SIGMAS: List[float] = [0.0, 5.0, 10.0, 20.0, 30.0, 40.0]
THRESHOLD_VALUES: List[float] = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0]
CONVERGENCE_GRIDS: List[int] = [33, 65, 129, 257, 513]
DEFAULT_THRESHOLD: float = 50.0
NOISE_SEED: int = 42


def prepare_datasets() -> Dict[str, Dict[str, Any]]:
    """Menyiapkan seluruh citra uji (sintetis geometris dan foto nyata) dalam float64."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    geom_img, geom_gt = generate_synthetic_geometric(size=512)
    save_grayscale_image(geom_img, DATA_DIR / "citra_geometris_sintetis.png")
    save_grayscale_image(geom_gt, DATA_DIR / "citra_geometris_ground_truth.png")

    analytic_512 = generate_analytical_field(grid_n=512)
    save_grayscale_image(
        np.asarray(analytic_512["image"]),
        DATA_DIR / "citra_medan_analitik.png",
    )

    datasets: Dict[str, Dict[str, Any]] = {
        "geometris": {
            "label": "Citra Sintetis Geometris",
            "filename": "citra_geometris_sintetis.png",
            "gray": geom_img,
            "ground_truth": geom_gt,
        }
    }

    natural_specs = [
        ("gedung_sate", "Foto Nyata Gedung Sate", "citra_gedung_sate.png"),
        ("potret_alami", "Foto Nyata Potret Alami", "citra_potret_alami.png"),
    ]
    for key, label, fname in natural_specs:
        fpath = DATA_DIR / fname
        if fpath.is_file():
            rgb = load_image_rgb(fpath)
            datasets[key] = {
                "label": label,
                "filename": fname,
                "rgb": rgb,
                "gray": rgb_to_grayscale(rgb),
                "ground_truth": None,
            }

    return datasets


def run_scenario_1_clean_decomposition(
    datasets: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Skenario 1: Evaluasi gradien dan deteksi tepi pada citra bersih (T = 50)."""
    rows: List[Dict[str, Any]] = []
    for ds_key, ds in datasets.items():
        gray = ds["gray"]
        gt = ds["ground_truth"]
        for op in SUPPORTED_OPERATORS:
            out = detect_edges(gray, op, threshold=DEFAULT_THRESHOLD, normalize_magnitude=True)
            row: Dict[str, Any] = {
                "dataset": ds_key,
                "dataset_label": ds["label"],
                "operator": op,
                "threshold": DEFAULT_THRESHOLD,
                "raw_mag_max": float(np.max(out.gradient.magnitude)),
                "raw_mag_mean": float(np.mean(out.gradient.magnitude)),
                "edge_density_pct": compute_edge_density(out.binary_edge),
                "edge_pixels": int(np.sum(out.binary_edge > 0)),
            }
            if gt is not None:
                m = compute_edge_metrics(gt, out.binary_edge, tolerance_px=1)
                row.update(m)
            rows.append(row)
    return rows


def run_scenario_2_convergence_and_isotropy() -> Dict[str, Any]:
    """Skenario 2: Verifikasi galat pemotongan O(h) vs O(h^2) dan isotropi sudut."""
    grid_rows: List[Dict[str, Any]] = []
    errors_node: Dict[str, List[float]] = {op: [] for op in SUPPORTED_OPERATORS}
    errors_roberts_mid: List[float] = []
    h_values: List[float] = []

    for grid_n in CONVERGENCE_GRIDS:
        field = generate_analytical_field(grid_n=grid_n)
        h = float(field["h"])
        h_values.append(h)

        img = np.asarray(field["image"])
        exact_mag = np.asarray(field["exact_magnitude"])
        exact_ang = np.asarray(field["exact_angle"])
        mid_mag = np.asarray(field["midpoint_magnitude"])
        mid_ang = np.asarray(field["midpoint_angle"])

        # Wilayah interior bebas pengaruh batas (margin 4 simpul)
        interior = (slice(4, -4), slice(4, -4))
        active_node = exact_mag[interior] > 10.0
        active_mid = mid_mag[interior] > 10.0

        for op in SUPPORTED_OPERATORS:
            grad = compute_gradient(img, op, h=h, normalized=True, pad_mode="replicate")
            mag_int = grad.magnitude[interior]
            ang_int = grad.angle[interior]

            rmse = compute_rmse(exact_mag[interior], mag_int)
            mae = compute_mae(exact_mag[interior], mag_int)
            rel_l2 = compute_relative_l2_error(exact_mag[interior], mag_int)
            ang_err = compute_angular_error_deg(exact_ang[interior], ang_int, active_node)

            errors_node[op].append(rmse)
            entry: Dict[str, Any] = {
                "grid_n": grid_n,
                "h": h,
                "operator": op,
                "rmse_node": rmse,
                "mae_node": mae,
                "rel_l2_node": rel_l2,
                "angular_error_deg_node": ang_err,
            }
            if op == "roberts":
                rmse_mid = compute_rmse(mid_mag[interior], mag_int)
                rel_l2_mid = compute_relative_l2_error(mid_mag[interior], mag_int)
                ang_mid = compute_angular_error_deg(mid_ang[interior], ang_int, active_mid)
                errors_roberts_mid.append(rmse_mid)
                entry["rmse_midpoint"] = rmse_mid
                entry["rel_l2_midpoint"] = rel_l2_mid
                entry["angular_error_deg_midpoint"] = ang_mid
            grid_rows.append(entry)

    orders: Dict[str, Any] = {}
    for op in SUPPORTED_OPERATORS:
        orders[op] = estimate_convergence_order(h_values, errors_node[op])
    orders["roberts_midpoint"] = estimate_convergence_order(h_values, errors_roberts_mid)

    return {
        "grid_rows": grid_rows,
        "convergence_orders": orders,
    }


def run_scenario_3_noise_robustness(
    datasets: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Skenario 3: Ketahanan terhadap derau Gaussian bertingkat + bukti variansi & Nyquist."""
    image_rows: List[Dict[str, Any]] = []
    target_keys = [k for k in ("geometris", "gedung_sate") if k in datasets]

    for ds_key in target_keys:
        gray_clean = datasets[ds_key]["gray"]
        gt = datasets[ds_key]["ground_truth"]

        # Referensi peta magnitudo bersih (dinormalisasi terhadap maks bersih per operator)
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

        for sigma in NOISE_SIGMAS:
            noisy = add_gaussian_noise(gray_clean, sigma=sigma, seed=NOISE_SEED)
            for op in SUPPORTED_OPERATORS:
                g_noisy = compute_gradient(noisy, op, normalized=True)
                ref_info = clean_refs[op]
                disp_noisy = normalize_to_uint8(
                    g_noisy.magnitude,
                    scale_max=ref_info["max_clean"],
                )
                binary_noisy = apply_threshold(disp_noisy, DEFAULT_THRESHOLD)

                mse_disp = compute_mse(ref_info["disp_clean"], disp_noisy)
                rmse_disp = compute_rmse(ref_info["disp_clean"], disp_noisy)
                psnr_disp = compute_psnr(ref_info["disp_clean"], disp_noisy, max_val=255.0)
                rmse_grad = compute_rmse(ref_info["mag_norm"], g_noisy.magnitude)

                row: Dict[str, Any] = {
                    "dataset": ds_key,
                    "dataset_label": datasets[ds_key]["label"],
                    "sigma": sigma,
                    "operator": op,
                    "grad_rmse_vs_clean": rmse_grad,
                    "disp_mse_vs_clean": mse_disp,
                    "disp_rmse_vs_clean": rmse_disp,
                    "disp_psnr_vs_clean": psnr_disp if np.isfinite(psnr_disp) else None,
                    "edge_density_pct": compute_edge_density(binary_noisy),
                }
                if gt is not None:
                    row.update(compute_edge_metrics(gt, binary_noisy, tolerance_px=1))
                image_rows.append(row)

    # Bukti numerik propagasi variansi derau putih & redaman frekuensi Nyquist (checkerboard)
    rng = np.random.default_rng(NOISE_SEED)
    sigma_test = 20.0
    white_field = 128.0 + rng.normal(0.0, sigma_test, size=(512, 512))
    yy, xx = np.mgrid[0:512, 0:512]
    # Gangguan berfrekuensi Nyquist sejajar arah penghalusan vertikal: (-1)^y
    nyquist_y = 128.0 + 40.0 * ((-1.0) ** yy) * np.sin(0.1 * xx)

    theoretical_white_var_ratio = {
        "sobel": 3.0 / 16.0,    # 0.1875
        "prewitt": 1.0 / 6.0,   # 0.1667
        "roberts": 1.0,         # 1.0000 (skala ternormalisasi 1/sqrt(2))
    }
    theoretical_nyquist_smoothing_gain = {
        "sobel": 0.0,           # cos^2(pi/2) = 0
        "prewitt": 1.0 / 3.0,   # |1 - 1 + 1| / 3 = 1/3
        "roberts": 1.0,         # tanpa komponen smoothing ortogonal
    }

    noise_theory_rows: List[Dict[str, Any]] = []
    interior = (slice(4, -4), slice(4, -4))
    for op in SUPPORTED_OPERATORS:
        g_white = compute_gradient(white_field, op, normalized=True)
        emp_var_gx = float(np.var(g_white.gx[interior]))
        emp_var_ratio = emp_var_gx / (sigma_test * sigma_test)
        emp_mag_rms = float(np.sqrt(np.mean(g_white.magnitude[interior] ** 2)))

        g_nyq = compute_gradient(nyquist_y, op, normalized=True)
        nyq_gx_rms = float(np.sqrt(np.mean(g_nyq.gx[interior] ** 2)))

        noise_theory_rows.append(
            {
                "operator": op,
                "sigma_input": sigma_test,
                "theoretical_var_ratio_gx": theoretical_white_var_ratio[op],
                "empirical_var_ratio_gx": emp_var_ratio,
                "empirical_noise_mag_rms": emp_mag_rms,
                "theoretical_nyquist_gain": theoretical_nyquist_smoothing_gain[op],
                "empirical_nyquist_gx_rms": nyq_gx_rms,
            }
        )

    return {
        "image_rows": image_rows,
        "noise_theory_rows": noise_theory_rows,
    }


def run_scenario_4_threshold_sensitivity(
    datasets: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Skenario 4: Variasi nilai ambang batas T in [20, 150] pada citra bersih & berderau."""
    rows: List[Dict[str, Any]] = []

    cases: List[tuple[str, str, np.ndarray, np.ndarray | None]] = [
        (
            "geometris_bersih",
            "Citra Geometris Bersih (sigma=0)",
            datasets["geometris"]["gray"],
            datasets["geometris"]["ground_truth"],
        ),
        (
            "geometris_derau15",
            "Citra Geometris Berderau (sigma=15)",
            add_gaussian_noise(datasets["geometris"]["gray"], sigma=15.0, seed=NOISE_SEED),
            datasets["geometris"]["ground_truth"],
        ),
    ]
    if "gedung_sate" in datasets:
        cases.append(
            (
                "gedung_sate",
                "Foto Nyata Gedung Sate",
                datasets["gedung_sate"]["gray"],
                None,
            )
        )

    for case_key, case_label, gray, gt in cases:
        for op in SUPPORTED_OPERATORS:
            grad = compute_gradient(gray, op, normalized=False)
            mag_disp = normalize_to_uint8(grad.magnitude)
            for t_val in THRESHOLD_VALUES:
                binary = apply_threshold(mag_disp, t_val)
                row: Dict[str, Any] = {
                    "case": case_key,
                    "case_label": case_label,
                    "operator": op,
                    "threshold": t_val,
                    "edge_density_pct": compute_edge_density(binary),
                    "edge_pixels": int(np.sum(binary > 0)),
                }
                if gt is not None:
                    row.update(compute_edge_metrics(gt, binary, tolerance_px=1))
                rows.append(row)
    return rows


def run_scenario_5_performance_and_boundary(
    datasets: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Skenario 5: Benchmark waktu eksekusi vektorisasi vs nested-loop & uji padding."""
    perf_rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(NOISE_SEED)

    for size in (128, 256, 512):
        test_img = rng.uniform(0.0, 255.0, size=(size, size))
        for op in SUPPORTED_OPERATORS:
            # 1 warm-up + 7 repetisi
            compute_gradient(test_img, op, method="vectorized")
            timings_ms: List[float] = []
            for _ in range(7):
                t0 = time.perf_counter()
                compute_gradient(test_img, op, method="vectorized")
                t1 = time.perf_counter()
                timings_ms.append((t1 - t0) * 1000.0)

            perf_rows.append(
                {
                    "size": size,
                    "operator": op,
                    "method": "vectorized",
                    "mean_ms": float(np.mean(timings_ms)),
                    "std_ms": float(np.std(timings_ms, ddof=1)),
                }
            )

    # Perbandingan langsung nested-loop vs vektorisasi pada resolusi 256 x 256
    loop_rows: List[Dict[str, Any]] = []
    img_256 = rng.uniform(0.0, 255.0, size=(256, 256))
    for op in SUPPORTED_OPERATORS:
        kx, _ = get_operator_kernels(op)

        t0 = time.perf_counter()
        out_loop = convolve2d_loop(img_256, kx, pad_mode="replicate")
        t_loop_ms = (time.perf_counter() - t0) * 1000.0

        # 7 repetisi untuk vektorisasi kernel tunggal
        convolve2d_vectorized(img_256, kx, pad_mode="replicate")
        vec_times: List[float] = []
        for _ in range(7):
            tv0 = time.perf_counter()
            out_vec = convolve2d_vectorized(img_256, kx, pad_mode="replicate")
            vec_times.append((time.perf_counter() - tv0) * 1000.0)
        t_vec_ms = float(np.mean(vec_times))

        max_diff = float(np.max(np.abs(out_loop - out_vec)))
        loop_rows.append(
            {
                "size": 256,
                "operator": op,
                "loop_ms": t_loop_ms,
                "vectorized_ms": t_vec_ms,
                "speedup": t_loop_ms / max(t_vec_ms, 1e-9),
                "max_abs_diff": max_diff,
            }
        )

    # Uji dampak boundary padding (zero vs replicate) pada foto nyata Gedung Sate
    boundary_rows: List[Dict[str, Any]] = []
    ref_gray = (
        datasets["gedung_sate"]["gray"]
        if "gedung_sate" in datasets
        else datasets["geometris"]["gray"]
    )
    h_in, w_in = ref_gray.shape
    border_mask = np.zeros((h_in, w_in), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True

    for op in SUPPORTED_OPERATORS:
        g_zero = compute_gradient(ref_gray, op, normalized=True, pad_mode="zero")
        g_rep = compute_gradient(ref_gray, op, normalized=True, pad_mode="replicate")
        boundary_rows.append(
            {
                "operator": op,
                "border_mean_mag_zero": float(np.mean(g_zero.magnitude[border_mask])),
                "border_mean_mag_replicate": float(np.mean(g_rep.magnitude[border_mask])),
                "border_max_mag_zero": float(np.max(g_zero.magnitude[border_mask])),
                "border_max_mag_replicate": float(np.max(g_rep.magnitude[border_mask])),
            }
        )

    return {
        "vectorized_scaling": perf_rows,
        "loop_vs_vectorized": loop_rows,
        "boundary_padding": boundary_rows,
    }


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_all_experiments() -> Dict[str, Any]:
    """Menjalankan seluruh 7 skenario eksperimen dan menyimpan hasilnya ke disk."""
    from .experiments_extra import (
        run_scenario_6_monte_carlo_and_noise_types,
        run_scenario_7_truncation_vs_roundoff,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = prepare_datasets()

    scenario_1 = run_scenario_1_clean_decomposition(datasets)
    scenario_2 = run_scenario_2_convergence_and_isotropy()
    scenario_3 = run_scenario_3_noise_robustness(datasets)
    scenario_4 = run_scenario_4_threshold_sensitivity(datasets)
    scenario_5 = run_scenario_5_performance_and_boundary(datasets)
    scenario_6 = run_scenario_6_monte_carlo_and_noise_types(datasets)
    scenario_7 = run_scenario_7_truncation_vs_roundoff()

    import matplotlib
    import PIL

    try:
        import docx

        docx_version: str | None = docx.__version__
    except ImportError:
        docx_version = None

    summary: Dict[str, Any] = {
        "environment": {
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "numpy_version": np.__version__,
            "matplotlib_version": matplotlib.__version__,
            "pillow_version": PIL.__version__,
            "python_docx_version": docx_version,
        },
        "scenario_1_clean": scenario_1,
        "scenario_2_convergence": scenario_2,
        "scenario_3_noise": scenario_3,
        "scenario_4_threshold": scenario_4,
        "scenario_5_performance": scenario_5,
        "scenario_6_monte_carlo": scenario_6,
        "scenario_7_roundoff": scenario_7,
    }

    json_path = METRICS_DIR / "results.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    _write_csv(scenario_1, METRICS_DIR / "scenario_1_clean.csv")
    _write_csv(scenario_2["grid_rows"], METRICS_DIR / "scenario_2_convergence.csv")
    _write_csv(scenario_3["image_rows"], METRICS_DIR / "scenario_3_noise_images.csv")
    _write_csv(scenario_3["noise_theory_rows"], METRICS_DIR / "scenario_3_noise_theory.csv")
    _write_csv(scenario_4, METRICS_DIR / "scenario_4_threshold.csv")
    _write_csv(scenario_5["vectorized_scaling"], METRICS_DIR / "scenario_5_perf_scaling.csv")
    _write_csv(scenario_5["loop_vs_vectorized"], METRICS_DIR / "scenario_5_loop_vs_vec.csv")
    _write_csv(scenario_5["boundary_padding"], METRICS_DIR / "scenario_5_boundary.csv")
    _write_csv(scenario_6["mc_gaussian"], METRICS_DIR / "scenario_6_mc_gaussian.csv")
    _write_csv(scenario_6["mc_gaussian_paired_diff"], METRICS_DIR / "scenario_6_mc_paired_diff.csv")
    _write_csv(scenario_6["mc_salt_pepper"], METRICS_DIR / "scenario_6_mc_salt_pepper.csv")
    _write_csv(scenario_6["nyquist_image"], METRICS_DIR / "scenario_6_nyquist_image.csv")
    _write_csv(scenario_6["threshold_modes"], METRICS_DIR / "scenario_6_threshold_modes.csv")
    _write_csv(scenario_7["rows"], METRICS_DIR / "scenario_7_roundoff_vcurve.csv")

    return summary


if __name__ == "__main__":
    results = run_all_experiments()
    print("Eksperimen selesai. Ringkasan tersimpan di outputs/metrics/results.json")
    for op, info in results["scenario_2_convergence"]["convergence_orders"].items():
        print(f"  Orde konvergensi [{op}]: p = {info['fitted_order']:.4f}")
