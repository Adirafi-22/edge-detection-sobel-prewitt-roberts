"""Modul metrik evaluasi numerik dan segmentasi tepi secara mandiri (from scratch).

Mencakup:
- Metrik galat kontinu: MSE, RMSE, MAE, PSNR, galat relatif norma L2,
  galat sudut gradien melingkar (derajat), serta estimasi orde konvergensi p.
- Metrik deteksi tepi biner: Precision, Recall, F1-Score, IoU, Edge Density,
  dan Pratt's Figure of Merit (PFOM) menggunakan transformasi jarak Euclidean
  eksak 2-lintasan Felzenszwalb-Huttenlocher buatan sendiri (tanpa SciPy).
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def _validate_same_shape(ref: np.ndarray, est: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Memastikan dua array masukan memiliki bentuk identik dalam presisi float64."""
    r = np.asarray(ref, dtype=np.float64)
    e = np.asarray(est, dtype=np.float64)
    if r.shape != e.shape:
        raise ValueError(f"Dimensi array tidak cocok: {r.shape} vs {e.shape}")
    if r.size == 0:
        raise ValueError("Array masukan tidak boleh kosong.")
    return r, e


def compute_mse(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Menghitung Mean Squared Error (MSE) antara acuan dan estimasi."""
    r, e = _validate_same_shape(reference, estimate)
    diff = r - e
    return float(np.mean(diff * diff))


def compute_rmse(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Menghitung Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(compute_mse(reference, estimate)))


def compute_mae(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Menghitung Mean Absolute Error (MAE)."""
    r, e = _validate_same_shape(reference, estimate)
    return float(np.mean(np.abs(r - e)))


def compute_psnr(
    reference: np.ndarray,
    estimate: np.ndarray,
    max_val: float = 255.0,
) -> float:
    """Menghitung Peak Signal-to-Noise Ratio (PSNR) dalam satuan desibel (dB)."""
    if max_val <= 0.0:
        raise ValueError(f"max_val harus positif, diterima: {max_val}")
    mse = compute_mse(reference, estimate)
    if mse <= 1e-15:
        return float("inf")
    return float(10.0 * np.log10((max_val * max_val) / mse))


def compute_relative_l2_error(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Menghitung galat relatif norma L2: ||ref - est||_2 / ||ref||_2."""
    r, e = _validate_same_shape(reference, estimate)
    denom = float(np.sqrt(np.sum(r * r)))
    if denom <= 1e-15:
        raise ValueError("Norma L2 acuan mendekati nol; galat relatif tak terdefinisi.")
    num = float(np.sqrt(np.sum((r - e) ** 2)))
    return num / denom


def compute_angular_error_deg(
    angle_ref: np.ndarray,
    angle_est: np.ndarray,
    active_mask: np.ndarray,
) -> float:
    """Menghitung galat sudut gradien rata-rata (derajat) pada piksel bergradien aktif.

    Sudut dilipat ke rentang [0, pi] secara siklis agar perbedaan di sekitar
    batas -pi/+pi (misalnya -179 deg vs +179 deg = 2 deg) terukur akurat.
    """
    r, e = _validate_same_shape(angle_ref, angle_est)
    mask = np.asarray(active_mask, dtype=bool)
    if mask.shape != r.shape:
        raise ValueError(f"Bentuk active_mask {mask.shape} tidak cocok dengan {r.shape}")
    if not np.any(mask):
        return 0.0

    delta = np.abs(r[mask] - e[mask])
    delta_wrapped = np.minimum(delta, 2.0 * np.pi - delta)
    return float(np.mean(np.degrees(delta_wrapped)))


def estimate_convergence_order(
    h_values: Sequence[float],
    errors: Sequence[float],
) -> Dict[str, object]:
    """Mengestimasi orde konvergensi empiris p dari model galat E(h) = C * h^p.

    Menghitung baik orde berpasangan p_k = log(E_k / E_{k+1}) / log(h_k / h_{k+1})
    maupun kemiringan regresi linier kuadrat terkecil pada ruang log-log.
    """
    hs = np.asarray(h_values, dtype=np.float64)
    errs = np.asarray(errors, dtype=np.float64)
    if hs.ndim != 1 or hs.shape != errs.shape or hs.size < 2:
        raise ValueError("h_values dan errors harus vektor 1D berukuran sama (>= 2).")
    if np.any(hs <= 0.0) or np.any(errs <= 0.0):
        raise ValueError("Seluruh nilai h dan galat harus bernilai positif.")

    log_h = np.log(hs)
    log_e = np.log(errs)

    pairwise = [
        float((log_e[i] - log_e[i + 1]) / (log_h[i] - log_h[i + 1]))
        for i in range(hs.size - 1)
    ]

    # Regresi kuadrat terkecil 1D manual pada (log_h, log_e)
    mean_x = float(np.mean(log_h))
    mean_y = float(np.mean(log_e))
    denom = float(np.sum((log_h - mean_x) ** 2))
    slope = float(np.sum((log_h - mean_x) * (log_e - mean_y)) / denom)

    return {
        "fitted_order": slope,
        "pairwise_orders": pairwise,
    }


def _dilate_binary_chebyshev(mask: np.ndarray, radius: int) -> np.ndarray:
    """Melakukan dilasi morfologis biner radius piksel (jarak Chebyshev) secara mandiri."""
    if radius <= 0:
        return mask.copy()
    h_in, w_in = mask.shape
    padded = np.zeros((h_in + 2 * radius, w_in + 2 * radius), dtype=bool)
    padded[radius : radius + h_in, radius : radius + w_in] = mask

    dilated = np.zeros_like(mask, dtype=bool)
    span = 2 * radius + 1
    for dy in range(span):
        for dx in range(span):
            dilated |= padded[dy : dy + h_in, dx : dx + w_in]
    return dilated


def _edt_1d_squared(f: np.ndarray) -> np.ndarray:
    """Transformasi jarak kuadrat 1D eksak (Felzenszwalb & Huttenlocher, 2012)."""
    n = f.shape[0]
    v = np.zeros(n, dtype=np.int64)
    z = np.empty(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf

    for q in range(1, n):
        fq = f[q]
        if np.isinf(fq):
            continue
        while True:
            vk = v[k]
            s = ((fq + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                k -= 1
                if k < 0:
                    k = 0
                    break
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf

    d = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        diff = q - v[k]
        d[q] = diff * diff + f[v[k]]
    return d


def euclidean_distance_transform(binary_mask: np.ndarray) -> np.ndarray:
    """Menghitung jarak Euclidean eksak tiap piksel ke piksel True terdekat secara mandiri."""
    mask = np.asarray(binary_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("binary_mask harus 2D.")
    if not np.any(mask):
        return np.full(mask.shape, np.inf, dtype=np.float64)

    h_in, w_in = mask.shape
    grid = np.where(mask, 0.0, np.inf)

    # Lintasan 1: sepanjang kolom (vertikal)
    temp = np.empty_like(grid)
    for x in range(w_in):
        temp[:, x] = _edt_1d_squared(grid[:, x])

    # Lintasan 2: sepanjang baris (horizontal)
    dist_sq = np.empty_like(grid)
    for y in range(h_in):
        dist_sq[y, :] = _edt_1d_squared(temp[y, :])

    return np.sqrt(dist_sq)


def compute_pratt_fom(
    ground_truth: np.ndarray,
    predicted: np.ndarray,
    alpha: float = 1.0 / 9.0,
    dist_map: np.ndarray | None = None,
) -> float:
    """Menghitung Pratt's Figure of Merit (PFOM) pada rentang [0, 1].

    PFOM = (1 / max(N_ideal, N_detected)) * sum_{i=1}^{N_detected} 1 / (1 + alpha * d_i^2)
    dengan d_i adalah jarak Euclidean dari piksel tepi terdeteksi ke tepi ideal terdekat.
    Parameter opsional dist_map memungkinkan penggunaan ulang peta jarak ground_truth
    pada eksperimen Monte Carlo agar tidak dihitung berulang kali.
    """
    gt_mask = np.asarray(ground_truth) > 0
    pr_mask = np.asarray(predicted) > 0
    if gt_mask.shape != pr_mask.shape:
        raise ValueError("Dimensi ground_truth dan predicted harus sama.")

    n_ideal = int(np.sum(gt_mask))
    n_det = int(np.sum(pr_mask))
    if n_ideal == 0 and n_det == 0:
        return 1.0
    if n_ideal == 0 or n_det == 0:
        return 0.0

    dm = dist_map if dist_map is not None else euclidean_distance_transform(gt_mask)
    d_detected = dm[pr_mask]
    score_sum = float(np.sum(1.0 / (1.0 + alpha * (d_detected * d_detected))))
    return score_sum / float(max(n_ideal, n_det))


def compute_edge_density(binary_edge: np.ndarray) -> float:
    """Menghitung persentase piksel tepi (0-100%) terhadap luas citra total."""
    mask = np.asarray(binary_edge) > 0
    if mask.size == 0:
        return 0.0
    return float(np.mean(mask) * 100.0)


def compute_edge_metrics(
    ground_truth: np.ndarray,
    predicted: np.ndarray,
    tolerance_px: int = 1,
    dist_map: np.ndarray | None = None,
) -> Dict[str, float]:
    """Menghitung metrik segmentasi tepi biner terhadap ground truth.

    Mengembalikan Precision, Recall, F1-Score, IoU, PFOM, dan Edge Density.
    Toleransi spasial tolerance_px (bawaan 1 piksel) mengakomodasi perbedaan
    posisi sub-piksel antara operator 2x2 (Roberts) dan 3x3 (Sobel/Prewitt).
    """
    gt_mask = np.asarray(ground_truth) > 0
    pr_mask = np.asarray(predicted) > 0
    if gt_mask.shape != pr_mask.shape:
        raise ValueError("Dimensi ground_truth dan predicted harus sama.")

    gt_dilated = _dilate_binary_chebyshev(gt_mask, tolerance_px)
    pr_dilated = _dilate_binary_chebyshev(pr_mask, tolerance_px)

    n_pr = int(np.sum(pr_mask))
    n_gt = int(np.sum(gt_mask))

    tp_precision = int(np.sum(pr_mask & gt_dilated))
    tp_recall = int(np.sum(gt_mask & pr_dilated))

    precision = tp_precision / float(n_pr) if n_pr > 0 else 0.0
    recall = tp_recall / float(n_gt) if n_gt > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )

    # IoU berbasis irisan tepat dan toleransi
    exact_inter = int(np.sum(gt_mask & pr_mask))
    exact_union = int(np.sum(gt_mask | pr_mask))
    iou_exact = exact_inter / float(exact_union) if exact_union > 0 else 0.0

    pfom = compute_pratt_fom(gt_mask, pr_mask, dist_map=dist_map)
    density = compute_edge_density(pr_mask)

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "iou_exact": iou_exact,
        "pfom": pfom,
        "edge_density_pct": density,
        "edge_pixels": float(n_pr),
    }
