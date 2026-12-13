"""Modul pembangkit visualisasi 300 DPI dan diagram hitam-putih untuk Topik 09.

Seluruh diagram konseptual dan diagram alir dibuat murni hitam-putih tanpa warna,
sedangkan grafik kuantitatif menggunakan gaya publikasi monokrom dengan pembeda
tipe garis, penanda, dan pola arsir agar tetap tajam saat dicetak hitam-putih.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from .experiments import (
    DATA_DIR,
    DEFAULT_THRESHOLD,
    METRICS_DIR,
    NOISE_SEED,
    prepare_datasets,
)
from .image_io import add_gaussian_noise, generate_analytical_field
from .numerical_diff import (
    SUPPORTED_OPERATORS,
    apply_threshold,
    compute_gradient,
    detect_edges,
    normalize_to_uint8,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

# Konfigurasi tipografi publikasi ilmiah dengan mathtext STIX (selaras Times New Roman)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 0.9,
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "text.color": "#111111",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)

OP_LABELS: Dict[str, str] = {
    "sobel": r"Sobel ($3\times 3$)",
    "prewitt": r"Prewitt ($3\times 3$)",
    "roberts": r"Roberts ($2\times 2$)",
}

# Gaya monokrom yang mudah dibedakan secara visual maupun saat cetak hitam-putih
OP_STYLES: Dict[str, Dict[str, Any]] = {
    "sobel": {"color": "#000000", "linestyle": "-", "marker": "o", "linewidth": 2.0, "markersize": 5.5},
    "prewitt": {"color": "#4D4D4D", "linestyle": "--", "marker": "s", "linewidth": 1.8, "markersize": 5.5},
    "roberts": {"color": "#808080", "linestyle": ":", "marker": "^", "linewidth": 1.9, "markersize": 6.0},
}


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _draw_bw_box(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    text: str,
    *,
    rounded: bool = False,
    fill: str = "#FFFFFF",
    lw: float = 1.2,
    fontsize: float = 8.5,
    bold: bool = False,
    linespacing: float = 1.32,
) -> None:
    boxstyle = "round,pad=0.0,rounding_size=0.022" if rounded else "square,pad=0.0"
    patch = mpatches.FancyBboxPatch(
        (cx - w / 2.0, cy - h / 2.0),
        w,
        h,
        boxstyle=boxstyle,
        facecolor=fill,
        edgecolor="#000000",
        linewidth=lw,
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#000000",
        linespacing=linespacing,
    )


def _draw_bw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.15, mutation_scale=11),
    )


def plot_fig_2_1_kernel_decomposition_bw() -> Path:
    """Gambar 2.1: Diagram hitam-putih dekomposisi separabel & respons frekuensi smoothing."""
    fig = plt.figure(figsize=(10.8, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)

    # Panel kiri: Diagram skematis hitam-putih struktur kernel
    ax_diag = fig.add_subplot(gs[0, 0])
    ax_diag.set_xlim(0.0, 1.0)
    ax_diag.set_ylim(0.0, 1.0)
    ax_diag.axis("off")
    ax_diag.set_title("(a) Dekomposisi Separabel Operator Gradien", fontsize=10.5, fontweight="bold", pad=8)

    _draw_bw_box(
        ax_diag, 0.50, 0.84, 0.94, 0.24,
        "Operator Sobel ($3\\times 3$, Orde $O(h^2)$)\n"
        "$G_x = [1,\\, 2,\\, 1]^T \\cdot [-1,\\, 0,\\, 1]$\n"
        "Penghalus Binomial Gaussian $[1,\\, 2,\\, 1]/4$ dan Beda Terpusat",
        fill="#F5F5F5", fontsize=9.0,
    )
    _draw_bw_box(
        ax_diag, 0.50, 0.52, 0.94, 0.24,
        "Operator Prewitt ($3\\times 3$, Orde $O(h^2)$)\n"
        "$G_x = [1,\\, 1,\\, 1]^T \\cdot [-1,\\, 0,\\, 1]$\n"
        "Penghalus Rata-rata Seragam $[1,\\, 1,\\, 1]/3$ dan Beda Terpusat",
        fill="#FFFFFF", fontsize=9.0,
    )
    _draw_bw_box(
        ax_diag, 0.50, 0.20, 0.94, 0.24,
        "Operator Roberts ($2\\times 2$, Orde $O(h)$ di simpul $(x, y)$)\n"
        "$G_x = [[1,\\, 0],\\, [0,\\, -1]],\\quad G_y = [[0,\\, 1],\\, [-1,\\, 0]]$\n"
        "Beda Maju Diagonal $45^\\circ / 135^\\circ$ Tanpa Komponen Penghalus",
        fill="#FFFFFF", fontsize=9.0,
    )

    # Panel kanan: Respons frekuensi fungsi transfer komponen smoothing
    ax_freq = fig.add_subplot(gs[0, 1])
    omega = np.linspace(0.0, np.pi, 400)
    h_sobel = np.cos(omega / 2.0) ** 2
    h_prewitt = np.abs((1.0 + 2.0 * np.cos(omega)) / 3.0)
    h_roberts = np.ones_like(omega)

    ax_freq.plot(omega / np.pi, h_sobel, label=r"Sobel: $\cos^2(\omega/2)$ (Nol di Nyquist)", **OP_STYLES["sobel"], markevery=50)
    ax_freq.plot(omega / np.pi, h_prewitt, label=r"Prewitt: $|(1 + 2\cos\omega)/3|$ (Sidelobe $1/3$)", **OP_STYLES["prewitt"], markevery=50)
    ax_freq.plot(omega / np.pi, h_roberts, label=r"Roberts: $1{,}0$ (Tanpa Redaman)", **OP_STYLES["roberts"], markevery=50)

    ax_freq.annotate(
        "Redaman sempurna\ndi frekuensi Nyquist",
        xy=(1.0, 0.01),
        xytext=(0.52, 0.62),
        fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.2),
        arrowprops=dict(arrowstyle="->", color="#000000", lw=0.95),
    )
    ax_freq.annotate(
        r"Sidelobe $1/3$",
        xy=(1.0, 1.0 / 3.0),
        xytext=(0.72, 0.48),
        fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.95),
    )

    ax_freq.set_title("(b) Respons Frekuensi Komponen Penghalus", fontsize=10.5, fontweight="bold", pad=8)
    ax_freq.set_xlabel(r"Frekuensi Spasial Ternormalisasi ($\omega / \pi$)", fontsize=9.5)
    ax_freq.set_ylabel(r"Magnitudo Penguatan $|H_{\mathrm{smooth}}(\omega)|$", fontsize=9.5)
    ax_freq.set_xlim(0.0, 1.02)
    ax_freq.set_ylim(-0.04, 1.12)
    ax_freq.grid(True, linestyle=":", linewidth=0.6, color="#BFBFBF")
    ax_freq.legend(frameon=True, edgecolor="#000000", fontsize=8.3, loc="lower left")

    return _save_fig(fig, "fig_2_1_dekomposisi_kernel_bw.png")


def plot_fig_3_1_flowchart_bw() -> Path:
    """Gambar 3.1: Diagram alir (flowchart) metodologi murni hitam-putih."""
    fig, ax = plt.subplots(figsize=(8.2, 9.8))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.50, 0.98,
        "Diagram Alir Implementasi dan Eksperimen Deteksi Tepi Numerik",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#000000",
    )

    _draw_bw_box(ax, 0.50, 0.925, 0.24, 0.044, "Mulai", rounded=True, fill="#EFEFEF", lw=1.4, bold=True)
    _draw_bw_arrow(ax, 0.50, 0.903, 0.50, 0.866)

    _draw_bw_box(
        ax, 0.50, 0.824, 0.78, 0.084,
        "Penyiapan Data Uji (Resolusi $512 \\times 512$ dan Kisi Analitik)\n"
        "Citra Sintetis Geometris (+ Ground Truth), Medan Analitik Mulus,\n"
        "Foto Nyata Gedung Sate, dan Foto Nyata Potret Alami",
        fontsize=8.3,
    )
    _draw_bw_arrow(ax, 0.50, 0.782, 0.50, 0.748)

    _draw_bw_box(
        ax, 0.50, 0.706, 0.78, 0.084,
        "Pra-pemrosesan dan Injeksi Derau Terkendali (Presisi float64)\n"
        "Konversi Grayscale Manual (ITU-R BT.601), Injeksi Derau Gaussian\n"
        "$\\sigma \\in \\{0, 5, 10, 20, 30, 40\\}$, dan Padding 2D Manual (Replicate / Zero)",
        fontsize=8.3,
    )

    # Percabangan ke 3 operator turunan numerik
    ax.plot([0.50, 0.50], [0.664, 0.636], color="#000000", lw=1.15)
    ax.plot([0.17, 0.83], [0.636, 0.636], color="#000000", lw=1.15)
    for x_branch in (0.17, 0.50, 0.83):
        _draw_bw_arrow(ax, x_branch, 0.636, x_branch, 0.604)

    _draw_bw_box(
        ax, 0.17, 0.534, 0.29, 0.140,
        "Operator Sobel ($3\\times 3$)\n"
        "Beda Terpusat $O(h^2)$\n"
        "Bobot Binomial $[1, 2, 1]$\n"
        "Konvolusi 2D Mandiri",
        fontsize=8.1,
    )
    _draw_bw_box(
        ax, 0.50, 0.534, 0.29, 0.140,
        "Operator Prewitt ($3\\times 3$)\n"
        "Beda Terpusat $O(h^2)$\n"
        "Bobot Seragam $[1, 1, 1]$\n"
        "Konvolusi 2D Mandiri",
        fontsize=8.1,
    )
    _draw_bw_box(
        ax, 0.83, 0.534, 0.29, 0.140,
        "Operator Roberts ($2\\times 2$)\n"
        "Beda Maju Diagonal $O(h)$\n"
        "Tanpa Penghalusan\n"
        "Konvolusi 2D Mandiri",
        fontsize=8.1,
    )

    # Penggabungan kembali
    for x_branch in (0.17, 0.50, 0.83):
        ax.plot([x_branch, x_branch], [0.464, 0.436], color="#000000", lw=1.15)
    ax.plot([0.17, 0.83], [0.436, 0.436], color="#000000", lw=1.15)
    _draw_bw_arrow(ax, 0.50, 0.436, 0.50, 0.404)

    _draw_bw_box(
        ax, 0.50, 0.360, 0.78, 0.092,
        "Perhitungan Vektor Gradien dan Binerisasi Ambang Batas\n"
        "Magnitudo $M(x, y) = \\sqrt{G_x^2 + G_y^2}$, Arah $\\theta = \\mathrm{atan2}(G_y, G_x)$,\n"
        "Normalisasi $[0, 255]$, dan Variasi Threshold $T \\in [20, 150]$",
        fontsize=8.2,
        linespacing=1.55,
    )
    _draw_bw_arrow(ax, 0.50, 0.314, 0.50, 0.288)

    _draw_bw_box(
        ax, 0.50, 0.242, 0.78, 0.092,
        "Evaluasi Kuantitatif & Verifikasi Komputasi Numerik\n"
        "Uji Orde Konvergensi (p), Galat Sudut (Isotropi), MSE / RMSE / PSNR,\n"
        "Precision / Recall / F1-Score / PFOM, dan Benchmark Waktu Eksekusi",
        fontsize=8.3,
    )
    _draw_bw_arrow(ax, 0.50, 0.196, 0.50, 0.164)

    _draw_bw_box(
        ax, 0.50, 0.128, 0.78, 0.072,
        "Luaran: Visualisasi Peta Gradien, Grafik Analisis 300 DPI,\n"
        "Rekapitulasi Tabel Metrik (CSV/JSON), dan Laporan Akhir",
        fontsize=8.3,
    )
    _draw_bw_arrow(ax, 0.50, 0.092, 0.50, 0.058)

    _draw_bw_box(ax, 0.50, 0.036, 0.24, 0.044, "Selesai", rounded=True, fill="#EFEFEF", lw=1.4, bold=True)

    return _save_fig(fig, "fig_3_1_flowchart_metodologi_bw.png")


def plot_fig_3_2_datasets(datasets: Dict[str, Dict[str, Any]]) -> Path:
    """Gambar 3.2: Empat dataset uji utama yang digunakan pada eksperimen."""
    field = generate_analytical_field(grid_n=256)
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.1))

    axes[0].imshow(datasets["geometris"]["gray"], cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("(a) Sintetis Geometris\n($512 \\times 512$ + Ground Truth)", fontsize=8.5, fontweight="bold")

    axes[1].imshow(field["image"], cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("(b) Medan Analitik Mulus\n(Turunan Eksak $C^{\\infty}$)", fontsize=8.5, fontweight="bold")

    axes[2].imshow(datasets["gedung_sate"]["rgb"])
    axes[2].set_title("(c) Foto Gedung Sate\n($512 \\times 512$, Arsitektur)", fontsize=8.5, fontweight="bold")

    axes[3].imshow(datasets["potret_alami"]["rgb"])
    axes[3].set_title("(d) Foto Potret Alami\n($512 \\times 512$, NASA PD)", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#111111")
            spine.set_linewidth(0.8)

    fig.tight_layout(w_pad=0.8)
    return _save_fig(fig, "fig_3_2_dataset_uji.png")


def _plot_gradient_decomposition_grid(
    gray: np.ndarray,
    title: str,
    filename: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> Path:
    fig, axes = plt.subplots(3, 4, figsize=(10.6, 7.6))
    col_titles = [
        r"Komponen $|G_x|$ (atau $|G_u|$)",
        r"Komponen $|G_y|$ (atau $|G_v|$)",
        r"Magnitudo Gradien $M(x, y)$",
        f"Peta Tepi Biner ($T = {int(threshold)}$)",
    ]

    for row_idx, op in enumerate(SUPPORTED_OPERATORS):
        out = detect_edges(gray, op, threshold=threshold, normalize_magnitude=True)
        gx_disp = normalize_to_uint8(np.abs(out.gradient.gx))
        gy_disp = normalize_to_uint8(np.abs(out.gradient.gy))

        panels = [gx_disp, gy_disp, out.magnitude_display, out.binary_edge]
        for col_idx, panel in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(panel, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.0, fontweight="bold", pad=5)
            if col_idx == 0:
                ax.set_ylabel(OP_LABELS[op], fontsize=9.2, fontweight="bold", labelpad=6)

    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=0.6, w_pad=0.5)
    return _save_fig(fig, filename)


def plot_fig_4_3_portrait_and_roi(datasets: Dict[str, Dict[str, Any]]) -> Path:
    """Gambar 4.3: Perbandingan kontur Foto Potret Alami dan zoom ROI Gedung Sate."""
    gedung = datasets["gedung_sate"]["gray"]
    potret = datasets["potret_alami"]["gray"]

    # ROI Gedung Sate di area atap menara tengah & deret jendela
    ry0, ry1, rx0, rx1 = 120, 310, 175, 365
    # ROI Potret di area wajah & kerah helm
    py0, py1, px0, px1 = 40, 290, 115, 365

    fig, axes = plt.subplots(2, 4, figsize=(10.8, 7.0))

    axes[0, 0].imshow(gedung[ry0:ry1, rx0:rx1], cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("ROI Asli Gedung Sate\n(Atap & Menara)", fontsize=9.0, fontweight="bold", pad=6)
    axes[1, 0].imshow(potret[py0:py1, px0:px1], cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("ROI Asli Potret Alami\n(Wajah & Kerah Helm)", fontsize=9.0, fontweight="bold", pad=6)

    for idx, op in enumerate(SUPPORTED_OPERATORS, start=1):
        out_g = detect_edges(gedung, op, threshold=40.0, normalize_magnitude=True)
        out_p = detect_edges(potret, op, threshold=40.0, normalize_magnitude=True)

        axes[0, idx].imshow(out_g.binary_edge[ry0:ry1, rx0:rx1], cmap="gray", vmin=0, vmax=255)
        axes[0, idx].set_title(f"{OP_LABELS[op]}\n(T = 40)", fontsize=9.0, fontweight="bold", pad=6)

        axes[1, idx].imshow(out_p.binary_edge[py0:py1, px0:px1], cmap="gray", vmin=0, vmax=255)
        axes[1, idx].set_title(f"{OP_LABELS[op]}\n(T = 40)", fontsize=9.0, fontweight="bold", pad=6)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Perbandingan Ketajaman dan Kontinuitas Kontur pada Area Fokus (ROI)",
        fontsize=11.0,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.87, bottom=0.02, left=0.02, right=0.98, hspace=0.30, wspace=0.08)
    return _save_fig(fig, "fig_4_3_perbandingan_roi_alami.png")


def plot_fig_4_4_convergence_and_isotropy(results: Dict[str, Any]) -> Path:
    """Gambar 4.4: Kurva log-log konvergensi O(h) vs O(h^2) dan galat sudut gradien."""
    grid_rows = results["scenario_2_convergence"]["grid_rows"]
    orders = results["scenario_2_convergence"]["convergence_orders"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    for op in SUPPORTED_OPERATORS:
        rows = [r for r in grid_rows if r["operator"] == op]
        hs = np.array([r["h"] for r in rows])
        rmses = np.array([r["rmse_node"] for r in rows])
        angs = np.array([r["angular_error_deg_node"] for r in rows])
        p_val = orders[op]["fitted_order"]

        ax1.loglog(hs, rmses, label=f"{OP_LABELS[op]} (p = {p_val:.2f})", **OP_STYLES[op])
        ax2.loglog(hs, angs, label=OP_LABELS[op], **OP_STYLES[op])

    # Tambahkan kurva Roberts yang dievaluasi pada titik tengah (x + h/2, y + h/2)
    rob_rows = [r for r in grid_rows if r["operator"] == "roberts"]
    hs_rob = np.array([r["h"] for r in rob_rows])
    rmse_mid = np.array([r["rmse_midpoint"] for r in rob_rows])
    ang_mid = np.array([r["angular_error_deg_midpoint"] for r in rob_rows])
    p_mid = orders["roberts_midpoint"]["fitted_order"]

    ax1.loglog(
        hs_rob, rmse_mid,
        label=f"Roberts di Titik Tengah (p = {p_mid:.2f})",
        color="#262626", linestyle="-.", marker="D", linewidth=1.6, markersize=4.8,
    )
    ax2.loglog(
        hs_rob, ang_mid,
        label="Roberts di Titik Tengah",
        color="#262626", linestyle="-.", marker="D", linewidth=1.6, markersize=4.8,
    )

    # Garis pemandu orde teoritis O(h) dan O(h^2)
    h_ref = np.array([hs_rob[-1], hs_rob[0]])
    ax1.loglog(h_ref, 38.0 * h_ref, color="#B0B0B0", linestyle="-", linewidth=1.0, label=r"Acuan Kemiringan $O(h)$")
    ax1.loglog(h_ref, 50.0 * (h_ref ** 2), color="#B0B0B0", linestyle="--", linewidth=1.0, label=r"Acuan Kemiringan $O(h^2)$")

    ax1.set_title("(a) Konvergensi Galat Pemotongan Magnitudo Gradien", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel(r"Jarak Kisi $h$ (radian)")
    ax1.set_ylabel("RMSE Magnitudo Gradien")
    ax1.grid(True, which="both", linestyle=":", linewidth=0.55, color="#CCCCCC")
    ax1.legend(frameon=True, edgecolor="#111111", fontsize=7.4, loc="lower right")

    ax2.set_title("(b) Galat Sudut Gradien Rata-rata (Isotropi Arah)", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel(r"Jarak Kisi $h$ (radian)")
    ax2.set_ylabel("Galat Sudut Rata-rata (derajat)")
    ax2.grid(True, which="both", linestyle=":", linewidth=0.55, color="#CCCCCC")
    ax2.legend(frameon=True, edgecolor="#111111", fontsize=7.6, loc="lower right")

    import matplotlib.ticker as mticker

    for ax_conv in (ax1, ax2):
        ax_conv.set_xticks([0.012, 0.025, 0.05, 0.1, 0.2])
        ax_conv.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax_conv.get_xaxis().set_minor_formatter(mticker.NullFormatter())

    fig.tight_layout(w_pad=1.8)
    return _save_fig(fig, "fig_4_4_konvergensi_dan_isotropi.png")


def plot_fig_4_5_noise_visual(datasets: Dict[str, Dict[str, Any]]) -> Path:
    """Gambar 4.5: Perbandingan visual ketahanan derau (sigma = 0, 10, 30) pada Citra Geometris & Gedung Sate."""
    geom = datasets["geometris"]["gray"]
    gedung = datasets["gedung_sate"]["gray"]

    fig, axes = plt.subplots(4, 4, figsize=(10.6, 10.2))
    configs = [
        (geom, 0.0, "Geometris\n(Bersih, $\\sigma = 0$)"),
        (geom, 20.0, "Geometris\n(Derau, $\\sigma = 20$)"),
        (gedung, 0.0, "Gedung Sate\n(Bersih, $\\sigma = 0$)"),
        (gedung, 20.0, "Gedung Sate\n(Derau, $\\sigma = 20$)"),
    ]
    col_headers = ["Citra Masukan", r"Sobel ($3\times 3$)", r"Prewitt ($3\times 3$)", r"Roberts ($2\times 2$)"]

    for r_idx, (base_img, sigma, row_label) in enumerate(configs):
        noisy = add_gaussian_noise(base_img, sigma=sigma, seed=NOISE_SEED)
        axes[r_idx, 0].imshow(noisy, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=8.8, fontweight="bold", labelpad=5)

        for c_idx, op in enumerate(SUPPORTED_OPERATORS, start=1):
            g_clean = compute_gradient(base_img, op, normalized=True)
            max_clean = float(np.max(g_clean.magnitude))
            g_cur = compute_gradient(noisy, op, normalized=True)
            disp = normalize_to_uint8(g_cur.magnitude, scale_max=max_clean)
            edge = apply_threshold(disp, DEFAULT_THRESHOLD)
            axes[r_idx, c_idx].imshow(edge, cmap="gray", vmin=0, vmax=255)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(col_headers[c_idx], fontsize=9.2, fontweight="bold", pad=5)

    fig.suptitle("Perbandingan Deteksi Tepi pada Citra Bersih vs Terdistorsi Derau Gaussian (T = 50)", fontsize=10.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.978], h_pad=0.6, w_pad=0.5)
    return _save_fig(fig, "fig_4_5_ketahanan_derau_visual.png")


def plot_fig_4_6_noise_metrics(results: Dict[str, Any]) -> Path:
    """Gambar 4.6: Kurva degradasi F1-Score, PSNR peta gradien, serta rasio variansi derau."""
    img_rows = results["scenario_3_noise"]["image_rows"]
    theory_rows = results["scenario_3_noise"]["noise_theory_rows"]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1))

    # Panel (a): F1-Score Citra Geometris vs sigma
    for op in SUPPORTED_OPERATORS:
        rows = [r for r in img_rows if r["dataset"] == "geometris" and r["operator"] == op]
        sigmas = [r["sigma"] for r in rows]
        f1s = [r["f1_score"] for r in rows]
        axes[0].plot(sigmas, f1s, label=OP_LABELS[op], **OP_STYLES[op])
    axes[0].set_title("(a) F1-Score Citra Geometris", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel(r"Simpangan Baku Derau ($\sigma$)", fontsize=9.2)
    axes[0].set_ylabel("F1-Score (Skala 0 - 1)", fontsize=9.2)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[0].legend(frameon=True, edgecolor="#111111", fontsize=8.0, loc="lower left")

    # Panel (b): PSNR Peta Magnitudo Gedung Sate vs sigma (sigma > 0)
    for op in SUPPORTED_OPERATORS:
        rows = [
            r for r in img_rows
            if r["dataset"] == "gedung_sate" and r["operator"] == op and r["sigma"] > 0
        ]
        sigmas = [r["sigma"] for r in rows]
        psnrs = [r["disp_psnr_vs_clean"] for r in rows]
        axes[1].plot(sigmas, psnrs, label=OP_LABELS[op], **OP_STYLES[op])
    axes[1].set_title("(b) PSNR Magnitudo Gedung Sate", fontsize=9.8, fontweight="bold")
    axes[1].set_xlabel(r"Simpangan Baku Derau ($\sigma$)", fontsize=9.2)
    axes[1].set_ylabel("PSNR terhadap Gradien Bersih (dB)", fontsize=9.2)
    axes[1].grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[1].legend(frameon=True, edgecolor="#111111", fontsize=8.0, loc="upper right")

    # Panel (c): Diagram batang hitam-putih variansi derau putih & respons Nyquist
    ops_order = ["sobel", "prewitt", "roberts"]
    x_pos = np.arange(len(ops_order))
    width = 0.34
    var_ratios = [
        next(r["empirical_var_ratio_gx"] for r in theory_rows if r["operator"] == op)
        for op in ops_order
    ]
    nyq_gains = [
        next(r["theoretical_nyquist_gain"] for r in theory_rows if r["operator"] == op)
        for op in ops_order
    ]

    b1 = axes[2].bar(
        x_pos - width / 2, var_ratios, width,
        color="#262626", edgecolor="#000000", label=r"Rasio $\mathrm{Var}(G_x)/\sigma^2$ (Derau Putih)",
    )
    b2 = axes[2].bar(
        x_pos + width / 2, nyq_gains, width,
        color="#E0E0E0", edgecolor="#000000", hatch="///", label="Penguatan Penghalus di Nyquist",
    )
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            axes[2].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.025,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.6,
            )

    axes[2].set_title("(c) Propagasi Variansi & Redaman Nyquist", fontsize=9.2, fontweight="bold")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(["Sobel", "Prewitt", "Roberts"], fontsize=8.5)
    axes[2].set_ylabel("Rasio / Penguatan Ternormalisasi")
    axes[2].set_ylim(0.0, 1.22)
    axes[2].grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[2].legend(frameon=True, edgecolor="#111111", fontsize=7.1, loc="upper left")

    fig.tight_layout(w_pad=1.4)
    return _save_fig(fig, "fig_4_6_grafik_ketahanan_derau.png")


def plot_fig_4_7_threshold_sensitivity(
    datasets: Dict[str, Dict[str, Any]],
    results: Dict[str, Any],
) -> Path:
    """Gambar 4.7: Visualisasi variasi T dan kurva F1-Score & Edge Density pada T in [20, 150]."""
    gedung = datasets["gedung_sate"]["gray"]
    t_rows = results["scenario_4_threshold"]

    fig = plt.figure(figsize=(10.8, 7.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.34)

    # Baris atas: visualisasi Sobel pada Gedung Sate untuk T = 20, 60, 100, 150
    gs_top = gs[0].subgridspec(1, 4, wspace=0.08)
    t_show = [20.0, 60.0, 100.0, 150.0]
    grad_sobel = compute_gradient(gedung, "sobel", normalized=False)
    mag_disp = normalize_to_uint8(grad_sobel.magnitude)
    for idx, t_val in enumerate(t_show):
        ax_img = fig.add_subplot(gs_top[0, idx])
        edge = apply_threshold(mag_disp, t_val)
        dens = float(np.mean(edge > 0) * 100.0)
        ax_img.imshow(edge, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(f"Sobel T = {int(t_val)}\n(Edge Density: {dens:.2f}%)", fontsize=8.5, fontweight="bold")
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    # Baris bawah: dua grafik kuantitatif
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.25)
    ax_f1 = fig.add_subplot(gs_bot[0, 0])
    ax_dens = fig.add_subplot(gs_bot[0, 1])

    for op in SUPPORTED_OPERATORS:
        r_noisy = [r for r in t_rows if r["case"] == "geometris_derau15" and r["operator"] == op]
        r_gedung = [r for r in t_rows if r["case"] == "gedung_sate" and r["operator"] == op]

        ts = [r["threshold"] for r in r_noisy]
        ax_f1.plot(ts, [r["f1_score"] for r in r_noisy], label=OP_LABELS[op], **OP_STYLES[op])
        ax_dens.plot(
            [r["threshold"] for r in r_gedung],
            [r["edge_density_pct"] for r in r_gedung],
            label=OP_LABELS[op],
            **OP_STYLES[op],
        )

    ax_f1.set_title(r"(a) F1-Score vs Threshold (Geometris, $\sigma = 15$)", fontsize=9.2, fontweight="bold")
    ax_f1.set_xlabel(r"Nilai Ambang Batas ($T$)")
    ax_f1.set_ylabel("F1-Score")
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax_f1.legend(frameon=True, edgecolor="#111111", fontsize=7.8, loc="lower right")

    ax_dens.set_title("(b) Kerapatan Piksel Tepi vs Threshold (Gedung Sate)", fontsize=9.2, fontweight="bold")
    ax_dens.set_xlabel(r"Nilai Ambang Batas ($T$)")
    ax_dens.set_ylabel("Kerapatan Tepi / Edge Density (%)")
    ax_dens.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax_dens.legend(frameon=True, edgecolor="#111111", fontsize=7.8, loc="upper right")

    fig.suptitle(r"Analisis Pengaruh Nilai Ambang Batas ($T \in [20, 150]$) terhadap Ketebalan dan Kontinuitas Tepi", fontsize=10.2, fontweight="bold", y=0.985)
    return _save_fig(fig, "fig_4_7_sensitivitas_threshold.png")


def plot_fig_4_8_performance_and_boundary(results: Dict[str, Any]) -> Path:
    """Gambar 4.8: Benchmark waktu eksekusi dan komparasi artefak padding batas."""
    perf = results["scenario_5_performance"]
    scaling = perf["vectorized_scaling"]
    boundary = perf["boundary_padding"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel (a): Waktu eksekusi vektorisasi vs dimensi citra
    sizes = [128, 256, 512]
    x_pos = np.arange(len(sizes))
    width = 0.25
    fills = {"sobel": "#1A1A1A", "prewitt": "#808080", "roberts": "#E6E6E6"}
    hatches = {"sobel": "", "prewitt": "//", "roberts": ".."}

    max_bar_top = 0.0
    for idx, op in enumerate(SUPPORTED_OPERATORS):
        means = [
            next(r["mean_ms"] for r in scaling if r["size"] == sz and r["operator"] == op)
            for sz in sizes
        ]
        stds = [
            next(r["std_ms"] for r in scaling if r["size"] == sz and r["operator"] == op)
            for sz in sizes
        ]
        offset = (idx - 1) * width
        bars = ax1.bar(
            x_pos + offset, means, width, yerr=stds, capsize=3,
            color=fills[op], edgecolor="#000000", hatch=hatches[op], label=OP_LABELS[op],
        )
        for bar, val, sd in zip(bars, means, stds):
            top = val + sd + 0.45
            max_bar_top = max(max_bar_top, top)
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                top,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.2,
            )

    ax1.set_title("(a) Waktu Eksekusi Vektorisasi per Resolusi Citra", fontsize=9.3, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([r"$128 \times 128$", r"$256 \times 256$", r"$512 \times 512$"], fontsize=8.5)
    ax1.set_ylabel("Waktu Eksekusi Rata-rata (ms)")
    ax1.set_ylim(0.0, max_bar_top * 1.16)
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax1.legend(frameon=True, edgecolor="#111111", fontsize=7.8, loc="upper left")

    # Panel (b): Magnitudo artifisial pada bingkai luar (zero vs replicate padding)
    ops_order = ["sobel", "prewitt", "roberts"]
    x2 = np.arange(len(ops_order))
    w2 = 0.34
    zero_vals = [
        next(r["border_mean_mag_zero"] for r in boundary if r["operator"] == op)
        for op in ops_order
    ]
    rep_vals = [
        next(r["border_mean_mag_replicate"] for r in boundary if r["operator"] == op)
        for op in ops_order
    ]
    b_z = ax2.bar(x2 - w2 / 2, zero_vals, w2, color="#2B2B2B", edgecolor="#000000", label="Zero Padding")
    b_r = ax2.bar(x2 + w2 / 2, rep_vals, w2, color="#DCDCDC", edgecolor="#000000", hatch="///", label="Replicate Padding")
    for bars in (b_z, b_r):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.1f}",
                ha="center", va="bottom", fontsize=7.8,
            )

    ax2.set_title("(b) Gradien Artifisial pada Bingkai Terluar Citra", fontsize=9.3, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Sobel", "Prewitt", "Roberts"], fontsize=8.5)
    ax2.set_ylabel("Rata-rata Magnitudo Gradien Bingkai")
    ax2.set_ylim(0.0, max(zero_vals) * 1.35)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax2.legend(frameon=True, edgecolor="#111111", fontsize=7.8, loc="upper right")

    fig.tight_layout(w_pad=1.6)
    return _save_fig(fig, "fig_4_8_kinerja_dan_padding.png")


def plot_fig_B_1_appendix_portrait(datasets: Dict[str, Dict[str, Any]]) -> Path:
    """Gambar B.1 (Lampiran B): Galeri deteksi tepi Foto Potret Alami pada berbagai derau."""
    potret = datasets["potret_alami"]["gray"]
    fig, axes = plt.subplots(3, 4, figsize=(10.4, 7.6))
    sigmas = [0.0, 10.0, 25.0]
    headers = ["Masukan Grayscale", "Sobel (T=45)", "Prewitt (T=45)", "Roberts (T=45)"]

    for r_idx, sigma in enumerate(sigmas):
        noisy = add_gaussian_noise(potret, sigma=sigma, seed=NOISE_SEED)
        axes[r_idx, 0].imshow(noisy, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_ylabel(f"Derau $\\sigma = {int(sigma)}$", fontsize=9.0, fontweight="bold", labelpad=6)

        for c_idx, op in enumerate(SUPPORTED_OPERATORS, start=1):
            g_clean = compute_gradient(potret, op, normalized=True)
            max_c = float(np.max(g_clean.magnitude))
            g_cur = compute_gradient(noisy, op, normalized=True)
            disp = normalize_to_uint8(g_cur.magnitude, scale_max=max_c)
            axes[r_idx, c_idx].imshow(apply_threshold(disp, 45.0), cmap="gray", vmin=0, vmax=255)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(headers[c_idx], fontsize=9.0, fontweight="bold", pad=5)

    fig.suptitle("Galeri Pengujian Tambahan: Deteksi Tepi Foto Potret Alami pada Variasi Derau", fontsize=10.2, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.975], h_pad=0.6, w_pad=0.5)
    return _save_fig(fig, "fig_B_1_lampiran_potret_noise.png")


def plot_fig_4_9_monte_carlo_and_noise_types(results: Dict[str, Any]) -> Path:
    """Gambar 4.9 (Skenario 6): Monte Carlo Gaussian & Salt-and-Pepper + Interferensi Nyquist."""
    sc6 = results["scenario_6_monte_carlo"]
    mc_gauss = sc6["mc_gaussian"]
    mc_sp = sc6["mc_salt_pepper"]
    nyq_rows = sc6["nyquist_image"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))

    # Panel (a): Monte Carlo Gaussian (N = 20 seed) dengan error bar +/- 1 SD
    for op in SUPPORTED_OPERATORS:
        rows = [r for r in mc_gauss if r["operator"] == op]
        xs = np.array([r["sigma"] for r in rows])
        means = np.array([r["f1_mean"] for r in rows])
        stds = np.array([r["f1_std"] for r in rows])
        axes[0].errorbar(
            xs,
            means,
            yerr=stds,
            capsize=3.0,
            label=OP_LABELS[op],
            **OP_STYLES[op],
        )
    axes[0].set_title(r"(a) Monte Carlo Gaussian ($N = 20$ seed)", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel(r"Simpangan Baku Derau ($\sigma$)", fontsize=9.2)
    axes[0].set_ylabel(r"F1-Score (Mean $\pm$ SD)", fontsize=9.2)
    axes[0].set_ylim(0.0, 1.06)
    axes[0].grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[0].legend(frameon=True, edgecolor="#111111", fontsize=8.0, loc="lower left")

    # Panel (b): Monte Carlo Salt-and-Pepper (N = 20 seed) dengan error bar +/- 1 SD
    for op in SUPPORTED_OPERATORS:
        rows = [r for r in mc_sp if r["operator"] == op]
        xs = np.array([r["density"] * 100.0 for r in rows])
        means = np.array([r["f1_mean"] for r in rows])
        stds = np.array([r["f1_std"] for r in rows])
        axes[1].errorbar(
            xs,
            means,
            yerr=stds,
            capsize=3.0,
            label=OP_LABELS[op],
            **OP_STYLES[op],
        )
    axes[1].set_title(r"(b) Monte Carlo Salt-and-Pepper ($N = 20$)", fontsize=9.8, fontweight="bold")
    axes[1].set_xlabel("Kerapatan Impuls (%)", fontsize=9.2)
    axes[1].set_ylabel(r"F1-Score (Mean $\pm$ SD)", fontsize=9.2)
    axes[1].set_ylim(0.0, 1.06)
    axes[1].grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[1].legend(frameon=True, edgecolor="#111111", fontsize=8.0, loc="upper right")

    # Panel (c): Interferensi Periodik Frekuensi Nyquist pada Citra Geometris (T = 25)
    for op in SUPPORTED_OPERATORS:
        rows = [r for r in nyq_rows if r["operator"] == op]
        xs = np.array([r["amplitude"] for r in rows])
        f1s = np.array([r["f1_score"] for r in rows])
        axes[2].plot(xs, f1s, label=OP_LABELS[op], **OP_STYLES[op])
    axes[2].set_title(r"(c) Interferensi Nyquist ($T = 25$)", fontsize=9.8, fontweight="bold")
    axes[2].set_xlabel(r"Amplitudo Interferensi ($A$)", fontsize=9.2)
    axes[2].set_ylabel("F1-Score Citra Geometris", fontsize=9.2)
    axes[2].set_ylim(0.0, 1.06)
    axes[2].grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    axes[2].legend(frameon=True, edgecolor="#111111", fontsize=8.0, loc="lower left")

    fig.tight_layout(w_pad=1.6)
    return _save_fig(fig, "fig_4_9_monte_carlo_dan_ragam_derau.png")


def plot_fig_4_10_truncation_vs_roundoff(results: Dict[str, Any]) -> Path:
    """Gambar 4.10 (Skenario 7): Kurva 'V' galat pemotongan vs galat pembulatan."""
    sc7 = results["scenario_7_roundoff"]
    rows = sc7["rows"]
    theo = sc7["theoretical_opt"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    rows64 = [r for r in rows if r["precision"] == "float64"]
    rows32 = [r for r in rows if r["precision"] == "float32"]

    h64 = np.array([r["h"] for r in rows64])
    fwd64 = np.array([r["err_forward"] for r in rows64])
    bwd64 = np.array([r["err_backward"] for r in rows64])
    ctr64 = np.array([r["err_central"] for r in rows64])

    # Panel (a): Kurva V pada presisi float64
    ax1.loglog(h64, fwd64, color="#595959", linestyle="--", marker="o", markersize=3.5, markevery=4, linewidth=1.6, label=r"Beda Maju $O(h)$")
    ax1.loglog(h64, bwd64, color="#8C8C8C", linestyle=":", marker="^", markersize=3.8, markevery=4, linewidth=1.5, label=r"Beda Mundur $O(h)$")
    ax1.loglog(h64, ctr64, color="#000000", linestyle="-", marker="s", markersize=3.5, markevery=4, linewidth=2.0, label=r"Beda Terpusat $O(h^2)$")

    h_opt_f64 = theo["float64"]["h_opt_forward"]
    h_opt_c64 = theo["float64"]["h_opt_central"]
    ax1.axvline(h_opt_f64, color="#666666", linestyle="-.", linewidth=1.0, label=rf"$h_{{\mathrm{{opt}}}}$ Maju ($\approx {h_opt_f64:.1e}$)")
    ax1.axvline(h_opt_c64, color="#000000", linestyle="--", linewidth=1.0, label=rf"$h_{{\mathrm{{opt}}}}$ Terpusat ($\approx {h_opt_c64:.1e}$)")

    ax1.text(2e-13, 2e-2, "Dominasi Galat\nPembulatan $O(\\varepsilon/h)$", fontsize=8.0, bbox=dict(facecolor="white", edgecolor="#999999", pad=2.0))
    ax1.text(2e-3, 1e-10, "Dominasi Galat\nPemotongan", fontsize=8.0, bbox=dict(facecolor="white", edgecolor="#999999", pad=2.0))

    ax1.set_title(r"(a) Kurva 'V' Presisi Ganda IEEE 754 ($\mathrm{float64}$)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel(r"Ukuran Langkah $h$", fontsize=9.2)
    ax1.set_ylabel(r"Galat Absolut $|D_h f(1) - \cos(1)|$", fontsize=9.2)
    ax1.set_ylim(1e-13, 2.0)
    ax1.grid(True, which="both", linestyle=":", linewidth=0.55, color="#CCCCCC")
    ax1.legend(frameon=True, edgecolor="#111111", fontsize=7.5, loc="lower left")

    # Panel (b): Perbandingan float32 vs float64 untuk Beda Maju & Beda Terpusat
    h32 = np.array([r["h"] for r in rows32])
    fwd32 = np.array([r["err_forward"] for r in rows32])
    ctr32 = np.array([r["err_central"] for r in rows32])

    ax2.loglog(h32, fwd32, color="#808080", linestyle=":", marker="^", markersize=4.2, markevery=3, linewidth=1.7, label=r"Beda Maju ($\mathrm{float32}$)")
    ax2.loglog(h32, ctr32, color="#404040", linestyle="--", marker="D", markersize=4.0, markevery=3, linewidth=1.9, label=r"Beda Terpusat ($\mathrm{float32}$)")
    ax2.loglog(h64, ctr64, color="#000000", linestyle="-", marker="s", markersize=3.5, markevery=4, linewidth=2.0, label=r"Beda Terpusat ($\mathrm{float64}$)")

    h_opt_c32 = theo["float32"]["h_opt_central"]
    ax2.axvline(h_opt_c32, color="#404040", linestyle="--", linewidth=1.0, label=rf"$h_{{\mathrm{{opt}}}}$ Terpusat f32 ($\approx {h_opt_c32:.1e}$)")

    ax2.set_title(r"(b) Perbandingan Presisi $\mathrm{float32}$ vs $\mathrm{float64}$", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel(r"Ukuran Langkah $h$", fontsize=9.2)
    ax2.set_ylabel(r"Galat Absolut $|D_h f(1) - \cos(1)|$", fontsize=9.2)
    ax2.set_ylim(1e-13, 2.0)
    ax2.grid(True, which="both", linestyle=":", linewidth=0.55, color="#CCCCCC")
    ax2.legend(frameon=True, edgecolor="#111111", fontsize=7.8, loc="lower left")

    fig.tight_layout(w_pad=1.8)
    return _save_fig(fig, "fig_4_10_galat_pemotongan_vs_pembulatan.png")


def generate_all_figures(results: Dict[str, Any] | None = None) -> List[Path]:
    """Membangkitkan seluruh 14 gambar & diagram 300 DPI ke outputs/figures/."""
    datasets = prepare_datasets()
    if results is None:
        json_path = METRICS_DIR / "results.json"
        if not json_path.is_file():
            raise FileNotFoundError(
                f"Berkas hasil eksperimen tidak ditemukan: {json_path}. Jalankan src.experiments dahulu."
            )
        results = json.loads(json_path.read_text(encoding="utf-8"))

    paths = [
        plot_fig_2_1_kernel_decomposition_bw(),
        plot_fig_3_1_flowchart_bw(),
        plot_fig_3_2_datasets(datasets),
        _plot_gradient_decomposition_grid(
            datasets["geometris"]["gray"],
            "Dekomposisi Komponen Gradien dan Deteksi Tepi pada Citra Sintetis Geometris",
            "fig_4_1_komponen_gradien_geometris.png",
        ),
        _plot_gradient_decomposition_grid(
            datasets["gedung_sate"]["gray"],
            "Dekomposisi Komponen Gradien dan Deteksi Tepi pada Foto Nyata Gedung Sate",
            "fig_4_2_komponen_gradien_gedung_sate.png",
        ),
        plot_fig_4_3_portrait_and_roi(datasets),
        plot_fig_4_4_convergence_and_isotropy(results),
        plot_fig_4_5_noise_visual(datasets),
        plot_fig_4_6_noise_metrics(results),
        plot_fig_4_7_threshold_sensitivity(datasets, results),
        plot_fig_4_8_performance_and_boundary(results),
        plot_fig_B_1_appendix_portrait(datasets),
    ]
    if "scenario_6_monte_carlo" in results:
        paths.append(plot_fig_4_9_monte_carlo_and_noise_types(results))
    if "scenario_7_roundoff" in results:
        paths.append(plot_fig_4_10_truncation_vs_roundoff(results))
    return paths


if __name__ == "__main__":
    generated = generate_all_figures()
    for p in generated:
        print(f"OK figure -> {p.name}")
