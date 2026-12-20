"""Antarmuka baris perintah (CLI) untuk eksperimen dan demo program Topik 09.

Contoh penggunaan:
    python main.py run-all
    python main.py demo --image data/citra_gedung_sate.png --threshold 50 --noise 10
    python main.py demo --image data/citra_geometris_sintetis.png --noise-type salt_pepper --noise 0.02 --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments import run_all_experiments
from src.image_io import (
    add_gaussian_noise,
    add_nyquist_patterned_noise,
    add_salt_pepper_noise,
    load_image_rgb,
    rgb_to_grayscale,
    save_grayscale_image,
)
from src.metrics import compute_edge_density
from src.numerical_diff import SUPPORTED_OPERATORS, detect_edges


def cmd_run_all() -> None:
    """Menjalankan seluruh 7 skenario eksperimen dan membangkitkan semua grafik."""
    from src.visualization import generate_all_figures

    print("[1/2] Menjalankan 7 skenario eksperimen komputasi numerik...")
    results = run_all_experiments()
    print("[2/2] Membangkitkan seluruh diagram dan grafik 300 DPI...")
    paths = generate_all_figures(results)
    print(f"Selesai. {len(paths)} berkas visualisasi tersimpan di outputs/figures/.")


def cmd_demo(
    image_path: str,
    threshold: float,
    noise_level: float,
    noise_type: str,
    pad_mode: str,
    out_dir: str,
    show: bool,
) -> None:
    """Mode demo cepat untuk menguji satu citra masukan dengan ketiga operator."""
    rgb = load_image_rgb(image_path)
    gray = rgb_to_grayscale(rgb)
    if noise_level > 0.0:
        if noise_type == "gaussian":
            gray = add_gaussian_noise(gray, sigma=noise_level, seed=42)
        elif noise_type == "salt_pepper":
            gray = add_salt_pepper_noise(gray, density=noise_level, seed=42)
        elif noise_type == "nyquist":
            gray = add_nyquist_patterned_noise(gray, amplitude=noise_level, axis="vertical")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale_image(gray, target_dir / "masukan_grayscale.png")

    print(
        f"Demo Deteksi Tepi | Citra: {image_path} | T={threshold} | "
        f"noise={noise_type}({noise_level}) | pad={pad_mode}"
    )
    outputs = {}
    for op in SUPPORTED_OPERATORS:
        out = detect_edges(
            gray,
            op,
            threshold=threshold,
            normalize_magnitude=True,
            pad_mode=pad_mode,
        )
        outputs[op] = out
        save_grayscale_image(out.magnitude_display, target_dir / f"magnitudo_{op}.png")
        save_grayscale_image(out.binary_edge, target_dir / f"tepi_{op}.png")
        dens = compute_edge_density(out.binary_edge)
        print(
            f"  - {op.capitalize():8s}: maks M = {out.gradient.magnitude.max():7.2f} | "
            f"edge density = {dens:5.2f}%"
        )
    print(f"Seluruh citra keluaran tersimpan di: {target_dir.resolve()}")

    if show:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.6))
        axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"Masukan ({noise_type}={noise_level})")
        for idx, op in enumerate(SUPPORTED_OPERATORS, start=1):
            axes[idx].imshow(outputs[op].binary_edge, cmap="gray", vmin=0, vmax=255)
            axes[idx].set_title(f"{op.capitalize()} (T={threshold:g})")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        plt.show()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI Deteksi Tepi Citra Digital (Sobel, Prewitt, Roberts) From Scratch"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run-all", help="Jalankan seluruh 7 skenario eksperimen dan bangkitkan semua grafik.")

    demo_p = sub.add_parser("demo", help="Jalankan demo deteksi tepi pada satu citra uji.")
    demo_p.add_argument("--image", required=True, help="Jalur berkas citra masukan.")
    demo_p.add_argument("--threshold", type=float, default=50.0, help="Ambang batas binerisasi T.")
    demo_p.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Level derau (sigma untuk gaussian, kerapatan [0..1] untuk salt_pepper, amplitudo untuk nyquist).",
    )
    demo_p.add_argument(
        "--noise-type",
        choices=("gaussian", "salt_pepper", "nyquist"),
        default="gaussian",
        help="Jenis derau uji (bawaan: gaussian).",
    )
    demo_p.add_argument(
        "--pad-mode",
        choices=("replicate", "zero"),
        default="replicate",
        help="Mode padding 2D (bawaan: replicate).",
    )
    demo_p.add_argument("--out", default="outputs/demo", help="Direktori keluaran demo.")
    demo_p.add_argument(
        "--show",
        action="store_true",
        help="Tampilkan jendela perbandingan visual Matplotlib secara langsung.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run-all":
        cmd_run_all()
    elif args.command == "demo":
        cmd_demo(
            args.image,
            args.threshold,
            args.noise,
            args.noise_type,
            args.pad_mode,
            args.out,
            args.show,
        )


if __name__ == "__main__":
    main()
