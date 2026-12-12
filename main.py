"""Antarmuka baris perintah (CLI) untuk eksperimen dan demo program Topik 09.

Contoh penggunaan:
    python main.py run-all
    python main.py demo --image data/citra_gedung_sate.png --threshold 50 --noise 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments import run_all_experiments
from src.image_io import add_gaussian_noise, load_image_rgb, rgb_to_grayscale, save_grayscale_image
from src.metrics import compute_edge_density
from src.numerical_diff import SUPPORTED_OPERATORS, detect_edges
from src.visualization import generate_all_figures


def cmd_run_all() -> None:
    """Menjalankan seluruh 5 skenario eksperimen dan membangkitkan semua grafik."""
    print("[1/2] Menjalankan 5 skenario eksperimen komputasi numerik...")
    results = run_all_experiments()
    print("[2/2] Membangkitkan seluruh diagram dan grafik 300 DPI...")
    paths = generate_all_figures(results)
    print(f"Selesai. {len(paths)} berkas visualisasi tersimpan di outputs/figures/.")


def cmd_demo(image_path: str, threshold: float, noise_sigma: float, out_dir: str) -> None:
    """Mode demo cepat untuk menguji satu citra masukan dengan ketiga operator."""
    rgb = load_image_rgb(image_path)
    gray = rgb_to_grayscale(rgb)
    if noise_sigma > 0.0:
        gray = add_gaussian_noise(gray, sigma=noise_sigma, seed=42)

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    save_grayscale_image(gray, target_dir / "masukan_grayscale.png")

    print(f"Demo Deteksi Tepi | Citra: {image_path} | T={threshold} | sigma={noise_sigma}")
    for op in SUPPORTED_OPERATORS:
        out = detect_edges(gray, op, threshold=threshold, normalize_magnitude=True)
        save_grayscale_image(out.magnitude_display, target_dir / f"magnitudo_{op}.png")
        save_grayscale_image(out.binary_edge, target_dir / f"tepi_{op}.png")
        dens = compute_edge_density(out.binary_edge)
        print(
            f"  - {op.capitalize():8s}: maks M = {out.gradient.magnitude.max():7.2f} | "
            f"edge density = {dens:5.2f}%"
        )
    print(f"Seluruh citra keluaran tersimpan di: {target_dir.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI Deteksi Tepi Citra Digital (Sobel, Prewitt, Roberts) From Scratch"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run-all", help="Jalankan seluruh eksperimen dan bangkitkan semua grafik.")

    demo_p = sub.add_parser("demo", help="Jalankan demo deteksi tepi pada satu citra uji.")
    demo_p.add_argument("--image", required=True, help="Jalur berkas citra masukan.")
    demo_p.add_argument("--threshold", type=float, default=50.0, help="Ambang batas binerisasi T.")
    demo_p.add_argument("--noise", type=float, default=0.0, help="Simpangan baku derau Gaussian.")
    demo_p.add_argument("--out", default="outputs/demo", help="Direktori keluaran demo.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run-all":
        cmd_run_all()
    elif args.command == "demo":
        cmd_demo(args.image, args.threshold, args.noise, args.out)


if __name__ == "__main__":
    main()
