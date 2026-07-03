"""Combine Chapter-5 real-terrain visualisations into one-row figures."""

from __future__ import annotations

import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures_chapter5_aligned_final")

SCENES = [
    ("Terrain 1", "ch5_real_mountain_terrain7"),
    ("Terrain 2", "ch5_real_mountain_terrain9"),
    ("Terrain 3", "ch5_real_mountain_terrain13"),
]


def build_row(suffix: str, title: str, out_name: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.patch.set_facecolor("white")

    for ax, (label, stem) in zip(axes, SCENES):
        path = os.path.join(OUT_DIR, f"{stem}_ikmeans_ipso_{suffix}.png")
        image = mpimg.imread(path)
        ax.imshow(image)
        ax.set_title(label, fontsize=14, fontweight="bold", pad=8)
        ax.axis("off")

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    plt.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.90, wspace=0.02)

    png_path = os.path.join(OUT_DIR, f"{out_name}.png")
    pdf_path = os.path.join(OUT_DIR, f"{out_name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote: {png_path}")
    print(f"Wrote: {pdf_path}")


def main() -> None:
    build_row(
        suffix="paths",
        title="2D Route Visualisation of IK-means + IPSO on Real Terrains",
        out_name="ch5_ikmeans_ipso_2d_paths_three_terrains_one_row",
    )
    build_row(
        suffix="3d_paths",
        title="3D Route Visualisation of IK-means + IPSO on Real Terrains",
        out_name="ch5_ikmeans_ipso_3d_paths_three_terrains_one_row",
    )


if __name__ == "__main__":
    main()
