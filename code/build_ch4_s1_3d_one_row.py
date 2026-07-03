"""Build a one-row 3D path comparison figure for Chapter 4 S1."""

from __future__ import annotations

import csv
import os

import matplotlib.pyplot as plt
import numpy as np

import chapter4_aligned_route_planning_experiment as ch4


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures_chapter4_aligned_final")
RAW_PATH = os.path.join(OUT_DIR, "ch4_GA_fair_S1_raw_trials.csv")


def read_raw_rows() -> list[dict[str, str]]:
    with open(RAW_PATH, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def representative_orders(rows: list[dict[str, str]]) -> dict[str, tuple[list[int], float]]:
    selected = {}
    for algo in ("IPSO", "GA", "StdPSO"):
        subset = [r for r in rows if r["algorithm"] == algo]
        j_values = np.asarray([float(r["J"]) for r in subset], dtype=float)
        mean_j = float(j_values.mean())
        rep = subset[int(np.argmin(np.abs(j_values - mean_j)))]
        order = [int(x) for x in rep["order"].split()]
        selected[algo] = (order, mean_j)
    return selected


def main() -> None:
    scene = [s for s in ch4.SINGLE_UAV_SCENES if s["level"] == 1][0]
    terrain = ch4.make_gaussian_terrain(
        n_peaks=scene["n_peaks"],
        h_max=scene["h_max"],
        seed=scene["seed"],
        width_min=scene["width_min"],
        width_max=scene["width_max"],
        smooth_sigma=scene["smooth_sigma"],
        ridge_amp=scene["ridge_amp"],
    )
    pts = ch4.make_single_uav_waypoints(terrain, seed=42)
    depot = ch4.make_depot_center(terrain)
    reps = representative_orders(read_raw_rows())

    fig = plt.figure(figsize=(15.6, 4.8))
    fig.patch.set_facecolor("white")

    g = terrain.shape[0]
    xd = np.linspace(0, ch4.WORLD, g // 2)
    yd = np.linspace(0, ch4.WORLD, g // 2)
    x_grid, y_grid = np.meshgrid(xd, yd)
    z_grid = terrain[::2, ::2].T

    for idx, algo in enumerate(("IPSO", "GA", "StdPSO"), start=1):
        order, mean_j = reps[algo]
        path = ch4.build_path(order, pts, depot, terrain)
        style = ch4.ALGO_STYLES.get(algo, {"color": "#444444"})

        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.set_facecolor("white")
        ax.plot_surface(
            x_grid,
            y_grid,
            z_grid,
            cmap="terrain",
            alpha=0.42,
            linewidth=0,
            antialiased=False,
        )

        px = [p[0] for p in path]
        py = [p[1] for p in path]
        pz = [p[2] for p in path]
        ax.plot(px, py, pz, color=style["color"], lw=1.35, zorder=5)
        ax.scatter(
            [p[0] for p in pts],
            [p[1] for p in pts],
            [p[2] for p in pts],
            c="white",
            s=16,
            edgecolors="#333333",
            linewidths=0.42,
            depthshade=False,
            zorder=6,
        )
        ax.scatter(
            depot[0],
            depot[1],
            depot[2],
            marker="*",
            s=120,
            c="white",
            edgecolors="#111111",
            linewidths=1.0,
            depthshade=False,
            zorder=7,
        )
        if len(px) > 8:
            step = max(4, len(px) // 5)
            for j in range(step, len(px), step):
                dx, dy, dz = px[j] - px[j - 1], py[j] - py[j - 1], pz[j] - pz[j - 1]
                ax.quiver(
                    px[j - 1],
                    py[j - 1],
                    pz[j - 1],
                    dx,
                    dy,
                    dz,
                    length=70.0,
                    normalize=True,
                    color=style["color"],
                    arrow_length_ratio=0.35,
                    linewidth=0.75,
                    alpha=0.95,
                )

        ax.set_title(f"{algo}  (J={mean_j:.4f})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("X (m)", fontsize=8)
        ax.set_ylabel("Y (m)", fontsize=8)
        ax.set_zlabel("Z (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.view_init(elev=30, azim=-58)
        ax.set_xlim(0, ch4.WORLD)
        ax.set_ylim(0, ch4.WORLD)
        ax.set_zlim(0, max(scene["h_max"] + 40, float(np.max(terrain)) + 30))

    fig.suptitle(
        "3D Path Comparison - S1 Gentle Hill (N=30, H_max=200 m)",
        y=0.98,
        fontsize=11,
    )
    plt.subplots_adjust(left=0.02, right=0.99, bottom=0.03, top=0.88, wspace=0.05)

    png_path = os.path.join(OUT_DIR, "ch4_GA_fair_S1_3d_paths_one_row.png")
    pdf_path = os.path.join(OUT_DIR, "ch4_GA_fair_S1_3d_paths_one_row.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote: {png_path}")
    print(f"Wrote: {pdf_path}")


if __name__ == "__main__":
    main()
