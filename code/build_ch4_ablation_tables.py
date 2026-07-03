"""Build clean Chapter-4 ablation tables for PPT and thesis."""

from __future__ import annotations

import csv
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_PATH = os.path.join(
    BASE_DIR,
    "figures_chapter4_ablation_final",
    "ch4_ablation_all_scenes.csv",
)
OUT_DIR = os.path.join(BASE_DIR, "figures_chapter4_ablation_final")


def read_rows(path: str) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt_mean(value: str, digits: int) -> str:
    return f"{float(value):.{digits}f}"


def fmt_mean_std(mean: str, std: str, digits: int) -> str:
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def write_csv(path: str, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    source_rows = read_rows(IN_PATH)

    fields = [
        "Scene",
        "Variant",
        "J",
        "Length (m)",
        "Height std (m)",
        "Turn",
        "Runtime (s)",
        "Degradation (%)",
    ]
    mean_rows = []
    std_rows = []

    for r in source_rows:
        mean_rows.append(
            {
                "Scene": r["scene"],
                "Variant": r["variant"],
                "J": fmt_mean(r["J_mean"], 4),
                "Length (m)": fmt_mean(r["path_length_mean"], 1),
                "Height std (m)": fmt_mean(r["height_std_mean"], 2),
                "Turn": fmt_mean(r["turn_cost_mean"], 4),
                "Runtime (s)": fmt_mean(r["runtime_mean_s"], 2),
                "Degradation (%)": fmt_mean(r["degradation_vs_full_percent"], 1),
            }
        )
        std_rows.append(
            {
                "Scene": r["scene"],
                "Variant": r["variant"],
                "J": fmt_mean_std(r["J_mean"], r["J_std"], 4),
                "Length (m)": fmt_mean_std(
                    r["path_length_mean"], r["path_length_std"], 1
                ),
                "Height std (m)": fmt_mean_std(
                    r["height_std_mean"], r["height_std_std"], 2
                ),
                "Turn": fmt_mean_std(r["turn_cost_mean"], r["turn_cost_std"], 4),
                "Runtime (s)": fmt_mean_std(
                    r["runtime_mean_s"], r["runtime_std_s"], 2
                ),
                "Degradation (%)": fmt_mean(r["degradation_vs_full_percent"], 1),
            }
        )

    mean_path = os.path.join(OUT_DIR, "ch4_ablation_table_mean_only.csv")
    std_path = os.path.join(OUT_DIR, "ch4_ablation_table_mean_std.csv")
    write_csv(mean_path, fields, mean_rows)
    write_csv(std_path, fields, std_rows)

    print(f"Wrote: {mean_path}")
    print(f"Wrote: {std_path}")


if __name__ == "__main__":
    main()
