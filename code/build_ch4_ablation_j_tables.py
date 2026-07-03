"""Build compact Chapter-4 ablation tables focused on J mean and J std."""

from __future__ import annotations

import csv
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures_chapter4_ablation_final")
IN_PATH = os.path.join(OUT_DIR, "ch4_ablation_all_scenes.csv")


def read_rows(path: str) -> list[dict[str, str]]:
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict[str, str]], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: str, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    source_rows = read_rows(IN_PATH)

    fields = [
        "Scene",
        "Variant",
        "J mean",
        "J std",
        "J mean ± std",
        "Degradation vs Full (%)",
    ]

    rows = []
    for r in source_rows:
        j_mean = fmt(r["J_mean"])
        j_std = fmt(r["J_std"])
        rows.append(
            {
                "Scene": r["scene"],
                "Variant": r["variant"],
                "J mean": j_mean,
                "J std": j_std,
                "J mean ± std": f"{j_mean} ± {j_std}",
                "Degradation vs Full (%)": fmt(
                    r["degradation_vs_full_percent"], digits=1
                ),
            }
        )

    compact_path = os.path.join(OUT_DIR, "ch4_ablation_jmean_jstd_table.csv")
    write_csv(compact_path, rows, fields)
    print(f"Wrote: {compact_path}")


if __name__ == "__main__":
    main()
