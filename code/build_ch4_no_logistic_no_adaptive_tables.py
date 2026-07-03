"""Build clean tables for the no-logistic/no-adaptive Chapter-4 experiment."""

from __future__ import annotations

import csv
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "figures_chapter4_no_logistic_no_adaptive")
IN_PATH = os.path.join(OUT_DIR, "ch4_GA_fair_all_scenes.csv")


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
        "Algorithm",
        "J",
        "Length (m)",
        "Height std (m)",
        "Turn",
        "Mission time (s)",
        "Runtime (s)",
    ]
    mean_rows = []
    std_rows = []

    for r in source_rows:
        mean_rows.append(
            {
                "Scene": r["scene"],
                "Algorithm": r["algorithm"],
                "J": fmt_mean(r["J_mean"], 4),
                "Length (m)": fmt_mean(r["length_mean"], 1),
                "Height std (m)": fmt_mean(r["height_sd_mean"], 2),
                "Turn": fmt_mean(r["turn_mean"], 4),
                "Mission time (s)": fmt_mean(r["mission_time_mean_s"], 1),
                "Runtime (s)": fmt_mean(r["runtime_mean_s"], 2),
            }
        )
        std_rows.append(
            {
                "Scene": r["scene"],
                "Algorithm": r["algorithm"],
                "J": fmt_mean_std(r["J_mean"], r["J_std"], 4),
                "Length (m)": fmt_mean_std(r["length_mean"], r["length_std"], 1),
                "Height std (m)": fmt_mean_std(
                    r["height_sd_mean"], r["height_sd_std"], 2
                ),
                "Turn": fmt_mean_std(r["turn_mean"], r["turn_std"], 4),
                "Mission time (s)": fmt_mean_std(
                    r["mission_time_mean_s"], r["mission_time_std_s"], 1
                ),
                "Runtime (s)": fmt_mean_std(
                    r["runtime_mean_s"], r["runtime_std_s"], 2
                ),
            }
        )

    mean_path = os.path.join(
        OUT_DIR, "ch4_no_logistic_no_adaptive_table_mean_only.csv"
    )
    std_path = os.path.join(
        OUT_DIR, "ch4_no_logistic_no_adaptive_table_mean_std.csv"
    )
    write_csv(mean_path, fields, mean_rows)
    write_csv(std_path, fields, std_rows)
    print(f"Wrote: {mean_path}")
    print(f"Wrote: {std_path}")


if __name__ == "__main__":
    main()
