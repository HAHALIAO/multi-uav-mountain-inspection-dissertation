"""Final Chapter-4 IPSO ablation experiment.

This script is intentionally separate from
``chapter4_aligned_route_planning_experiment.py`` so that the final GA
comparison results are not overwritten.

It reuses the same terrains, waypoint generation, objective function, swarm
size, iteration budget, and paired seed schedule as the final Chapter-4 main
comparison:

    seed_i = base_seed + 17 * i

Outputs are written to ``figures_chapter4_ablation_final``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

import chapter4_aligned_route_planning_experiment as ch4


OUT_DIR = os.path.join(ch4.BASE_DIR, "figures_chapter4_ablation_final")

ABLATION_VARIANTS = [
    {"name": "IPSO (Full)", "chaos": True, "adaptive_w": True, "two_opt": True},
    {"name": "w/o Chaos Init", "chaos": False, "adaptive_w": True, "two_opt": True},
    {"name": "w/o Adaptive w", "chaos": True, "adaptive_w": False, "two_opt": True},
    {"name": "w/o 2-opt", "chaos": True, "adaptive_w": True, "two_opt": False},
    {"name": "StdPSO (None)", "chaos": False, "adaptive_w": False, "two_opt": False},
]


class ControlledIPSO:
    """IPSO with switchable improvement modules for ablation."""

    def __init__(
        self,
        tasks,
        depot,
        terrain,
        n_par=40,
        k_max=90,
        w_max=0.9,
        w_min=0.35,
        w_fixed=0.729,
        c1=1.5,
        c2=1.5,
        two_opt_interval=20,
        seed=0,
        chaos=True,
        adaptive_w=True,
        two_opt=True,
    ):
        self.tasks = tasks
        self.depot = depot
        self.terrain = terrain
        self.n = len(tasks)
        self.n_par = n_par
        self.k_max = k_max
        self.w_max = w_max
        self.w_min = w_min
        self.w_fixed = w_fixed
        self.c1 = c1
        self.c2 = c2
        self.two_opt_interval = two_opt_interval
        self.chaos = chaos
        self.adaptive_w = adaptive_w
        self.two_opt = two_opt
        self.history = []
        self.rng = np.random.RandomState(seed)

    def _fitness(self, pos):
        order = np.argsort(pos).tolist()
        return ch4.order_to_cost(order, self.tasks, self.depot, self.terrain)

    def _two_opt_order(self, order, max_iter=15):
        best = list(order)
        best_f = ch4.order_to_cost(best, self.tasks, self.depot, self.terrain)
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1
            for i in range(self.n - 1):
                for j in range(i + 2, self.n):
                    cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                    cand_f = ch4.order_to_cost(cand, self.tasks, self.depot, self.terrain)
                    if cand_f < best_f - 1e-8:
                        best = cand
                        best_f = cand_f
                        improved = True
        return best, best_f

    def run(self):
        if self.n == 0:
            return [], 0.0, [], 0.0, []
        t0 = time.time()

        if self.chaos:
            pos = np.zeros((self.n_par, self.n))
            for i in range(self.n_par):
                x = 0.1 + 0.8 * (i / self.n_par)
                for j in range(self.n):
                    x = 3.9 * x * (1 - x)
                    pos[i, j] = np.clip(x, 1e-6, 1 - 1e-6)
        else:
            pos = self.rng.uniform(0, 1, (self.n_par, self.n))

        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi = int(np.argmin(pbf))
        gbp = pbp[gi].copy()
        gbf = float(pbf[gi])

        for k in range(self.k_max):
            if self.adaptive_w:
                w = self.w_max - (self.w_max - self.w_min) * k / self.k_max
            else:
                w = self.w_fixed

            r1 = self.rng.rand(self.n_par, self.n)
            r2 = self.rng.rand(self.n_par, self.n)
            vel = np.clip(
                w * vel + self.c1 * r1 * (pbp - pos) + self.c2 * r2 * (gbp - pos),
                -0.5,
                0.5,
            )
            pos = np.clip(pos + vel, 0, 1)
            fit = np.array([self._fitness(pos[i]) for i in range(self.n_par)])

            improved = fit < pbf
            pbp[improved] = pos[improved].copy()
            pbf[improved] = fit[improved]
            gi2 = int(np.argmin(pbf))
            if pbf[gi2] < gbf:
                gbp = pbp[gi2].copy()
                gbf = float(pbf[gi2])

            if self.two_opt and (k + 1) % self.two_opt_interval == 0:
                cur_order = np.argsort(gbp).tolist()
                refined, refined_f = self._two_opt_order(cur_order)
                if refined_f < gbf:
                    gbf = float(refined_f)
                    gbp = np.zeros(self.n)
                    for rank, idx in enumerate(refined):
                        gbp[idx] = (rank + 1) / (self.n + 1)
                    best_p = int(np.argmin(pbf))
                    pbp[best_p] = gbp.copy()
                    pbf[best_p] = gbf

            self.history.append(gbf)

        order = np.argsort(gbp).tolist()
        path = ch4.build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, [float(v) for v in self.history], time.time() - t0, path


def run_variant(variant, pts, depot, terrain, args, seed):
    algo = ControlledIPSO(
        pts,
        depot,
        terrain,
        n_par=args.particles,
        k_max=args.iterations,
        w_max=args.w_max,
        w_min=args.w_min,
        w_fixed=args.w_fixed,
        c1=args.c1,
        c2=args.c2,
        two_opt_interval=args.two_opt_interval,
        seed=seed,
        chaos=variant["chaos"],
        adaptive_w=variant["adaptive_w"],
        two_opt=variant["two_opt"],
    )
    order, j_value, hist, runtime, path = algo.run()
    length = float(ch4.path_length(path))
    return {
        "variant": variant["name"],
        "seed": int(seed),
        "J": float(j_value),
        "hist": hist,
        "runtime_s": float(runtime),
        "order": order,
        "path": path,
        "path_length_m": length,
        "height_std_m": float(ch4.path_height_std(path)),
        "turn_cost": float(ch4.path_turn_cost(path)),
        "mission_time_s": float(length / ch4.V_CRUISE),
    }


def aggregate_records(records_by_variant):
    aggregated = {}
    full_j = np.asarray([r["J"] for r in records_by_variant["IPSO (Full)"]], dtype=float)
    for name, records in records_by_variant.items():
        j_values = np.asarray([r["J"] for r in records], dtype=float)
        representative = records[int(np.argmin(np.abs(j_values - j_values.mean())))]
        row = dict(representative)
        row["all_J"] = j_values.tolist()
        row["all_hist"] = [r["hist"] for r in records]
        for metric in (
            "J",
            "path_length_m",
            "height_std_m",
            "turn_cost",
            "mission_time_s",
            "runtime_s",
        ):
            values = np.asarray([r[metric] for r in records], dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std())
        row["degradation_vs_full_percent"] = float(
            (row["J_mean"] - full_j.mean()) / max(full_j.mean(), 1e-12) * 100.0
        )
        row["p_vs_full_J"] = (
            1.0 if name == "IPSO (Full)" else ch4.paired_wilcoxon(full_j.tolist(), j_values.tolist())
        )
        aggregated[name] = row
    return aggregated


def export_raw(records_by_variant, scene, path):
    fields = [
        "scene",
        "variant",
        "trial",
        "seed",
        "J",
        "path_length_m",
        "height_std_m",
        "turn_cost",
        "mission_time_s",
        "runtime_s",
        "order",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant in ABLATION_VARIANTS:
            name = variant["name"]
            for trial, rec in enumerate(records_by_variant[name], start=1):
                writer.writerow(
                    {
                        "scene": f"S{scene['level']}",
                        "variant": name,
                        "trial": trial,
                        "seed": rec["seed"],
                        "J": rec["J"],
                        "path_length_m": rec["path_length_m"],
                        "height_std_m": rec["height_std_m"],
                        "turn_cost": rec["turn_cost"],
                        "mission_time_s": rec["mission_time_s"],
                        "runtime_s": rec["runtime_s"],
                        "order": " ".join(map(str, rec["order"])),
                    }
                )


def export_summary(aggregated, scene, path, args):
    fields = [
        "scene",
        "variant",
        "trials",
        "particles",
        "iterations",
        "c1",
        "c2",
        "w_max",
        "w_min",
        "w_fixed",
        "two_opt_interval",
        "J_mean",
        "J_std",
        "path_length_mean",
        "path_length_std",
        "height_std_mean",
        "height_std_std",
        "turn_cost_mean",
        "turn_cost_std",
        "mission_time_mean_s",
        "mission_time_std_s",
        "runtime_mean_s",
        "runtime_std_s",
        "degradation_vs_full_percent",
        "p_vs_full_J",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant in ABLATION_VARIANTS:
            name = variant["name"]
            r = aggregated[name]
            writer.writerow(
                {
                    "scene": f"S{scene['level']}",
                    "variant": name,
                    "trials": args.trials,
                    "particles": args.particles,
                    "iterations": args.iterations,
                    "c1": args.c1,
                    "c2": args.c2,
                    "w_max": args.w_max,
                    "w_min": args.w_min,
                    "w_fixed": args.w_fixed,
                    "two_opt_interval": args.two_opt_interval,
                    "J_mean": r["J_mean"],
                    "J_std": r["J_std"],
                    "path_length_mean": r["path_length_m_mean"],
                    "path_length_std": r["path_length_m_std"],
                    "height_std_mean": r["height_std_m_mean"],
                    "height_std_std": r["height_std_m_std"],
                    "turn_cost_mean": r["turn_cost_mean"],
                    "turn_cost_std": r["turn_cost_std"],
                    "mission_time_mean_s": r["mission_time_s_mean"],
                    "mission_time_std_s": r["mission_time_s_std"],
                    "runtime_mean_s": r["runtime_s_mean"],
                    "runtime_std_s": r["runtime_s_std"],
                    "degradation_vs_full_percent": r["degradation_vs_full_percent"],
                    "p_vs_full_J": r["p_vs_full_J"],
                }
            )


def to_plot_results(aggregated):
    results = []
    for variant in ABLATION_VARIANTS:
        name = variant["name"]
        r = aggregated[name]
        representative_hist = r["hist"]
        results.append(
            {
                "name": name,
                "J": r["J_mean"],
                "J_std": r["J_std"],
                "hist": representative_hist,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Final IPSO ablation experiment for Chapter 4.")
    parser.add_argument("--level", type=int, default=None, help="Run one scene only: 1, 2 or 3.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--particles", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=90)
    parser.add_argument("--c1", type=float, default=1.5)
    parser.add_argument("--c2", type=float, default=1.5)
    parser.add_argument("--w-max", type=float, default=0.9)
    parser.add_argument("--w-min", type=float, default=0.35)
    parser.add_argument("--w-fixed", type=float, default=0.729)
    parser.add_argument("--two-opt-interval", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    scenes = ch4.SINGLE_UAV_SCENES
    if args.level is not None:
        scenes = [s for s in scenes if s["level"] == args.level]

    parameter_record = {
        "seed_schedule": "seed_i = base_seed + 17 * i",
        "base_seed": args.seed,
        "trials": args.trials,
        "particles": args.particles,
        "iterations": args.iterations,
        "c1": args.c1,
        "c2": args.c2,
        "w_max": args.w_max,
        "w_min": args.w_min,
        "w_fixed_for_non_adaptive": args.w_fixed,
        "two_opt_interval": args.two_opt_interval,
        "cruise_speed_m_s": ch4.V_CRUISE,
        "variants": ABLATION_VARIANTS,
    }
    with open(os.path.join(OUT_DIR, "ch4_ablation_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(parameter_record, f, indent=2, ensure_ascii=False)

    combined_rows = []
    print("=" * 72)
    print("Chapter 4 final IPSO ablation")
    print(
        f"particles={args.particles}, iterations={args.iterations}, "
        f"trials={args.trials}, c1=c2={args.c1:g}/{args.c2:g}"
    )
    print(f"Output: {OUT_DIR}")
    print("=" * 72)

    for scene in scenes:
        terrain = ch4.make_gaussian_terrain(
            n_peaks=scene["n_peaks"],
            h_max=scene["h_max"],
            seed=scene["seed"],
            width_min=scene["width_min"],
            width_max=scene["width_max"],
            smooth_sigma=scene["smooth_sigma"],
            ridge_amp=scene["ridge_amp"],
        )
        pts = ch4.make_single_uav_waypoints(terrain, seed=args.seed)
        depot = ch4.make_depot_center(terrain)
        records_by_variant = {v["name"]: [] for v in ABLATION_VARIANTS}

        print(f"\n[S{scene['level']}] {scene['name']} - {len(pts)} waypoints")
        for trial in range(args.trials):
            paired_seed = args.seed + trial * 17
            line = [f"trial {trial + 1:>2}/{args.trials}"]
            for variant in ABLATION_VARIANTS:
                rec = run_variant(variant, pts, depot, terrain, args, paired_seed)
                records_by_variant[variant["name"]].append(rec)
                line.append(f"{variant['name']} J={rec['J']:.4f}")
            print("  " + " | ".join(line))

        aggregated = aggregate_records(records_by_variant)
        prefix = os.path.join(OUT_DIR, f"ch4_ablation_S{scene['level']}")
        export_raw(records_by_variant, scene, f"{prefix}_raw_trials.csv")
        export_summary(aggregated, scene, f"{prefix}_summary.csv", args)
        ch4.plot_ablation(to_plot_results(aggregated), scene, f"{prefix}_plot.png")

        for variant in ABLATION_VARIANTS:
            name = variant["name"]
            r = aggregated[name]
            combined_rows.append(
                {
                    "scene": f"S{scene['level']}",
                    "variant": name,
                    "trials": args.trials,
                    "particles": args.particles,
                    "iterations": args.iterations,
                    "J_mean": r["J_mean"],
                    "J_std": r["J_std"],
                    "path_length_mean": r["path_length_m_mean"],
                    "path_length_std": r["path_length_m_std"],
                    "height_std_mean": r["height_std_m_mean"],
                    "height_std_std": r["height_std_m_std"],
                    "turn_cost_mean": r["turn_cost_mean"],
                    "turn_cost_std": r["turn_cost_std"],
                    "mission_time_mean_s": r["mission_time_s_mean"],
                    "mission_time_std_s": r["mission_time_s_std"],
                    "runtime_mean_s": r["runtime_s_mean"],
                    "runtime_std_s": r["runtime_s_std"],
                    "degradation_vs_full_percent": r["degradation_vs_full_percent"],
                    "p_vs_full_J": r["p_vs_full_J"],
                }
            )
            print(
                f"  {name:<18} J={r['J_mean']:.4f} +/- {r['J_std']:.4f}; "
                f"degradation={r['degradation_vs_full_percent']:.1f}%; "
                f"runtime={r['runtime_s_mean']:.2f}s"
            )

    combined_path = os.path.join(OUT_DIR, "ch4_ablation_all_scenes.csv")
    if combined_rows:
        with open(combined_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(combined_rows)
    print(f"\nSaved final ablation outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
