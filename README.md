# Multi-UAV Mountain Inspection Experiments

This repository contains the current dissertation-related code and experimental results for terrain-aware hierarchical task allocation and route planning for multi-UAV mountainous inspection.

## Repository Structure

- `code/`
  - Chapter 4 route-planning experiments, GA comparison, IPSO ablation, and figure/table builders.
  - Chapter 5 aligned joint real-terrain experiment and figure builders.
- `results/chapter4_main/`
  - Final Chapter 4 IPSO vs GA vs StdPSO comparison results.
- `results/chapter4_ablation/`
  - Final Chapter 4 IPSO component ablation results.
- `results/chapter4_variant_no_logistic_no_adaptive/`
  - Exploratory variant where logistic initialization and adaptive inertia weight were removed.
- `results/chapter5_final/`
  - Final Chapter 5 real-terrain joint pipeline results.
- `docs/`
  - Current defence presentation draft.

## Main Experimental Settings

### Chapter 4 Route Planning

- Task points: 30 local waypoints
- Algorithms: IPSO, GA, StdPSO
- Population / particles: 40
- Iterations / generations: 90
- Independent trials: 15
- Learning factors: `c1 = c2 = 1.5`
- Inertia weight: decreasing from 0.9 to 0.35
- 2-opt interval: 20 iterations

### Chapter 5 Joint Real-Terrain Validation

- Task points: 180 inspection points per terrain
- Compared pipelines:
  - IK-means + IPSO
  - StdKmeans + IPSO
  - IK-means + StdPSO
  - StdKmeans + StdPSO
- Main metrics:
  - `Jmax`: bottleneck UAV route-planning cost
  - `Jsum`: total fleet route-planning cost
  - `Tmax`: auxiliary estimated mission-time indicator

## Key Result Files

- `results/chapter4_main/ch4_GA_fair_all_scenes.csv`
- `results/chapter4_main/ch4_main_comparison_table_mean_only.csv`
- `results/chapter4_main/ch4_main_comparison_table_mean_std.csv`
- `results/chapter4_ablation/ch4_ablation_all_scenes.csv`
- `results/chapter4_ablation/ch4_ablation_jmean_jstd_table.csv`
- `results/chapter5_final/ch5_real_terrain_final_summary.csv`
- `results/chapter5_final/ch5_ikmeans_ipso_2d_paths_three_terrains_one_row.png`
- `results/chapter5_final/ch5_ikmeans_ipso_3d_paths_three_terrains_one_row.png`

## Notes

The route-quality objective uses route length, altitude stability, turning cost, and topology-related penalties. It does not implement a calibrated physical propulsion-energy model. Estimated mission time is reported as an auxiliary indicator rather than a direct optimisation target.

