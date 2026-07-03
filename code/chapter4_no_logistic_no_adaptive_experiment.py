"""Chapter 4 fair comparison with IPSO using random init + fixed inertia + 2-opt.

This script keeps the same experimental pipeline as
chapter4_aligned_route_planning_experiment.py, but removes two IPSO components:

- Logistic/chaotic initialization
- Adaptive inertia weight

The remaining IPSO improvement is random-key encoding with periodic 2-opt
route refinement. Results are written to a separate folder so earlier outputs
are not overwritten.
"""

from __future__ import annotations

import os
import time

import numpy as np

import chapter4_aligned_route_planning_experiment as base


base.OUT_DIR = os.path.join(
    base.BASE_DIR,
    "figures_chapter4_no_logistic_no_adaptive",
)


class IPSO_NoLogisticNoAdaptive(base.IPSO):
    """IPSO variant with random initialization, fixed inertia, and 2-opt."""

    def __init__(self, *args, w=0.729, **kwargs):
        super().__init__(*args, **kwargs)
        self.w = w

    def run(self):
        if self.n == 0:
            return [], 0.0, [], 0.0, []
        t0 = time.time()

        # Random-key initialization: each particle is a continuous vector in
        # [0, 1]^n, and argsort(pos) gives the waypoint visiting order.
        pos = self.rng.rand(self.n_par, self.n)
        vel = self.rng.uniform(-0.1, 0.1, pos.shape)

        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi = pbf.argmin()
        gbp = pbp[gi].copy()
        gbf = pbf[gi]

        for k in range(self.k_max):
            r1 = self.rng.rand(self.n_par, self.n)
            r2 = self.rng.rand(self.n_par, self.n)
            vel = np.clip(
                self.w * vel
                + self.c1 * r1 * (pbp - pos)
                + self.c2 * r2 * (gbp - pos),
                -0.5,
                0.5,
            )
            pos = np.clip(pos + vel, 0, 1)
            fit = np.array([self._fitness(pos[i]) for i in range(self.n_par)])

            imp = fit < pbf
            pbp[imp] = pos[imp].copy()
            pbf[imp] = fit[imp]
            gi2 = pbf.argmin()
            if pbf[gi2] < gbf:
                gbp = pbp[gi2].copy()
                gbf = pbf[gi2]

            # Keep the route-topology repair step, which is now the only
            # additional search mechanism beyond standard PSO.
            if (k + 1) % self.two_opt_interval == 0:
                cur_order = np.argsort(gbp).tolist()
                refined, refined_f = self._two_opt_order(cur_order)
                if refined_f < gbf:
                    gbf = refined_f
                    gbp = np.zeros(self.n)
                    for rank, idx in enumerate(refined):
                        gbp[idx] = (rank + 1) / (self.n + 1)
                    best_p = pbf.argmin()
                    pbp[best_p] = gbp.copy()
                    pbf[best_p] = gbf

            self.history.append(float(gbf))

        order = np.argsort(gbp).tolist()
        path = base.build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, self.history, time.time() - t0, path


base.IPSO = IPSO_NoLogisticNoAdaptive


if __name__ == "__main__":
    base.fair_main()
