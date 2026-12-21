"""How often can a gate PASS a change that did nothing, at a 3-point margin? (numbers for the methods post)

    python scripts/margin_simulation.py

Cases have heterogeneous pass rates (Beta(5.5, 1), mean about 0.85); each case runs 3 times per version; the
change has no effect. The gate PASSes when the lower end of a 90% paired interval (5% one-sided) is above -3 points.
"""

from __future__ import annotations

import numpy as np

from calibragate.stats import raw_delta


def pass_rate(n: int, repeats: int = 3, margin: float = 0.03, sims: int = 3000, seed: int = 1) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    passes, widths = 0, []
    for _ in range(sims):
        p = rng.beta(5.5, 1, n)
        a = rng.binomial(repeats, p) / repeats
        b = rng.binomial(repeats, p) / repeats
        e = raw_delta(a, b, alpha=0.10)
        widths.append(e.hi - e.lo)
        passes += e.lo >= -margin
    return passes / sims, float(np.median(widths))


if __name__ == "__main__":
    print("cases  P(PASS | no change)  median interval width")
    for n in (50, 150, 400, 800):
        p, w = pass_rate(n)
        print(f"{n:5d}  {100 * p:18.0f}%  {100 * w:17.1f} pts")
