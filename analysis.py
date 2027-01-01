"""Confidence intervals of the improvement and contributions of sensor types and long gaps.

usage: python analysis.py            (after the experiments; reads results/, seed 0)
"""
import json, os
import numpy as np
from common import RES

BASELINES = ["LinInterp", "SoftImpute", "GaussCond", "FeatProp", "BRITS", "SAITS", "GRIN"]
# consecutive test windows per block: one week on Beijing-AQ and one day on the traffic networks
BLOCK = {"beijing": 28, "pems08": 48, "pemsd7": 48}


def load(d, m, s=0):
    f = f"{RES}/{d}/{m}__s{s}.json"
    return json.load(open(f))["cells"] if os.path.exists(f) else {}


def interval(d, cell, block, B=4000, seed=0):
    """Reduction of the MAE relative to the best baseline (%), with a block bootstrap over test windows."""
    ours = load(d, "SheafImpute")[cell]
    base = {m: load(d, m)[cell] for m in BASELINES if cell in load(d, m)}
    best = min(base, key=lambda m: base[m]["mae"])
    a, b = np.array(ours["w_ae"]), np.array(base[best]["w_ae"])
    W = len(a)
    rng = np.random.default_rng(seed)
    start = rng.integers(0, W - block + 1, size=(B, int(np.ceil(W / block))))
    ix = (start[:, :, None] + np.arange(block)).reshape(B, -1)[:, :W]
    r = 100 * (1 - a[ix].sum(1) / b[ix].sum(1))
    return 100 * (1 - a.sum() / b.sum()), *np.percentile(r, [2.5, 97.5]), best


def contributions(d, cells):
    """Gains of the maps across channel types and of the window level, averaged over the two orders of adding them."""
    g = lambda m: np.mean([load(d, m)[c]["mae"] for c in cells])
    ref = g("Sheaf-GMRF (single-scale, same type)")
    t, l, both = (100 * (1 - g(m) / ref) for m in ("Sheaf-GMRF (single-scale)", "Sheaf-GMRF (same type)", "Sheaf-GMRF"))
    return (t + both - l) / 2, (l + both - t) / 2, both


if __name__ == "__main__":
    print("Overlapping test windows: reduction of the MAE relative to the best baseline (95% interval)")
    for d, b in BLOCK.items():
        for c in load(d, "SheafImpute"):
            if c.startswith("roll|") and "gaps" not in c:
                m, lo, hi, best = interval(d, c, b)
                print(f"  {d:8s} {c[5:]:14s} {m:5.1f} [{lo:.1f}, {hi:.1f}]  {best}")
    print("Contributions of sensor types and of the window level (%)")
    for d in ("mhealth", "opportunity", "london", "beijing", "pems08"):
        for cells in (["point@0.5", "point@0.8"], ["node@0.3"], ["modality@0.7"]):
            if load(d, "Sheaf-GMRF (same type)"):
                t, l, both = contributions(d, cells)
                print(f"  {d:12s} {'+'.join(cells):20s} types {t:5.1f}  long gaps {l:5.1f}  both {both:5.1f}")
