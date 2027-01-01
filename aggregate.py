"""Aggregate results/*/*.json -> results/experiment_data.npy + results/summary_tables.txt."""
import json, glob, os, re
import numpy as np
import data
from common import all_cells, cell_key, RES

DATASETS = ["mhealth", "beijing", "pems08", "pemsd7", "opportunity", "london", "kddbj", "pemsbay", "pemsd7l",
            "beijing_t96", "pemsd7_t96"]
MAIN_METHODS = ["LinInterp", "SoftImpute", "GaussCond", "FeatProp", "BRITS", "SAITS", "TimesNet",
                "iTransformer", "ImputeFormer", "GRIN", "Sheaf-GMRF", "SheafImpute"]
ABL_METHODS = ["IdSheaf-GMRF", "Sheaf-GMRF (single-scale)", "IdSheaf-GMRF (two-scale)", "Sheaf-GMRF",
               "SheafImpute", "LinInterp + Refiner", "Sheaf-GMRF (lag 1)", "Sheaf-GMRF (identity temporal)",
               "SheafImpute (graph-mixing refiner)", "IdSheaf-GMRF (two-scale) + Refiner"]
METRICS = ["mae", "rmse", "crps", "cov50", "cov80", "cov90", "cov95", "width90", "nll"]


def load_all():
    out = {}
    for d in DATASETS:
        for f in glob.glob(f"{RES}/{d}/*__s*.json"):
            m = re.match(r"(.*)__s(\d+)\.json", os.path.basename(f))
            meth, seed = m.group(1), int(m.group(2))
            out.setdefault(d, {}).setdefault(meth, {})[seed] = json.load(open(f))
    return out


def summarize(raw):
    S = {}
    for d, meths in raw.items():
        for meth, seeds in meths.items():
            for seed in sorted(seeds):
                r = seeds[seed]
                for ck, cm in r["cells"].items():
                    for k in METRICS:
                        if k in cm:
                            S.setdefault(d, {}).setdefault(meth, {}).setdefault(ck, {}).setdefault(k, []).append(cm[k])
                    if "reliability" in cm:
                        S[d][meth][ck].setdefault("reliability", []).append(cm["reliability"])
                    if "mae_mod" in cm:
                        for mod, v in cm["mae_mod"].items():
                            S[d][meth][ck].setdefault("mae_" + mod, []).append(v)
    # mean/std/n
    agg = {}
    for d in S:
        for meth in S[d]:
            for ck in S[d][meth]:
                for k, v in S[d][meth][ck].items():
                    a = np.array(v, dtype=float)
                    agg.setdefault(d, {}).setdefault(meth, {}).setdefault(ck, {})[k] = dict(
                        mean=a.mean(0).tolist(), std=a.std(0).tolist(), n=len(a), vals=a.tolist())
    return agg


def cache_time(d, seed):
    """Refiner training-cache build time (GMRF posterior means/variances on training windows), from run logs."""
    import re as _re
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", f"main_{d}_{seed}.out")
    if not os.path.exists(f):
        return 0.0
    for line in open(f):
        m = _re.search(r"cache built (\d+)s", line)
        if m:
            return float(m.group(1))
    return 0.0


def meta(raw):
    M = {}
    for d, meths in raw.items():
        for meth, seeds in meths.items():
            tt = [r.get("train_time") + (cache_time(d, sd) if meth == "SheafImpute" else 0.0)
                  for sd, r in seeds.items() if r.get("train_time") is not None]
            it = [r["infer"]["wall"] for r in seeds.values() if r.get("infer")]
            npar = [r.get("n_params") for r in seeds.values() if r.get("n_params") is not None]
            cg = [np.mean(r["cg_iters"]) for r in seeds.values() if r.get("cg_iters")]
            M.setdefault(d, {})[meth] = dict(train_time=float(np.mean(tt)) if tt else None,
                                              infer_time=float(np.mean(it)) if it else None,
                                              n_params=int(np.mean(npar)) if npar else None,
                                              cg_iters=float(np.mean(cg)) if cg else None,
                                              seeds=sorted(seeds))
    return M


def tables(agg, M):
    lines = []
    for d in DATASETS:
        if d not in agg:
            continue
        cells = [cell_key(p, r) for p, r in data.eval_cells(d)]
        cells += [c for c in ("gaps@0",) if any(c in agg[d][m] for m in agg[d])]
        lines.append(f"\n=== {d}  (MAE, standardized units; mean ± std over seeds) ===")
        lines.append(f"{'method':38s}" + "".join(f"{c:>18s}" for c in cells) + f"{'avg':>10s}  seeds")
        best = {c: min(agg[d][m][c]["mae"]["mean"] for m in agg[d] if c in agg[d][m]) for c in cells}
        for meth in MAIN_METHODS + [m for m in ABL_METHODS if m not in MAIN_METHODS]:
            if meth not in agg[d]:
                continue
            row = f"{meth:38s}"
            vals = []
            for c in cells:
                if c in agg[d][meth]:
                    mu, sd = agg[d][meth][c]["mae"]["mean"], agg[d][meth][c]["mae"]["std"]
                    star = "*" if abs(mu - best[c]) < 1e-12 else " "
                    row += f"{mu:9.4f}±{sd:6.4f}{star} "
                    vals.append(mu)
                else:
                    row += f"{'—':>18s}"
            row += f"{np.mean(vals):10.4f}  {M[d][meth]['seeds']}"
            lines.append(row)
        lines.append(f"--- {d} UQ (main cells avg): CRPS / cov90 / width90")
        for meth in MAIN_METHODS + ABL_METHODS:
            if meth not in agg[d]:
                continue
            cr = [agg[d][meth][c]["crps"]["mean"] for c in cells if c in agg[d][meth] and "crps" in agg[d][meth][c]]
            cv = [agg[d][meth][c]["cov90"]["mean"] for c in cells if c in agg[d][meth] and "cov90" in agg[d][meth][c]]
            wd = [agg[d][meth][c]["width90"]["mean"] for c in cells if c in agg[d][meth] and "width90" in agg[d][meth][c]]
            if cr:
                lines.append(f"{meth:38s} CRPS {np.mean(cr):.4f}  cov90 {np.mean(cv):.3f}  width90 {np.mean(wd):.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    raw = load_all()
    agg = summarize(raw)
    M = meta(raw)
    sweeps = {}
    for d in DATASETS:
        f = f"{RES}/{d}/shrink_sweep_s0.json"
        if os.path.exists(f):
            sweeps[d] = json.load(open(f))
    np.save(f"{RES}/experiment_data.npy", dict(agg=agg, meta=M, sweeps=sweeps), allow_pickle=True)
    t = tables(agg, M)
    open(f"{RES}/summary_tables.txt", "w").write(t)
    print(t)
