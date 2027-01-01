"""SheafImpute, its GMRF/refiner ablations and the classical baselines for one (dataset, seed).

usage: python run_all_sheaf_experiments.py <dataset> <seed> [--abl | --core | --extra | --classic | --short | --types]
  --abl   : all methods plus the seed-0 ablations (lag-1, identity temporal maps, alternative refiner,
            refiner on the identity two-scale GMRF)
  --core  : classical baselines, feature propagation, full GMRF, and SheafImpute
  --extra : remaining GMRF ablation variants
  --classic : interpolation, low-rank completion and the Gaussian conditional model only
  --short : Sheaf-GMRF and SheafImpute in the main settings (seeds 1 and 2)
  --types : GMRF variants with and without maps across channel types, single and two scale
Outputs: results/<dataset>/<method>__s<seed>.json
"""
import json, os, pickle, sys
import numpy as np
import torch
import data, sheafimpute
from common import BASE, Meter, metrics, save_result, have_result, test_sets, RES
from sheafimpute import (VARIANTS, train_gmrf, calibrate_scale, gmrf_batches, build_cache,
                         train_refiner, refine_arrays, var_calibrate_refined)
from baselines_classic import linear_interp, softimpute, GaussCond

if "SHEAF_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["SHEAF_THREADS"]))
name, seed = sys.argv[1], int(sys.argv[2])
ABL = "--abl" in sys.argv
CORE = "--core" in sys.argv      # seeds 1-2: classical + FeatProp + full GMRF + refiners
EXTRA = "--extra" in sys.argv    # remaining GMRF ablation variants only
TYPES = "--types" in sys.argv    # maps across channel types x number of scales
SHORT = "--short" in sys.argv    # two-scale GMRF and SheafImpute in the main settings only (further seeds)
family = name.partition("_t")[0]
STEPS, GBS = {"mhealth": (600, 32), "beijing": (600, 32), "pemsd7": (400, 16), "pems08": (400, 16),
              "opportunity": (600, 32), "london": (600, 32), "kddbj": (600, 32), "pemsbay": (400, 16),
              "pemsd7l": (400, 8)}[family]
if name != family:
    STEPS, GBS = 400, 8
CK = data.CACHE
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG = open(f"{LOG_DIR}/sheaf_{name}_s{seed}.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


ds = data.load(name)
os.makedirs(f"{RES}/{name}", exist_ok=True)
SETS = list(test_sets(ds, name, seed))
if SHORT:
    SETS = [q for q in SETS if (q[-1] or q[0] == "point@0.2") and not q[0].startswith("roll")]
R_TR = {"mhealth": 4, "beijing": 2, "pems08": 2, "pemsd7": 3}.get(family, 2)

# shrinkage strength selected on validation by run_shrink_sweep.py (seed 0)
sw = f"{RES}/{name}/shrink_sweep_s0.json"
if os.path.exists(sw):
    S = json.load(open(sw))
    LAM = float(min(S, key=lambda k: S[k]["best_val"]))
else:
    LAM = 0.0
sheafimpute.SHRINK[name] = LAM
log(f"== {name} seed {seed}: shrink lambda = {LAM:g}")

VARIANTS.update({
    "level_lag1": dict(kw=dict(lags=(1,), learn_maps=True, learn_tmaps=True), shrink=None, train=True, level=True),
    "level_idtemp": dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=False), shrink=None, train=True, level=True),
})
GM_NAMES = {"fp": "FeatProp", "idsheaf": "IdSheaf-GMRF", "sheaf": "Sheaf-GMRF (single-scale)",
            "idlevel": "IdSheaf-GMRF (two-scale)", "level": "Sheaf-GMRF",
            "level_lag1": "Sheaf-GMRF (lag 1)", "level_idtemp": "Sheaf-GMRF (identity temporal)",
            "sheaf_same": "Sheaf-GMRF (single-scale, same type)", "level_same": "Sheaf-GMRF (same type)"}


def evaluate(method, fn, extra=None):
    """fn(X, O, E, main) -> (mean, std or None); writes JSON."""
    res = dict(method=method, seed=seed, cells={}, **(extra or {}))
    use = dict(cpu=0.0, wall=0.0, mb=0.0, windows=0)
    for key, p, r, X, O, E, main in SETS:
        with Meter() as mt:
            mean, std = fn(X, O, E, main)
        if main:
            use["cpu"] += mt.cpu; use["wall"] += mt.wall; use["mb"] = max(use["mb"], mt.mb); use["windows"] += len(X)
        obs = O & ~E
        mean = np.where(obs, X, mean)
        res["cells"][key] = metrics(ds, X, mean, E, std=None if std is None else np.where(obs, 0, std), obs=obs)
    res["infer"] = use
    save_result(name, method, seed, res)
    log(f"[{name} s{seed}] {method}: " + " ".join(f"{k}:{v['mae']:.4f}" for k, v in res["cells"].items()))
    return res


CLASSIC = not (EXTRA or TYPES or SHORT)
# ------------------------------------------------------------------ classical baselines
if CLASSIC and not have_result(name, "LinInterp", seed):
    evaluate("LinInterp", lambda X, O, E, main: (ds.unflat(linear_interp(ds.flat(X), ds.flat(O & ~E))), None))

if CLASSIC and not have_result(name, "GaussCond", seed):
    with Meter() as mt:
        gc = GaussCond(ds.flat(ds.Xtr), ds.flat(ds.Otr))
    def _gc(X, O, E, main):
        mu, sd = gc.predict(ds.flat(X), ds.flat(O & ~E), return_std=True)
        return ds.unflat(mu), ds.unflat(sd)
    evaluate("GaussCond", _gc, extra=dict(fit=mt.dict()))

# Test windows that share time steps are completed in separate groups of disjoint windows; in one matrix,
# a value hidden in one window would be visible in its neighbours.
OVER = {"london": (4, 4), "kddbj": (4, 4), "pemsbay": (2, 4), "pemsd7l": (2, 4)}.get(name, (1, 1))
if name != family:
    OVER = (4, 8)


def soft(X, O, frac, groups, iters):
    Xf, of = ds.flat(X), ds.flat(O)
    out = np.zeros_like(Xf)
    for g in range(groups):
        x, o = Xf[g::groups], of[g::groups]
        s1 = np.linalg.svd(np.where(o, x, 0).reshape(-1, ds.C), compute_uv=False)[0]
        out[g::groups] = softimpute(x, o, lam=frac * s1, iters=iters)
    return ds.unflat(out)


if CLASSIC and not have_result(name, "SoftImpute", seed):
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    best = None
    for frac in [0.003, 0.01, 0.03, 0.1, 0.3]:
        z = soft(ds.Xva, ds.Ova & ~Eva, frac, OVER[0], 60)
        e = float(np.abs(z - ds.Xva)[Eva].mean())
        if best is None or e < best[0]:
            best = (e, frac)
    log(f"SoftImpute lambda frac {best[1]} (val MAE {best[0]:.4f})")

    def _si(X, O, E, main):
        return soft(X, O & ~E, best[1], 4 if X is ds.Xro else OVER[1], 100), None
    evaluate("SoftImpute", _si, extra=dict(lam_frac=best[1]))


if "--classic" in sys.argv:
    sys.exit()

# ------------------------------------------------------------------ GMRF family
BS = 8 if ds.N * ds.T > 10000 else 32          # windows solved together


def with_var(variant):
    if TYPES and variant != "level":        # accuracy only
        return False
    return variant != "fp"


def get_gmrf(variant):
    ck = f"{CK}/gmrf_{name}_{variant}_{seed}.pt"
    if os.path.exists(ck):
        return torch.load(ck, weights_only=False)
    sw_ck = f"{CK}/sweep_{name}_{LAM:g}_s{seed}.pt"
    if variant == "level" and os.path.exists(sw_ck):        # identical config already trained by the sweep
        log(f"== reuse sweep checkpoint {sw_ck}")
        model, info = torch.load(sw_ck, weights_only=False)
    else:
        log(f"== train {variant}")
        with Meter() as mt:
            model, info = train_gmrf(ds, name, variant, seed, steps=STEPS, bs=GBS, log=log, val_every=100)
        info["fit"] = mt.dict()
    info["scale"] = calibrate_scale(ds, model, seed) if with_var(variant) else np.ones_like(ds.valid, np.float32)
    torch.save((model, info), ck)
    return model, info


def run_gmrf(variant):
    mname = GM_NAMES[variant]
    if have_result(name, mname, seed):
        return
    model, info = get_gmrf(variant)
    c = info["scale"]
    iters = []

    def _g(X, O, E, main):
        v = main and with_var(variant)
        mu, var, it = gmrf_batches(model, X, O, E, bs=BS, var=v, S=8, seed=seed)
        iters.append(float(np.mean(it)))
        return mu, (np.sqrt(np.maximum(var * c, 1e-10)) if v else None)
    r = evaluate(mname, _g, extra=dict(train_time=info["train_time"], n_params=info["n_params"],
                                       hist=info["hist"], shrink=LAM, fit=info.get("fit")))
    r["cg_iters"] = iters
    save_result(name, mname, seed, r)
    if variant in ("level", "sheaf") and seed == 0:
        P = {k: (v.detach().numpy() if torch.is_tensor(v) else [a.detach().numpy() for a in v])
             for k, v in model.pack().items()}
        with open(f"{RES}/{name}/learned_{variant}_s0.pkl", "wb") as f:
            pickle.dump(dict(P=P, edges=ds.edges, scale=c), f)


for v in (["level"] if SHORT else ["fp", "level"] if CORE else ["idsheaf", "sheaf", "idlevel"] if EXTRA else
          ["sheaf_same", "sheaf", "level_same", "level"] if TYPES else ["fp", "idsheaf", "sheaf", "idlevel", "level"]):
    if ds.K == 1 and v.endswith("_same"):       # one channel type: identical to the full maps
        continue
    run_gmrf(v)
if EXTRA or TYPES:
    log("done", name, seed); sys.exit()
if ABL:
    for v in ["level_lag1", "level_idtemp"]:
        run_gmrf(v)


# ------------------------------------------------------------------ refiners
def refined(tag, base_variant, graph_mix=False, base="gmrf"):
    if have_result(name, tag, seed):
        return
    rng = np.random.default_rng(777 + seed)
    done = f"{CK}/refiner_{name}_{seed}.pt"
    if tag == "SheafImpute" and os.path.exists(done):       # trained before: score again
        model, info = get_gmrf(base_variant)
        ref, cs = torch.load(done, weights_only=False)

        def _again(X, O, E, main):
            mu, var, _ = gmrf_batches(model, X, O, E, bs=BS, var=True, S=8, seed=seed)
            mean, sdr = refine_arrays(ref, mu, np.sqrt(np.maximum(var * info["scale"], 1e-10)).astype(np.float32), O & ~E)
            return mean, sdr * cs
        n = info["n_params"] + int(sum(p.numel() for p in ref.parameters()))
        return evaluate(tag, _again, extra=dict(n_params=n))
    if base == "gmrf":
        model, info = get_gmrf(base_variant)
        c = info["scale"]
        cf = f"{CK}/refcache_{name}_{base_variant}_{seed}.pkl"
        if os.path.exists(cf):
            with open(cf, "rb") as f:
                ctr, cva = pickle.load(f)
        else:
            with Meter() as mt:
                ctr = build_cache(ds, model, c, ds.Xtr, ds.Otr, R_TR, rng, seed)
                cva = build_cache(ds, model, c, ds.Xva, ds.Ova, 2, rng, seed + 50)
            log(f"cache built {mt.wall:.0f}s")
            info["prep"] = mt.dict()
            torch.save((model, info), f"{CK}/gmrf_{name}_{base_variant}_{seed}.pt")
            with open(cf, "wb") as f:
                pickle.dump((ctr, cva), f, protocol=4)
        gtime, gparams = info["train_time"], info["n_params"]
    else:
        def mk(Xs, Os, R):
            out = dict(mu=[], sd=[], obs=[], E=[], X=[])
            for _ in range(R):
                E = data.sample_train_mask(ds, Os, rng)
                o = Os & ~E
                out["mu"].append(ds.unflat(linear_interp(ds.flat(Xs), ds.flat(o))))
                out["sd"].append(np.ones_like(Xs)); out["obs"].append(o); out["E"].append(E); out["X"].append(Xs)
            return {k: np.concatenate(v).astype(np.float32 if k in ("mu", "sd", "X") else bool) for k, v in out.items()}
        ctr, cva = mk(ds.Xtr, ds.Otr, R_TR), mk(ds.Xva, ds.Ova, 2)
        gtime, gparams = 0.0, 0
    with Meter() as mt:
        ref, rinfo = train_refiner(ds, name, ctr, cva, seed, graph_mix=graph_mix, log=log, epochs=40, patience=6)
    cs = var_calibrate_refined(ds, ref, cva)
    del ctr
    if tag == "SheafImpute":
        torch.save((ref, cs), f"{CK}/refiner_{name}_{seed}.pt")
        os.remove(cf)

    def _r(X, O, E, main):
        if base == "gmrf":
            mu, var, _ = gmrf_batches(model, X, O, E, bs=BS, var=True, S=8, seed=seed)
            sd = np.sqrt(np.maximum(var * c, 1e-10))
        else:
            mu = ds.unflat(linear_interp(ds.flat(X), ds.flat(O & ~E))); sd = np.ones_like(mu)
        mean, sdr = refine_arrays(ref, mu, sd.astype(np.float32), (O & ~E))
        return mean, sdr * cs
    fit = dict(gmrf=info.get("fit"), prep=info.get("prep"), refiner=mt.dict()) if base == "gmrf" else mt.dict()
    evaluate(tag, _r, extra=dict(fit=fit, train_time=rinfo["train_time"] + gtime, refiner_time=rinfo["train_time"],
                                 gmrf_time=gtime, n_params=rinfo["n_params"] + gparams, hist=rinfo["hist"],
                                 graph_mix=graph_mix))


refined("SheafImpute", "level", graph_mix=False)
if not (CORE or SHORT):
    refined("LinInterp + Refiner", None, base="interp")
if ABL:
    if ds.N <= 40:          # graph mixing uses every node of a window in one batch (small networks)
        refined("SheafImpute (graph-mixing refiner)", "level", graph_mix=True)
    refined("IdSheaf-GMRF (two-scale) + Refiner", "idlevel", graph_mix=False)
log("done", name, seed)
