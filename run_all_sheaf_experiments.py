"""SheafImpute, its GMRF/refiner ablations and the classical baselines for one (dataset, seed).

usage: python run_all_sheaf_experiments.py <dataset> <seed> [--abl | --core | --extra]
  --abl   : all methods plus the seed-0 ablations (lag-1, identity temporal maps, alternative refiner,
            refiner on the identity two-scale GMRF)
  --core  : classical baselines, feature propagation, full GMRF, and refiners (seeds 1 and 2)
  --extra : remaining GMRF ablation variants (seeds 1 and 2)
Outputs: results/<dataset>/<method>__s<seed>.json
"""
import os, sys, time, json, pickle
import numpy as np
import torch
import data, sheafimpute
from common import all_cells, cell_key, eval_mask, metrics, save_result, have_result, RES
from sheafimpute import (VARIANTS, train_gmrf, calibrate_scale, gmrf_batches, build_cache,
                         train_refiner, refine_arrays, var_calibrate_refined)
from baselines_classic import linear_interp, softimpute, GaussCond

if "SHEAF_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["SHEAF_THREADS"]))
name, seed = sys.argv[1], int(sys.argv[2])
ABL = "--abl" in sys.argv
CORE = "--core" in sys.argv      # seeds 1-2: classical + FeatProp + full GMRF + refiners
EXTRA = "--extra" in sys.argv    # remaining GMRF ablation variants only
STEPS, GBS = {"mhealth": (600, 32), "beijing": (600, 32), "pemsd7": (400, 16), "pems08": (400, 16)}[name]
CK = data.CACHE
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG = open(f"{LOG_DIR}/sheaf_{name}_s{seed}.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


ds = data.load(name)
os.makedirs(f"{RES}/{name}", exist_ok=True)
CELLS = all_cells(name)
MAIN = set(data.EVAL_CELLS[name])
EMASKS = {c: eval_mask(ds, name, c[0], c[1], seed) for c in CELLS}
R_TR = {"mhealth": 4, "beijing": 2, "pems08": 2, "pemsd7": 3}[name]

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
            "level_lag1": "Sheaf-GMRF (lag 1)", "level_idtemp": "Sheaf-GMRF (identity temporal)"}


def evaluate(method, fn, extra=None, save_pred=True):
    """fn(E, main) -> (mean, std or None); writes JSON."""
    res = dict(method=method, seed=seed, cells={}, **(extra or {}))
    t_inf = 0
    for (p, r), E in EMASKS.items():
        t1 = time.time()
        mean, std = fn(E, (p, r) in MAIN)
        t_inf += time.time() - t1
        obs = ds.Ote & ~E
        mean = np.where(obs, ds.Xte, mean)
        m = metrics(ds, ds.Xte, mean, E, std=None if std is None else np.where(obs, 0, std))
        res["cells"][cell_key(p, r)] = m
        if save_pred and seed == 0 and (p, r) in [("node", 0.3), ("point", 0.5), ("modality", 0.7)]:
            np.save(f"{RES}/{name}/pred_{method}_{p}{r:g}.npy", mean[:64].astype(np.float32))
            if std is not None:
                np.save(f"{RES}/{name}/std_{method}_{p}{r:g}.npy", std[:64].astype(np.float32))
    res["infer_time"] = t_inf
    save_result(name, method, seed, res)
    s = " ".join(f"{k}:{v['mae']:.4f}" for k, v in res["cells"].items())
    log(f"[{name} s{seed}] {method}: {s}")
    return res


# ------------------------------------------------------------------ classical baselines
if not EXTRA and not have_result(name, "LinInterp", seed):
    evaluate("LinInterp", lambda E, main: (ds.unflat(linear_interp(ds.flat(ds.Xte), ds.flat(ds.Ote & ~E))), None))

if not EXTRA and not have_result(name, "GaussCond", seed):
    gc = GaussCond(ds.flat(ds.Xtr), ds.flat(ds.Otr))
    def _gc(E, main):
        mu, sd = gc.predict(ds.flat(ds.Xte), ds.flat(ds.Ote & ~E), return_std=True)
        return ds.unflat(mu), ds.unflat(sd)
    evaluate("GaussCond", _gc)

if not EXTRA and not have_result(name, "SoftImpute", seed):
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    Xv = ds.flat(ds.Xva); ov = ds.flat(ds.Ova & ~Eva)
    s1 = np.linalg.svd(np.where(ov, Xv, 0).reshape(-1, ds.C), compute_uv=False)[0]
    best = None
    for frac in [0.003, 0.01, 0.03, 0.1, 0.3]:
        z = softimpute(Xv, ov, lam=frac * s1, iters=60)
        e = float(np.abs(ds.unflat(z) - ds.Xva)[Eva].mean())
        if best is None or e < best[0]:
            best = (e, frac)
    log(f"SoftImpute lambda frac {best[1]} (val MAE {best[0]:.4f})")
    def _si(E, main):
        Xt = ds.flat(ds.Xte); ot = ds.flat(ds.Ote & ~E)
        s1 = np.linalg.svd(np.where(ot, Xt, 0).reshape(-1, ds.C), compute_uv=False)[0]
        return ds.unflat(softimpute(Xt, ot, lam=best[1] * s1, iters=100)), None
    evaluate("SoftImpute", _si, extra=dict(lam_frac=best[1]))


# ------------------------------------------------------------------ GMRF family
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
        model, info = train_gmrf(ds, name, variant, seed, steps=STEPS, bs=GBS, log=log, val_every=100)
    info["scale"] = calibrate_scale(ds, model, seed)
    torch.save((model, info), ck)
    return model, info


def run_gmrf(variant):
    mname = GM_NAMES[variant]
    if have_result(name, mname, seed):
        return
    model, info = get_gmrf(variant)
    c = info["scale"]
    iters = []

    def _g(E, main):
        mu, var, it = gmrf_batches(model, ds.Xte, ds.Ote, E, bs=32, var=main, S=8, seed=seed)
        iters.append(float(np.mean(it)))
        return mu, (np.sqrt(np.maximum(var * c, 1e-10)) if main else None)
    r = evaluate(mname, _g, extra=dict(train_time=info["train_time"], n_params=info["n_params"],
                                       hist=info["hist"], shrink=LAM))
    r["cg_iters"] = iters
    save_result(name, mname, seed, r)
    if variant in ("level", "sheaf") and seed == 0:
        P = {k: (v.detach().numpy() if torch.is_tensor(v) else [a.detach().numpy() for a in v])
             for k, v in model.pack().items()}
        with open(f"{RES}/{name}/learned_{variant}_s0.pkl", "wb") as f:
            pickle.dump(dict(P=P, edges=ds.edges, scale=c), f)


for v in (["fp", "level"] if CORE else (["idsheaf", "sheaf", "idlevel"] if EXTRA else
                                         ["fp", "idsheaf", "sheaf", "idlevel", "level"])):
    run_gmrf(v)
if EXTRA:
    log("done", name, seed); sys.exit()
if ABL:
    for v in ["level_lag1", "level_idtemp"]:
        run_gmrf(v)


# ------------------------------------------------------------------ refiners
def refined(tag, base_variant, graph_mix=False, base="gmrf"):
    if have_result(name, tag, seed):
        return
    rng = np.random.default_rng(777 + seed)
    if base == "gmrf":
        model, info = get_gmrf(base_variant)
        c = info["scale"]
        cf = f"{CK}/refcache_{name}_{base_variant}_{seed}.pkl"
        if os.path.exists(cf):
            with open(cf, "rb") as f:
                ctr, cva = pickle.load(f)
        else:
            t0 = time.time()
            ctr = build_cache(ds, model, c, ds.Xtr, ds.Otr, R_TR, rng, seed)
            cva = build_cache(ds, model, c, ds.Xva, ds.Ova, 2, rng, seed + 50)
            log(f"cache built {time.time()-t0:.0f}s")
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
    ref, rinfo = train_refiner(ds, name, ctr, cva, seed, graph_mix=graph_mix, log=log, epochs=40, patience=6)
    cs = var_calibrate_refined(ds, ref, cva)
    del ctr

    def _r(E, main):
        if base == "gmrf":
            mu, var, _ = gmrf_batches(model, ds.Xte, ds.Ote, E, bs=32, var=True, S=8, seed=seed)
            sd = np.sqrt(np.maximum(var * c, 1e-10))
        else:
            mu = ds.unflat(linear_interp(ds.flat(ds.Xte), ds.flat(ds.Ote & ~E))); sd = np.ones_like(mu)
        mean, sdr = refine_arrays(ref, mu, sd.astype(np.float32), (ds.Ote & ~E))
        return mean, sdr * cs
    evaluate(tag, _r, extra=dict(train_time=rinfo["train_time"] + gtime, refiner_time=rinfo["train_time"],
                                 gmrf_time=gtime, n_params=rinfo["n_params"] + gparams, hist=rinfo["hist"],
                                 graph_mix=graph_mix))


refined("SheafImpute", "level", graph_mix=False)
refined("LinInterp + Refiner", None, base="interp")
if ABL:
    if ds.N <= 40:          # graph mixing uses every node of a window in one batch (small networks)
        refined("SheafImpute (graph-mixing refiner)", "level", graph_mix=True)
    refined("IdSheaf-GMRF (two-scale) + Refiner", "idlevel", graph_mix=False)
log("done", name, seed)
