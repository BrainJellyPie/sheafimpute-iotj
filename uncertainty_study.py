"""Uncertainty of SheafImpute by processing stage, sample number, variance scale and error shape.

usage: python uncertainty_study.py <dataset> <seed>
Needs the trained models of run_all_sheaf_experiments.py and, for the gap-aware intervals, of GRIN.
Output: results/<dataset>/uncertainty__s<seed>.json
"""
import json, os, sys, time
import numpy as np
import torch
from scipy.special import beta as B
from scipy.stats import norm, t as student, kurtosis
import data
from common import RES, eval_mask, cell_key
from sheafimpute import gmrf_batches, refine_arrays

if "SHEAF_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["SHEAF_THREADS"]))
CK = data.CACHE
LV = (0.5, 0.8, 0.9, 0.95)


def crps_normal(e, s):
    z = e / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_student(e, s, v):
    z = e / s
    k = 2 * np.sqrt(v) / (v - 1) * B(0.5, v - 0.5) / B(0.5, v / 2) ** 2
    return s * (z * (2 * student.cdf(z, v) - 1) + 2 * student.pdf(z, v) * (v + z ** 2) / (v - 1) - k)


def score(e, s, v=None):
    s = np.maximum(s, 1e-6)
    z = np.abs(e / s)
    ppf = norm.ppf if v is None else (lambda q: student.ppf(q, v))
    out = {f"cov{int(a * 100)}": float((z <= ppf(0.5 + a / 2)).mean()) for a in LV}
    out["crps"] = float((crps_normal(e, s) if v is None else crps_student(e, s, v)).mean())
    out["width90"] = float((2 * ppf(0.95) * s).mean())
    return out


def fit_student(z):
    """Degrees of freedom and scale of standardized validation errors by maximum likelihood on a grid."""
    best = None
    for v in np.r_[np.arange(2.2, 10, 0.2), 10, 12, 15, 20, 30, 50, 100]:
        lo, hi = 0.2, 1.5
        g = np.linspace(lo, hi, 131)
        ll = [student.logpdf(z / a, v).mean() - np.log(a) for a in g]
        j = int(np.argmax(ll))
        if best is None or ll[j] > best[0]:
            best = (ll[j], float(v), float(g[j]))
    return best[1], best[2]


def gap_distance(obs):
    """Steps from each entry to the nearest observed entry of the same channel (T if none)."""
    W, T, N, D = obs.shape
    f = np.full((W, T, N, D), T, int); b = f.copy()
    last = np.full((W, N, D), T, int)
    for i in range(T):
        last = np.where(obs[:, i], 0, np.minimum(last + 1, T)); f[:, i] = last
    last = np.full((W, N, D), T, int)
    for i in range(T - 1, -1, -1):
        last = np.where(obs[:, i], 0, np.minimum(last + 1, T)); b[:, i] = last
    return np.minimum(f, b)


def grin_predictor(ds, name, seed):
    sys.path.insert(0, os.environ.get("GRIN_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "third_party", "grin")))
    from lib.nn.models.grin import GRINet
    f = f"{CK}/grin_{name}_{seed}.pt"
    if not os.path.exists(f):
        return None
    hid = 64 if ds.N <= 20 else 32
    m = GRINet(ds.adj.astype(np.float32), d_in=ds.D, d_hidden=hid, d_ff=hid, ff_dropout=0.0, d_emb=8)
    m.load_state_dict(torch.load(f)); m.eval()

    @torch.no_grad()
    def predict(X, obs):
        out = [m(torch.tensor(X[i:i + 32] * obs[i:i + 32]), mask=torch.tensor(obs[i:i + 32])).numpy()
               for i in range(0, len(X), 32)]
        return np.where(obs, X, np.concatenate(out))
    return predict


def main(name, seed):
    ds = data.load(name)
    model, info = torch.load(f"{CK}/gmrf_{name}_level_{seed}.pt", weights_only=False)
    ref, cs = torch.load(f"{CK}/refiner_{name}_{seed}.pt", weights_only=False)
    c = info["scale"]
    bs = 8 if ds.N * ds.T > 10000 else 32

    def stages(X, O, E, S):
        mu, var, _ = gmrf_batches(model, X, O, E, bs=bs, var=True, S=S, seed=seed)
        raw = np.sqrt(np.maximum(var, 1e-10)); sd = np.sqrt(np.maximum(var * c, 1e-10)).astype(np.float32)
        m, sr = refine_arrays(ref, mu, sd, O & ~E)
        return mu, raw, sd, m, sr, sr * cs

    # error shape on validation windows
    vrng = np.random.default_rng(30_000 + seed)
    Ev = data.sample_train_mask(ds, ds.Ova, vrng)
    _, _, _, mv, _, sv = stages(ds.Xva, ds.Ova, Ev, 8)
    zv = ((mv - ds.Xva) / np.maximum(sv, 1e-6))[Ev]
    v, a = fit_student(zv)
    out = dict(dof=v, t_scale=a, kurtosis_val=float(kurtosis(zv)), cells={})

    # GRIN: one spread per channel, or one per channel and distance to the nearest observation
    grin = grin_predictor(ds, name, seed)
    BINS = np.array([1, 2, 3, 5, 9, 17, 33])
    if grin is not None:
        g = np.random.default_rng(10_000 + seed)
        Eg = data.sample_train_mask(ds, ds.Ova, g)
        ov = ds.Ova & ~Eg
        r2 = (grin(ds.Xva, ov) - ds.Xva) ** 2
        kb = np.digitize(gap_distance(ov), BINS)
        ch = (r2 * Eg).sum((0, 1)) / np.maximum(Eg.sum((0, 1)), 1)
        tab = np.zeros((len(BINS) + 1,) + ch.shape)
        for k in range(len(BINS) + 1):
            sel = Eg & (kb == k)
            n = sel.sum((0, 1))
            glob = (r2 * sel).sum() / max(sel.sum(), 1) / max((ch * Eg.sum((0, 1))).sum() / max(Eg.sum(), 1), 1e-9)
            # channel value shrunk toward the network-wide ratio of this distance
            tab[k] = ((r2 * sel).sum((0, 1)) + 20 * glob * ch) / (n + 20)

    for p, r in data.eval_cells(name):
        E = eval_mask(ds, name, p, r, seed)
        res = {}
        for S in ((8,) if seed else (4, 8, 16, 32) if ds.N > 100 else (4, 8, 16, 32, 64)):
            t0 = time.process_time()
            mu, raw, sd, m, sr, sf = stages(ds.Xte, ds.Ote, E, S)
            e1, e2 = (mu - ds.Xte)[E], (m - ds.Xte)[E]
            res[f"S{S}"] = dict(score(e2, sf[E]), gmrf=score(e1, sd[E]), mae=float(np.abs(e2).mean()),
                                cpu=time.process_time() - t0)
            if S == 8:
                res["stage"] = [score(e1, raw[E]), score(e1, sd[E]), score(e2, sr[E]), score(e2, sf[E])]
                res["mult"] = {f"{q:g}": score(e2, q * sf[E]) for q in (0.5, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2)}
                res["student"] = score(e2, a * sf[E], v)
                z = e2 / np.maximum(sf[E], 1e-6)
                res["z"] = dict(rms=float(np.sqrt((z ** 2).mean())), kurt=float(kurtosis(z)),
                                small=float((np.abs(z) < 0.6745).mean()), big=float((np.abs(z) > 3).mean()),
                                share_big=float((z ** 2 * (np.abs(z) > 3)).sum() / (z ** 2).sum()))
                h, ed = np.histogram(np.clip(z, -6, 6), bins=np.linspace(-6, 6, 121))
                res["hist"] = (h / len(z) / 0.1).round(5).tolist()
        if grin is not None:
            obs = ds.Ote & ~E
            eg = (grin(ds.Xte, obs) - ds.Xte)[E]
            s1 = np.broadcast_to(np.sqrt(ch)[None, None], E.shape)[E]
            k = np.digitize(gap_distance(obs), BINS)
            nn, dd = np.meshgrid(np.arange(ds.N), np.arange(ds.D), indexing="ij")
            s2 = np.sqrt(tab[k, nn[None, None], dd[None, None]])[E]
            res["grin"] = dict(channel=score(eg, s1), gap=score(eg, s2), mae=float(np.abs(eg).mean()))
        out["cells"][cell_key(p, r)] = res
        print(name, seed, p, r, json.dumps({k: v for k, v in res.items() if k in ("stage", "student", "grin")}), flush=True)
    json.dump(out, open(f"{RES}/{name}/uncertainty__s{seed}.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
