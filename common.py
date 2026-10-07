"""Shared evaluation helpers."""
import json, os, time, zlib
import numpy as np
from scipy.stats import norm
import data

RES = os.environ.get("SHEAF_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
os.makedirs(RES, exist_ok=True)


def all_cells(name):
    cells = list(data.EVAL_CELLS[name])
    for p, rates in data.SWEEP.items():
        for r in rates:
            if (p, r) not in cells:
                cells.append((p, r))
    return cells


def cell_key(p, r):
    return f"{p}@{r:g}"


def eval_mask(ds, name, p, r, seed):
    s = (seed * 1000003 + zlib.crc32(f"{name}|{p}|{r:g}".encode())) % (2 ** 31)
    return data.make_eval_mask(ds, ds.Ote, p, r, s)


def metrics(ds, X, mean, E, std=None, samples=None):
    """All tensors (W,T,N,D) numpy; E boolean scored entries."""
    e = E.astype(bool)
    err = (mean - X)[e]
    out = dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
               n=int(e.sum()))
    # per-modality MAE
    mod = np.broadcast_to(ds.mod_of[None, None], E.shape)[e]
    out["mae_mod"] = {ds.modality_names[k]: float(np.abs(err[mod == k]).mean())
                      for k in range(ds.M) if (mod == k).any()}
    if std is not None:
        s = np.maximum(std[e], 1e-6)
        z = err / s
        crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        out["crps"] = float(crps.mean())
        for lvl in (0.5, 0.8, 0.9, 0.95):
            q = norm.ppf(0.5 + lvl / 2)
            out[f"cov{int(lvl * 100)}"] = float((np.abs(z) <= q).mean())
        out["width90"] = float((2 * norm.ppf(0.95) * s).mean())
        out["nll"] = float((0.5 * np.log(2 * np.pi * s ** 2) + 0.5 * z ** 2).mean())
        # reliability curve (central intervals)
        lv = np.linspace(0.05, 0.95, 19)
        out["reliability"] = [float((np.abs(z) <= norm.ppf(0.5 + a / 2)).mean()) for a in lv]
    if samples is not None:  # (S, W,T,N,D)
        sm = samples[:, e]                                     # (S, n)
        y = X[e]
        S = sm.shape[0]
        t1 = np.abs(sm - y[None]).mean(0)
        srt = np.sort(sm, 0)
        idx = np.arange(1, S + 1)[:, None]
        t2 = (2 * ((2 * idx - S - 1) * srt).sum(0)) / (S * S) / 2  # E|X-X'|/2 via order stats
        out["crps"] = float((t1 - t2).mean())
        for lvl in (0.5, 0.8, 0.9, 0.95):
            lo, hi = np.quantile(sm, [0.5 - lvl / 2, 0.5 + lvl / 2], axis=0)
            out[f"cov{int(lvl * 100)}"] = float(((y >= lo) & (y <= hi)).mean())
        lo, hi = np.quantile(sm, [0.05, 0.95], axis=0)
        out["width90"] = float((hi - lo).mean())
        lv = np.linspace(0.05, 0.95, 19)
        rel = []
        for a in lv:
            lo, hi = np.quantile(sm, [0.5 - a / 2, 0.5 + a / 2], axis=0)
            rel.append(float(((y >= lo) & (y <= hi)).mean()))
        out["reliability"] = rel
    return out


def save_result(name, method, seed, payload):
    os.makedirs(f"{RES}/{name}", exist_ok=True)
    with open(f"{RES}/{name}/{method}__s{seed}.json", "w") as f:
        json.dump(payload, f)


def have_result(name, method, seed):
    return os.path.exists(f"{RES}/{name}/{method}__s{seed}.json")


class Timer:
    def __init__(self):
        self.t = time.time()

    def lap(self):
        t = time.time(); d = t - self.t; self.t = t; return d
