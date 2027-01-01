"""Shared evaluation helpers."""
import json, os, threading, time, zlib
import numpy as np
from scipy.stats import norm
import data

RES = os.environ.get("SHEAF_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
os.makedirs(RES, exist_ok=True)


BASE = ("mhealth", "beijing", "pems08", "pemsd7")      # networks of the main comparison


def all_cells(name):
    """Settings scored on the test windows: main settings, natural gaps and the missing-rate sweep."""
    cells = list(data.eval_cells(name))
    if name.partition("_t")[0] in data.GAP_SETS:
        cells.append(("gaps", 0))
    if name in BASE:
        for p, rates in data.SWEEP.items():
            for r in rates:
                if (p, r) not in cells:
                    cells.append((p, r))
    return cells


def test_sets(ds, name, seed):
    """Yields (key, pattern, rate, X, O, E, main) for every scored setting; "roll|" marks overlapping windows."""
    main = set(data.eval_cells(name)) | {("gaps", 0)}
    for p, r in all_cells(name):
        yield cell_key(p, r), p, r, ds.Xte, ds.Ote, eval_mask(ds, name, p, r, seed), (p, r) in main
    if ds.Xro is not None:
        for p, r in all_cells(name):
            if (p, r) in main:
                s = (seed * 1000003 + zlib.crc32(f"{name}|roll|{p}|{r:g}".encode())) % (2 ** 31)
                yield "roll|" + cell_key(p, r), p, r, ds.Xro, ds.Oro, data.make_eval_mask(ds, ds.Oro, p, r, s), True


def cell_key(p, r):
    return f"{p}@{r:g}"


def eval_mask(ds, name, p, r, seed):
    s = (seed * 1000003 + zlib.crc32(f"{name}|{p}|{r:g}".encode())) % (2 ** 31)
    return data.make_eval_mask(ds, ds.Ote, p, r, s)


def metrics(ds, X, mean, E, std=None, samples=None, obs=None):
    """All tensors (W,T,N,D) numpy; E boolean scored entries."""
    e = E.astype(bool)
    err = (mean - X)[e]
    out = dict(mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
               n=int(e.sum()))
    cnt = e.sum((1, 2, 3))
    out["w_n"] = cnt.tolist()                                   # per-window totals for block intervals
    out["w_ae"] = np.where(e, np.abs(mean - X), 0).sum((1, 2, 3)).astype(float).round(5).tolist()
    if obs is not None:                 # channels with no observed value in the window, and the others
        silent = np.broadcast_to(~obs.any(1, keepdims=True), E.shape) & e
        ae = np.abs(mean - X)
        for k, sel in (("silent", silent), ("partial", e & ~silent)):
            out["n_" + k] = int(sel.sum())
            out["mae_" + k] = float(ae[sel].mean()) if sel.any() else None
    # per-modality MAE
    mod = np.broadcast_to(ds.mod_of[None, None], E.shape)[e]
    out["mae_mod"] = {ds.modality_names[k]: float(np.abs(err[mod == k]).mean())
                      for k in range(ds.M) if (mod == k).any()}
    if std is not None:
        s = np.maximum(std[e], 1e-6)
        z = err / s
        crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
        out["crps"] = float(crps.mean())
        full = np.zeros(E.shape, np.float32); full[e] = crps
        out["w_crps"] = full.sum((1, 2, 3), dtype=float).round(5).tolist()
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


class Meter:
    """Processor time, elapsed time and peak memory above the level at entry (all in one process)."""

    def __enter__(self):
        import ctypes, gc, psutil
        gc.collect()
        try:                                    # return freed blocks so that the starting level is clean
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
        self.p = psutil.Process(); self.base = self.peak = self.p.memory_info().rss
        self.stop = threading.Event()

        def watch():
            while not self.stop.wait(0.02):
                self.peak = max(self.peak, self.p.memory_info().rss)
        self.th = threading.Thread(target=watch, daemon=True); self.th.start()
        self.c, self.t = time.process_time(), time.perf_counter()
        return self

    def __exit__(self, *a):
        self.cpu, self.wall = time.process_time() - self.c, time.perf_counter() - self.t
        self.stop.set(); self.th.join()
        self.peak = max(self.peak, self.p.memory_info().rss)
        self.mb = (self.peak - self.base) / 2 ** 20

    def dict(self):
        return dict(cpu=round(self.cpu, 3), wall=round(self.wall, 3), mb=round(self.mb, 1))
