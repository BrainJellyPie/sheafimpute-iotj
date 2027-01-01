"""Training / inference pipeline for SheafImpute and its GMRF ablations."""
import copy, time, json
import numpy as np
import torch
import torch.nn.functional as Fnn
import data
from sheaf_model import SheafGMRF, LevelSheafGMRF, Refiner

VARIANTS = {
    # name: constructor kwargs, shrink, train?
    "fp":        dict(kw=dict(lags=(1,), learn_maps=False, learn_tmaps=False, learn_weights=False,
                              init_tau=1e-3), shrink=0.0, train=False),
    "idsheaf":   dict(kw=dict(lags=(1, 2, 4), learn_maps=False, learn_tmaps=False), shrink=0.0, train=True),
    "sheaf_noshrink": dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=True), shrink=0.0, train=True),
    "sheaf_lag1": dict(kw=dict(lags=(1,), learn_maps=True, learn_tmaps=True), shrink=None, train=True),
    "sheaf_spatial": dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=False), shrink=None, train=True),
    "sheaf":     dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=True), shrink=None, train=True),
    "level":     dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=True), shrink=None, train=True, level=True),
    "sheaf_same": dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=True, same_type=True), shrink=None, train=True),
    "level_same": dict(kw=dict(lags=(1, 2, 4), learn_maps=True, learn_tmaps=True, same_type=True), shrink=None, train=True, level=True),
    "idlevel":   dict(kw=dict(lags=(1, 2, 4), learn_maps=False, learn_tmaps=False), shrink=0.0, train=True, level=True),
}
SHRINK = {}          # shrinkage strength of the maps per dataset, set by the experiment script


def _t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def gmrf_batches(model, X, O, E, bs=32, tol=1e-5, var=False, S=16, seed=0):
    """Posterior mean (and variance) for arrays (W,T,N,D) with observed = O & ~E."""
    means, vars_ = [], []
    iters = []
    P = model.pack()
    for i in range(0, len(X), bs):
        x = _t(X[i:i + bs]); obs = _t(O[i:i + bs] & ~E[i:i + bs])
        mu, _, _, _ = model.posterior_mean(x, obs, P, tol=tol)
        iters.append(model.last_iters)
        means.append(mu.numpy())
        if var:
            v = model.posterior_var(obs, P, S=S, tol=1e-3, seed=seed + i)
            vars_.append(v.numpy())
    out = np.concatenate(means)
    if var:
        return out, np.concatenate(vars_), iters
    return out, None, iters


def train_gmrf(ds, name, variant, seed, steps=400, bs=32, lr=0.02, log=print, val_every=50):
    cfg = VARIANTS[variant]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cls = LevelSheafGMRF if cfg.get("level") else SheafGMRF
    model = cls(ds, **cfg["kw"])
    shrink = SHRINK.get(name, 0.0) if cfg["shrink"] is None else cfg["shrink"]
    hist = []
    if not cfg["train"]:
        return model, dict(train_time=0.0, hist=hist, n_params=0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    best, best_state = np.inf, None
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = rng.choice(len(ds.Xtr), size=min(bs, len(ds.Xtr)), replace=False)
        X = _t(ds.Xtr[idx]); O = ds.Otr[idx]
        E = data.sample_train_mask(ds, O, rng)
        obs = _t(O & ~E); Ef = _t(E)
        P = model.pack()
        loss, surrogate = model.train_surrogate(X, obs, Ef, P, tol=1e-5)
        reg = shrink * model.shrink_penalty() if shrink > 0 else 0.0
        opt.zero_grad()
        (surrogate + reg).backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); sched.step()
        if step % val_every == 0 or step == steps:
            with torch.no_grad():
                mu, _, _ = gmrf_batches(model, ds.Xva, ds.Ova, Eva, bs=64)
                vm = float((((mu - ds.Xva) ** 2) * Eva).sum() / Eva.sum())
            hist.append(dict(step=step, train=float(loss), val=vm, t=time.time() - t0))
            log(f"  [{variant}] step {step} train {float(loss):.4f} val {vm:.4f} ({time.time()-t0:.0f}s)")
            if vm < best:
                best = vm; best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    n_params = int(sum(p.numel() for p in params))
    return model, dict(train_time=time.time() - t0, hist=hist, best_val=best, n_params=n_params)


def calibrate_scale(ds, model, seed, S=8):
    """Per-channel variance scale fitted on validation windows (empirical Bayes)."""
    vrng = np.random.default_rng(20_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    mu, var, _ = gmrf_batches(model, ds.Xva, ds.Ova, Eva, bs=32, var=True, S=S, seed=seed)
    r2 = (mu - ds.Xva) ** 2
    num = (r2 / np.maximum(var, 1e-8) * Eva).sum((0, 1))
    cnt = Eva.sum((0, 1))
    glob = num.sum() / max(cnt.sum(), 1)
    c = np.where(cnt > 50, num / np.maximum(cnt, 1), glob)
    c = np.where(ds.valid, c, 1.0)
    return c.astype(np.float32)          # (N, D)


# ---------------------------------------------------------------------------------------
def build_cache(ds, model, c, Xs, Os, R, rng, seed, S=8):
    mus, sds, obss, Es, Xs_ = [], [], [], [], []
    for r in range(R):
        E = data.sample_train_mask(ds, Os, rng)
        mu, var, _ = gmrf_batches(model, Xs, Os, E, bs=64, var=True, S=S, seed=seed * 100 + r)
        mus.append(mu); sds.append(np.sqrt(np.maximum(var * c, 1e-8)))
        obss.append((Os & ~E)); Es.append(E); Xs_.append(Xs)
    cat = lambda L: np.concatenate(L)
    return dict(mu=cat(mus).astype(np.float32), sd=cat(sds).astype(np.float32),
                obs=cat(obss), E=cat(Es), X=cat(Xs_).astype(np.float32))


def refiner_forward(ref, mu, sd, obs, nodes=None):
    mu, sd, obs = _t(mu), _t(sd), _t(obs)
    logsd = torch.log(sd.clamp_min(1e-4))
    delta, s = ref(mu, logsd, obs, nodes=nodes)
    valid = ref.valid if nodes is None else ref.valid[nodes]
    m = (1 - obs) * valid
    return mu + m * delta, sd * torch.exp(s), m


NODE_SUB = 40


def train_refiner(ds, name, cache_tr, cache_va, seed, epochs=60, bs=32, lr=2e-3, patience=8,
                  graph_mix=True, hidden=64, log=print):
    torch.manual_seed(seed)
    ref = Refiner(ds, hidden=hidden, graph_mix=graph_mix)
    opt = torch.optim.AdamW(ref.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = len(cache_tr["mu"])
    best, best_state, bad = np.inf, None, 0
    t0 = time.time()
    hist = []
    for ep in range(epochs):
        ref.train()
        perm = rng.permutation(n)
        tl = []
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if ds.N > NODE_SUB and not graph_mix:
                # per-node shared weights: train on a random node subset of each window batch
                nd = np.sort(rng.choice(ds.N, NODE_SUB, replace=False))
                sl = lambda a: a[b][:, :, nd]
            else:
                nd = None
                sl = lambda a: a[b]
            mean, sd, m = refiner_forward(ref, sl(cache_tr["mu"]), sl(cache_tr["sd"]), sl(cache_tr["obs"]),
                                          nodes=None if nd is None else torch.as_tensor(nd))
            y = _t(sl(cache_tr["X"])); E = _t(sl(cache_tr["E"]))
            ne = E.sum().clamp_min(1)
            mse = ((mean - y) ** 2 * E).sum() / ne
            nll = ((torch.log(sd ** 2) + (mean.detach() - y) ** 2 / sd ** 2) * E).sum() / ne
            loss = mse + 0.1 * nll
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(ref.parameters(), 1.0)
            opt.step()
            tl.append(float(mse))
        ref.eval()
        with torch.no_grad():
            vs = []
            for i in range(0, len(cache_va["mu"]), 64):
                sl = slice(i, i + 64)
                mean, sd, m = refiner_forward(ref, cache_va["mu"][sl], cache_va["sd"][sl], cache_va["obs"][sl])
                E = _t(cache_va["E"][sl])
                vs.append([float((((mean - _t(cache_va["X"][sl])) ** 2) * E).sum()), float(E.sum())])
            vs = np.array(vs); vm = vs[:, 0].sum() / vs[:, 1].sum()
        hist.append(dict(ep=ep, train=float(np.mean(tl)), val=float(vm)))
        if vm < best - 1e-5:
            best, best_state, bad = vm, copy.deepcopy(ref.state_dict()), 0
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0:
            log(f"  [refiner] ep {ep} train {np.mean(tl):.4f} val {vm:.4f} ({time.time()-t0:.0f}s)")
        if bad >= patience:
            break
    ref.load_state_dict(best_state)
    return ref, dict(train_time=time.time() - t0, hist=hist, best_val=float(best),
                     n_params=int(sum(p.numel() for p in ref.parameters())))


@torch.no_grad()
def refine_arrays(ref, mu, sd, obs, bs=64):
    ref.eval()
    outm, outs = [], []
    for i in range(0, len(mu), bs):
        sl = slice(i, i + bs)
        m_, s_, _ = refiner_forward(ref, mu[sl], sd[sl], obs[sl])
        outm.append(m_.numpy()); outs.append(s_.numpy())
    return np.concatenate(outm), np.concatenate(outs)


def var_calibrate_refined(ds, ref, cache_va):
    """Second-stage per-channel scale for the refined std (validation)."""
    mean, sd = refine_arrays(ref, cache_va["mu"], cache_va["sd"], cache_va["obs"])
    E = cache_va["E"]
    z2 = ((mean - cache_va["X"]) / np.maximum(sd, 1e-6)) ** 2
    num = (z2 * E).sum((0, 1)); cnt = E.sum((0, 1))
    glob = num.sum() / max(cnt.sum(), 1)
    c = np.where(cnt > 50, num / np.maximum(cnt, 1), glob)
    return np.sqrt(np.where(ds.valid, c, 1.0)).astype(np.float32)
