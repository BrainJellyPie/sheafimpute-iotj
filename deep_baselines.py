"""Deep imputation baselines: PyPOTS models (official implementations) and GRIN (official model code)."""
import os, sys, time, copy, json, shutil, logging
import numpy as np
import torch
import data
from common import Meter, metrics, save_result, have_result, test_sets, RES

sys.path.insert(0, os.environ.get("GRIN_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "grin")))
DEVICE = os.environ.get("SHEAF_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
logging.getLogger("pypots").setLevel(logging.ERROR)

PYPOTS_CFG = {
    "SAITS": dict(n_layers=2, d_model=256, n_heads=4, d_k=64, d_v=64, d_ffn=128, dropout=0.1, attn_dropout=0.0),
    "BRITS": dict(rnn_hidden_size=128),
    "TimesNet": dict(n_layers=2, top_k=3, d_model=64, d_ffn=64, n_kernels=5, dropout=0.1),
    "iTransformer": dict(n_layers=2, d_model=128, n_heads=4, d_k=32, d_v=32, d_ffn=256, dropout=0.1, attn_dropout=0.0),
    "ImputeFormer": dict(n_layers=2, d_input_embed=16, d_learnable_embed=16, d_proj=8, d_ffn=64,
                         n_temporal_heads=2, dropout=0.1, input_dim=1, output_dim=1),
    "CSDI": dict(n_layers=4, n_heads=8, n_channels=64, d_time_embedding=128, d_feature_embedding=16,
                 d_diffusion_embedding=128, n_diffusion_steps=50),
}
R_COPIES = 2


def val_sigma(ds, pred, Eva):
    """Per-channel residual RMS on validation -> homoscedastic Gaussian predictive std."""
    r2 = ((pred - ds.Xva) ** 2 * Eva).sum((0, 1)); cnt = Eva.sum((0, 1))
    glob = np.sqrt(r2.sum() / max(cnt.sum(), 1))
    sig = np.where(cnt > 50, np.sqrt(r2 / np.maximum(cnt, 1)), glob)
    return np.where(ds.valid, sig, 1.0).astype(np.float32)[None, None]


def train_sets(ds, seed):
    rng = np.random.default_rng(seed)
    Xs, Xoris = [], []
    for r in range(R_COPIES):
        E = data.sample_train_mask(ds, ds.Otr, rng)
        x = np.where(ds.Otr & ~E, ds.Xtr, np.nan)
        Xs.append(ds.flat(x))
    Xtr = np.concatenate(Xs).astype(np.float32)
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    Xva = ds.flat(np.where(ds.Ova & ~Eva, ds.Xva, np.nan)).astype(np.float32)
    Xva_ori = ds.flat(np.where(ds.Ova, ds.Xva, np.nan)).astype(np.float32)
    return Xtr, Xva, Xva_ori


# epoch caps and patience for the slower (method, dataset) pairs
EPOCHS = {("ImputeFormer", "mhealth"): (8, 4), ("ImputeFormer", "beijing"): (15, 5),
          ("ImputeFormer", "pemsd7"): (12, 4), ("ImputeFormer", "pems08"): (6, 3),
          ("ImputeFormer", "opportunity"): (8, 4), ("ImputeFormer", "london"): (15, 5),
          ("ImputeFormer", "kddbj"): (12, 4), ("ImputeFormer", "pemsbay"): (12, 4),
          ("ImputeFormer", "pemsd7l"): (6, 3), ("ImputeFormer", "beijing_t96"): (8, 4),
          ("ImputeFormer", "pemsd7_t96"): (8, 4),
          ("TimesNet", "mhealth"): (25, 6), ("iTransformer", "pems08"): (8, 4),
          ("iTransformer", "pemsd7"): (30, 6), ("iTransformer", "beijing"): (40, 8),
          ("GRIN", "pemsd7l"): (12, 4)}


def limits(method, name, epochs, patience):
    return EPOCHS.get((method, name)) or EPOCHS.get((method, name.partition("_t")[0])) or (epochs, patience)


def batch_size(method, ds, bs=32):
    """Smaller batches for the models whose memory grows with nodes x steps."""
    if method == "ImputeFormer":
        n = ds.C * ds.T
        return 32 if n < 4000 else 16 if n < 8000 else 8 if n < 16000 else 4 if n < 32000 else 2
    if method == "GRIN" and ds.N * ds.T > 8000:
        return 8
    return bs


def run_pypots(name, method, seed, epochs=60, patience=8, bs=32, log=print, n_samples=20):
    epochs, patience = limits(method, name, epochs, patience)
    import pypots.imputation as PI
    from pypots.optim import Adam
    ds = data.load(name)
    bs = batch_size(method, ds, bs)
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, Xva, Xva_ori = train_sets(ds, seed)
    cfg = dict(PYPOTS_CFG[method])
    cls = getattr(PI, method)
    path = f"{data.CACHE}/ckpt_{name}_{method}_{seed}"
    model = cls(n_steps=ds.T, n_features=ds.C, batch_size=bs, epochs=epochs, patience=patience,
                optimizer=Adam(lr=1e-3), num_workers=0, device=DEVICE, saving_path=None,
                model_saving_strategy=None, verbose=False, **cfg)
    with Meter() as mt:
        model.fit({"X": Xtr}, {"X": Xva, "X_ori": Xva_ori})
    train_time = mt.wall
    n_params = int(sum(p.numel() for p in model.model.parameters()))
    res = dict(method=method, seed=seed, train_time=train_time, fit=mt.dict(), n_params=n_params, cells={},
               epochs_cap=epochs)
    log(f"{name} {method} s{seed}: trained {train_time:.0f}s params {n_params}")
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    pv = ds.unflat(model.predict({"X": Xva})["imputation"]) if method != "CSDI" else None
    sig = val_sigma(ds, pv, Eva) if pv is not None else None
    use = dict(cpu=0.0, wall=0.0, mb=0.0, windows=0)
    for key, p, r, X, O, E, main in test_sets(ds, name, seed):
        obs = O & ~E
        x = ds.flat(np.where(obs, X, np.nan)).astype(np.float32)
        with Meter() as mt:
            out = model.predict({"X": x}, n_sampling_times=n_samples) if method == "CSDI" else model.predict({"X": x})
        out = out["imputation"]
        if main:
            use["cpu"] += mt.cpu; use["wall"] += mt.wall; use["mb"] = max(use["mb"], mt.mb); use["windows"] += len(X)
        if method == "CSDI":                                   # (W, S, T, C)
            samp = np.stack([ds.unflat(s) for s in np.transpose(out, (1, 0, 2, 3))])
            samp = np.where(obs[None], X[None], samp)
            m = metrics(ds, X, np.median(samp, 0), E, samples=samp)
        else:
            mean = np.where(obs, X, ds.unflat(out))
            m = metrics(ds, X, mean, E, std=np.broadcast_to(sig, mean.shape), obs=obs)
        res["cells"][key] = m
        log(f"   {key} MAE {m['mae']:.4f}")
    res["infer"] = use
    save_result(name, method, seed, res)
    return res


# ------------------------------------------------------------------------------------
def run_grin(name, seed, epochs=30, patience=6, bs=32, lr=1e-3, log=print, max_batches=None):
    from lib.nn.models.grin import GRINet
    ds = data.load(name)
    epochs, patience = limits("GRIN", name, epochs, patience)
    bs = batch_size("GRIN", ds, bs)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A = ds.adj.astype(np.float32)
    hid = 64 if ds.N <= 20 else 32          # hidden size 32 on the 170/228-node traffic graphs
    model = GRINet(A, d_in=ds.D, d_hidden=hid, d_ff=hid, ff_dropout=0.0, d_emb=8)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    vrng = np.random.default_rng(10_000 + seed)
    Eva = data.sample_train_mask(ds, ds.Ova, vrng)
    valid = torch.tensor(ds.valid)
    best, best_state, bad = np.inf, None, 0
    t0 = time.time()

    def predict(X, obs):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 2 * bs):
                x = torch.tensor(X[i:i + 2 * bs] * obs[i:i + 2 * bs]); mk = torch.tensor(obs[i:i + 2 * bs])
                outs.append(model(x, mask=mk).numpy())
        out = np.concatenate(outs)
        return np.where(obs, X, out)

    meter = Meter().__enter__()
    for ep in range(epochs):
        model.train()
        E = data.sample_train_mask(ds, ds.Otr, rng)
        perm = rng.permutation(len(ds.Xtr))
        nb = 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            O = torch.tensor(ds.Otr[b]); inp = O & ~torch.tensor(E[b])
            inp = inp & (torch.rand(inp.shape) < 0.95)           # GRIN whitening (keep_prob 0.95)
            X = torch.tensor(ds.Xtr[b])
            imp, preds = model(X * inp, mask=inp)
            w = O.float()
            loss = (torch.abs(imp - X) * w).sum() / w.sum()
            # official GraphFiller: masked MAE over the stacked (n_pred,B,T,N,D) predictions (broadcast)
            loss = loss + (torch.abs(preds - X[None]) * w[None]).sum() / (w.sum() * preds.shape[0])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            nb += 1
            if max_batches and nb >= max_batches:
                break
        sched.step()
        pv = predict(ds.Xva, ds.Ova & ~Eva)
        vm = float(np.abs(pv - ds.Xva)[Eva].mean())
        if vm < best - 1e-5:
            best, best_state, bad = vm, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        log(f"  [GRIN {name}] ep {ep} loss {float(loss):.4f} val MAE {vm:.4f} ({time.time()-t0:.0f}s)")
        if bad >= patience:
            break
    meter.__exit__()
    model.load_state_dict(best_state)
    train_time = time.time() - t0
    torch.save(model.state_dict(), f"{data.CACHE}/grin_{name}_{seed}.pt")
    res = dict(method="GRIN", seed=seed, train_time=train_time, fit=meter.dict(),
               n_params=int(sum(p.numel() for p in model.parameters())), cells={})
    sig = val_sigma(ds, predict(ds.Xva, ds.Ova & ~Eva), Eva)
    use = dict(cpu=0.0, wall=0.0, mb=0.0, windows=0)
    for key, p, r, X, O, E, main in test_sets(ds, name, seed):
        with Meter() as mt:
            mean = predict(X, O & ~E)
        if main:
            use["cpu"] += mt.cpu; use["wall"] += mt.wall; use["mb"] = max(use["mb"], mt.mb); use["windows"] += len(X)
        res["cells"][key] = metrics(ds, X, mean, E, std=np.broadcast_to(sig, mean.shape), obs=O & ~E)
        log(f"   {key} MAE {res['cells'][key]['mae']:.4f}")
    res["infer"] = use
    save_result(name, "GRIN", seed, res)
    return res


if __name__ == "__main__":
    if "SHEAF_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["SHEAF_THREADS"]))
    name, method, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    if have_result(name, method, seed):
        print("exists"); sys.exit()
    os.makedirs(f"{RES}/{name}", exist_ok=True)
    if method == "GRIN":
        run_grin(name, seed)
    else:
        run_pypots(name, method, seed)
