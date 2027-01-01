"""Time and peak memory of one method on one network, measured in a fresh process.

usage: python measure_cost.py <dataset> <method> <train|infer|mean> [nodes]
train: one pass over 128 training windows; infer: 64 test windows with node outages (after training weights are loaded
for the sheaf model, since its solver iterations depend on them).  [nodes] keeps the first nodes of the network.
"""
import gc, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
import data, deep_baselines as db
from common import Meter, RES
torch.set_num_threads(1)
name, method, mode = sys.argv[1:4]
ds = data.load(name)
rng = np.random.default_rng(0)
Xtr, Otr = ds.Xtr[:128].copy(), ds.Otr[:128].copy()
X, O = ds.Xte[:64].copy(), ds.Ote[:64].copy()
E = data.make_eval_mask(ds, O, "node", 0.3, 0)
Etr = data.sample_train_mask(ds, Otr, rng)
for k in ("Xtr", "Otr", "Xva", "Ova", "Xte", "Ote", "Xro", "Oro", "gap_masks"):
    setattr(ds, k, None)
gc.collect()
bs = db.batch_size(method, ds, 32)
if method in ("SheafImpute", "Sheaf-GMRF"):
    from sheafimpute import gmrf_batches, refine_arrays, _t, refiner_forward
    model, info = torch.load(f"{data.CACHE}/gmrf_{name}_level_0.pt", weights_only=False)
    ref, cs = torch.load(f"{data.CACHE}/refiner_{name}_0.pt", weights_only=False)
    big = ds.N * ds.T > 10000
    b = 8 if big else 32

    def infer():
        if mode == "mean":                      # values only
            return gmrf_batches(model, X, O, E, bs=b)
        mu, var, _ = gmrf_batches(model, X, O, E, bs=b, var=True, S=8)
        if method == "SheafImpute":
            refine_arrays(ref, mu, np.sqrt(np.maximum(var * info["scale"], 1e-10)).astype(np.float32), O & ~E)

    def train():
        g = 16 if ds.N > 100 else 32
        g = 8 if ds.N > 1000 else g
        for i in range(0, 32, g):
            P = model.pack(); L, s = model.train_surrogate(_t(Xtr[i:i + g]), _t(Otr[i:i + g] & ~Etr[i:i + g]), _t(Etr[i:i + g]), P)
            s.backward()
        if method == "SheafImpute":
            n = np.arange(min(40, ds.N)); r = ref.train()
            sl = lambda a: a[:32][:, :, n]
            m, sd, _ = refiner_forward(r, sl(Xtr), np.ones_like(sl(Xtr)), sl(Otr & ~Etr), nodes=torch.as_tensor(n))
            (m.sum() + sd.sum()).backward()
elif method == "GRIN":
    from lib.nn.models.grin import GRINet
    hid = 64 if ds.N <= 20 else 32
    model = GRINet(ds.adj.astype(np.float32), d_in=ds.D, d_hidden=hid, d_ff=hid, ff_dropout=0.0, d_emb=8)

    def infer():
        model.eval()
        with torch.no_grad():
            for i in range(0, len(X), 2 * bs):
                model(torch.tensor(X[i:i + 2 * bs]), mask=torch.tensor((O & ~E)[i:i + 2 * bs]))

    def train():
        for i in range(0, 32, bs):
            x = torch.tensor(Xtr[i:i + bs]); im, pr = model(x, mask=torch.tensor((Otr & ~Etr)[i:i + bs]))
            ((im - x).abs().mean() + (pr - x[None]).abs().mean()).backward()
else:
    import pypots.imputation as PI
    from pypots.optim import Adam
    model = getattr(PI, method)(n_steps=ds.T, n_features=ds.C, batch_size=bs, epochs=1, patience=1, optimizer=Adam(lr=1e-3),
                                num_workers=0, device="cpu", saving_path=None, model_saving_strategy=None, verbose=False,
                                **db.PYPOTS_CFG[method])
    xt = ds.flat(np.where(Otr & ~Etr, Xtr, np.nan)).astype(np.float32)[:32]
    xe = ds.flat(np.where(O & ~E, X, np.nan)).astype(np.float32)
    if mode == "infer":
        model.fit({"X": xt[:2]})

    def infer():
        model.predict({"X": xe})

    def train():
        model.fit({"X": xt})
with Meter() as mt:
    train() if mode == "train" else infer()
out = dict(ds=name, method=method, mode=mode, windows=32 if mode == "train" else 64, N=ds.N, C=ds.C, T=ds.T, **mt.dict())
print(json.dumps(out))
with open(f"{RES}/cost.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
