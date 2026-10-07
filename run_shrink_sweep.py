"""Identity-shrinkage sensitivity: train the sheaf GMRF with several shrink strengths (seed 0),
record validation MSE (used to select lambda) and test MAE on the main cells."""
import os, sys, json, time
import numpy as np, torch
import data, sheafimpute
from common import eval_mask, metrics, RES
from sheafimpute import train_gmrf, gmrf_batches

if "SHEAF_THREADS" in os.environ:
    torch.set_num_threads(int(os.environ["SHEAF_THREADS"]))
name = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
STEPS, GBS = {"mhealth": (600, 32), "beijing": (600, 32), "pemsd7": (400, 16), "pems08": (400, 16)}[name]
ds = data.load(name)
out_f = f"{RES}/{name}/shrink_sweep_s{seed}.json"
os.makedirs(f"{RES}/{name}", exist_ok=True)
res = json.load(open(out_f)) if os.path.exists(out_f) else {}
for lam in [float(x) for x in os.environ.get('LAMS', '0,1e-4,1e-3,1e-2,1e-1').split(',')]:
    key = f"{lam:g}"
    if key in res:
        continue
    sheafimpute.SHRINK[name] = lam
    t0 = time.time()
    model, info = train_gmrf(ds, name, "level", seed, steps=STEPS, bs=GBS, log=lambda *a: None, val_every=100)
    torch.save((model, info), f"{data.CACHE}/sweep_{name}_{key}_s{seed}.pt")
    cells = {}
    for p, r in data.EVAL_CELLS[name]:
        E = eval_mask(ds, name, p, r, seed)
        mu, _, _ = gmrf_batches(model, ds.Xte, ds.Ote, E, bs=64)
        cells[f"{p}@{r:g}"] = metrics(ds, ds.Xte, mu, E)["mae"]
    Fs, Fd = model.maps()
    dev = float(((Fs - model.Fs0) ** 2).sum() + ((Fd - model.Fd0) ** 2).sum()) / float(
        (model.Fs0 ** 2).sum() + (model.Fd0 ** 2).sum())
    res[key] = dict(best_val=info["best_val"], hist=info["hist"], test=cells, rel_dev=dev,
                    time=time.time() - t0)
    print(name, key, "val", round(info["best_val"], 4), cells, "rel dev", round(dev, 3), flush=True)
    json.dump(res, open(out_f, "w"))
best = min(res, key=lambda k: res[k]["best_val"])
print("selected", best)
