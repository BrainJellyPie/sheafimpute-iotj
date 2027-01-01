"""Data pipeline for SheafImpute experiments.

Every dataset is stored as padded node tensors X[w, t, n, d] (standardized), an
observation mask O (1 = value exists in the raw data and the slot is a real channel),
a node/slot description and a sensor graph.  Datasets:

  mhealth : body sensor network, 3 heterogeneous nodes (chest 5 ch, ankle 9, arm 9)
  beijing : 12 air-quality stations x 10 variables (pollutants + weather)
  pems08  : 170 freeway detectors x {flow, occupancy, speed}
  pemsd7  : 228 freeway detectors x speed (homogeneous control dataset)
  opportunity : 39 body-worn, object and ambient motion sensors with four channel sets
  london  : 24 air-quality stations with four channel sets and long natural gaps (KDD Cup 2018)
  kddbj   : 35 air-quality stations x 6 pollutants with long natural gaps (KDD Cup 2018)
  pemsbay : 325 freeway detectors x speed
  pemsd7l : 1,026 freeway detectors x speed
A suffix _t96 selects windows of 96 steps (for example beijing_t96).
"""
import os, glob, json, pickle
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SHEAF_DATA", os.path.join(ROOT, "datasets"))
CACHE = os.environ.get("SHEAF_CACHE", os.path.join(ROOT, "cache"))
os.makedirs(CACHE, exist_ok=True)


class SensorData:
    """Container: padded node tensors + graph + slot semantics."""

    def __init__(self, name, X_splits, O_splits, node_names, node_slots, slot_names,
                 slot_modality, modality_names, edges, edge_w, coords=None, dt_label="", T=24,
                 mean=None, std=None):
        self.name = name
        self.T = T
        self.Xtr, self.Xva, self.Xte = X_splits
        self.Otr, self.Ova, self.Ote = O_splits
        self.node_names = node_names
        self.N = len(node_names)
        # node_slots[n] = list of slot-type ids, one per real channel of node n
        self.node_slots = node_slots
        self.node_dims = [len(s) for s in node_slots]
        self.D = max(self.node_dims)
        self.slot_names = slot_names            # semantic slot types (edge-stalk basis)
        self.K = len(slot_names)
        self.slot_modality = np.asarray(slot_modality)  # slot type -> modality id
        self.modality_names = modality_names
        self.M = len(modality_names)
        self.valid = np.zeros((self.N, self.D), bool)
        self.slot_of = -np.ones((self.N, self.D), int)
        for n, s in enumerate(node_slots):
            self.valid[n, :len(s)] = True
            self.slot_of[n, :len(s)] = s
        self.mod_of = np.where(self.valid, self.slot_modality[np.maximum(self.slot_of, 0)], -1)
        self.edges = np.asarray(edges, int)       # (E, 2) undirected, src < dst
        self.edge_w = np.asarray(edge_w, float)
        self.coords = coords
        self.dt_label = dt_label
        self.mean, self.std = mean, std
        # flat channel ordering (node-major) for channel-flat baselines
        self.ch_node, self.ch_slot = np.nonzero(self.valid)
        self.C = len(self.ch_node)
        A = np.zeros((self.N, self.N))
        for (i, j), w in zip(self.edges, self.edge_w):
            A[i, j] = A[j, i] = w
        self.adj = A
        self.Xro = self.Oro = None      # overlapping test windows
        self.gap_masks = None           # observation masks of raw windows with natural gaps
        self.overlap = dict(va=1, te=1, ro=1)       # windows that share each time step

    def flat(self, X):
        """(W,T,N,D) -> (W,T,C)"""
        return X[:, :, self.ch_node, self.ch_slot]

    def unflat(self, Xf):
        out = np.zeros(Xf.shape[:2] + (self.N, self.D), Xf.dtype)
        out[:, :, self.ch_node, self.ch_slot] = Xf
        return out

    def summary(self):
        return dict(name=self.name, N=self.N, D=self.D, C=self.C, K=self.K, M=self.M,
                    node_dims=self.node_dims, E=len(self.edges), T=self.T,
                    windows=[len(self.Xtr), len(self.Xva), len(self.Xte)],
                    natural_missing=float(1 - self.Ote[:, :, self.valid].mean()))


# ----------------------------------------------------------------------------------
def _windows(arr, T, stride):
    L = arr.shape[0]
    starts = np.arange(0, L - T + 1, stride)
    return np.stack([arr[s:s + T] for s in starts])


def _split_series(Xn, On, T, train_stride, fr=(0.7, 0.1), val_stride=None, test_stride=None):
    L = Xn.shape[0]
    a, b = int(L * fr[0]), int(L * (fr[0] + fr[1]))
    out = []
    for lo, hi, st in [(0, a, train_stride), (a, b, val_stride or T), (b, L, test_stride or T)]:
        out.append((_windows(Xn[lo:hi], T, st), _windows(On[lo:hi], T, st)))
    return out


def _add_rolling(ds, Xn, On, T, stride, fr=(0.7, 0.1)):
    """Overlapping windows over the test part of a series (24-step windows)."""
    if T != 24:
        return ds
    b = int(len(Xn) * (fr[0] + fr[1]))
    ds.Xro, ds.Oro = _windows(Xn[b:], T, stride), _windows(On[b:], T, stride)
    return ds


def _add_gaps(ds, On, T, stride, min_frac=0.05):
    """Observation masks of the raw windows that lost at least min_frac of their values."""
    G = _windows(On, T, stride)
    fr = 1 - G[:, :, ds.valid].mean((1, 2))
    ds.gap_masks = G[(fr >= min_frac) & (fr < 1)]
    return ds


def _long(T):
    """Window strides (train, validation, test): T = 24 keeps the main protocol."""
    return dict(train_stride=12) if T == 24 else dict(train_stride=T // 4, val_stride=T // 4, test_stride=T // 8)


def _standardize(X, O, train_frac=0.7, mean=None, std=None):
    """X (L,N,D) with O mask; stats from observed train part only."""
    L = X.shape[0]
    a = int(L * train_frac)
    if mean is None:
        Xt, Ot = X[:a], O[:a]
        cnt = Ot.sum(0)
        mean = (np.where(Ot, Xt, 0).sum(0)) / np.maximum(cnt, 1)
        var = (np.where(Ot, (Xt - mean) ** 2, 0).sum(0)) / np.maximum(cnt, 1)
        std = np.sqrt(var) + 1e-6
    Xn = np.where(O, (X - mean) / std, 0.0)
    return Xn.astype(np.float32), mean, std


def _knn_graph(coords, k=4):
    from math import radians, sin, cos, asin, sqrt
    n = len(coords)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            la1, lo1 = map(radians, coords[i]); la2, lo2 = map(radians, coords[j])
            h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
            D[i, j] = 2 * 6371 * asin(sqrt(h))
    sig = D[np.triu_indices(n, 1)].std()
    W = np.exp(-(D / sig) ** 2)
    E = set()
    for i in range(n):
        nn = np.argsort(D[i])[1:k + 1]
        for j in nn:
            E.add((min(i, j), max(i, j)))
    E = sorted(E)
    return E, [W[i, j] for i, j in E], D


# ----------------------------------------------------------------------------------
BEIJING_COORDS = {
    "Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230),
    "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
    "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184),
    "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
    "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407),
    "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352)}
BJ_VARS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "WSPM"]


def load_beijing(T=24):
    fs = sorted(glob.glob(f"{DATA}/beijing/PRSA_Data_20130301-20170228/*.csv"))
    names, mats = [], []
    for f in fs:
        df = pd.read_csv(f)
        names.append(df["station"].iloc[0])
        mats.append(df[BJ_VARS].values.astype(float))
    X = np.stack(mats, 1)                      # (L, 12, 10)
    O = ~np.isnan(X)
    X = np.nan_to_num(X)
    Xn, mu, sd = _standardize(X, O)
    sp = _split_series(Xn, O, T, **_long(T))
    coords = np.array([BEIJING_COORDS[n] for n in names])
    E, w, _ = _knn_graph(coords, k=4)
    node_slots = [list(range(10))] * 12
    ds = SensorData("Beijing-AQ", [s[0] for s in sp], [s[1] for s in sp], names, node_slots,
                    BJ_VARS, list(range(10)), BJ_VARS, E, w, coords=coords, dt_label="1 h", T=T,
                    mean=mu, std=sd)
    return _add_gaps(_add_rolling(ds, Xn, O, T, T // 4), O, T, 6)


def load_pems08(T=24):
    x = np.load(f"{DATA}/pems08/PEMS08.npz")["data"].astype(float)  # (L,170,3)
    O = np.ones_like(x, bool)
    dead = (x[..., 0] == 0) & (x[..., 1] == 0)          # loop reported nothing
    O[dead, 0] = False; O[dead, 1] = False
    Xn, mu, sd = _standardize(x, O)
    sp = _split_series(Xn, O, T, **_long(T))
    e = pd.read_csv(f"{DATA}/pems08/PEMS08.csv")
    sig = e["cost"].std()
    Ed = {}
    for a, b, c in e[["from", "to", "cost"]].values:
        a, b = int(a), int(b)
        if a == b: continue
        k = (min(a, b), max(a, b))
        Ed[k] = max(Ed.get(k, 0), float(np.exp(-(c / sig) ** 2)))
    E = sorted(Ed)
    names = [f"D{i}" for i in range(170)]
    node_slots = [[0, 1, 2]] * 170
    ds = SensorData("PEMS08", [s[0] for s in sp], [s[1] for s in sp], names, node_slots,
                    ["flow", "occupancy", "speed"], [0, 1, 2], ["flow", "occupancy", "speed"],
                    E, [Ed[k] for k in E], dt_label="5 min", T=T, mean=mu, std=sd)
    return _add_rolling(ds, Xn, O, T, T // 4)


def load_pemsd7(T=24):
    v = pd.read_csv(f"{DATA}/pemsd7/PeMSD7_V_228.csv", header=None).values.astype(float)
    W = pd.read_csv(f"{DATA}/pemsd7/PeMSD7_W_228.csv", header=None).values.astype(float)
    x = v[:, :, None]
    O = np.ones_like(x, bool)
    Xn, mu, sd = _standardize(x, O)
    sp = _split_series(Xn, O, T, **_long(T))
    E, w = _pems_graph(W)
    st = pd.read_csv(f"{DATA}/pemsd7/PeMSD7_M_Station_Info_228.csv")
    coords = st[["Latitude", "Longitude"]].values
    names = [f"S{i}" for i in range(228)]
    ds = SensorData("PeMSD7", [s[0] for s in sp], [s[1] for s in sp], names, [[0]] * 228,
                    ["speed"], [0], ["speed"], E, w, coords=coords,
                    dt_label="5 min", T=T, mean=mu, std=sd)
    return _add_rolling(ds, Xn, O, T, T // 4)


def _pems_graph(W, eps=0.5):
    """STGCN weight convention: w = exp(-d^2/sigma2) on d/10000, thresholded at eps."""
    n = len(W)
    d2 = (W / 10000.0) ** 2
    Wk = np.exp(-d2 / 0.1)
    Wk = Wk * (Wk >= eps)
    np.fill_diagonal(Wk, 0)
    for i in np.nonzero((Wk > 0).sum(1) == 0)[0]:   # attach isolated detectors to nearest
        dd = W[i].copy(); dd[i] = np.inf
        j = int(np.argmin(dd))
        Wk[i, j] = Wk[j, i] = float(np.exp(-d2[i, j] / 0.1))
    E = [(i, j) for i in range(n) for j in range(i + 1, n) if Wk[i, j] > 0]
    return E, [Wk[i, j] for i, j in E]


def load_pemsd7l(T=24):
    x = pd.read_csv(f"{DATA}/pemsd7l/PeMSD7_V_1026.csv", header=None).values.astype(float)[:, :, None]
    W = pd.read_csv(f"{DATA}/pemsd7l/PeMSD7_W_1026.csv", header=None).values.astype(float)
    O = np.ones_like(x, bool)
    Xn, mu, sd = _standardize(x, O)
    sp = _split_series(Xn, O, T, train_stride=24, val_stride=12, test_stride=6)
    E, w = _pems_graph(W)
    n = x.shape[1]
    return SensorData("PeMSD7(L)", [s[0] for s in sp], [s[1] for s in sp], [f"L{i}" for i in range(n)],
                      [[0]] * n, ["speed"], [0], ["speed"], E, w, dt_label="5 min", T=T, mean=mu, std=sd)


def load_pemsbay(T=24, days=60):
    import h5py
    with h5py.File(f"{DATA}/pemsbay/PEMS-BAY.h5") as f:
        g = f["speed"]
        ids, x = g["axis0"][:], g["block0_values"][:days * 288].astype(float)[:, :, None]
    O = x > 0                                             # zero speed marks a lost record
    with open(f"{DATA}/pemsbay/adj_mx_bay.pkl", "rb") as f:
        A = np.array(pickle.load(f, encoding="latin1")[2], np.float32)
    Xn, mu, sd = _standardize(x, O)
    sp = _split_series(Xn, O, T, train_stride=24, val_stride=12, test_stride=6)
    n = x.shape[1]
    A = np.maximum(A, A.T); np.fill_diagonal(A, 0)
    for i in np.nonzero((A > 0).sum(1) == 0)[0]:          # attach isolated detectors by speed correlation
        c = np.corrcoef(Xn[:len(Xn) // 2, :, 0].T)[i]; c[i] = -1
        j = int(np.argmax(c)); A[i, j] = A[j, i] = max(float(c[j]), 0.1)
    E = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j] > 0]
    return SensorData("PEMS-BAY", [s[0] for s in sp], [s[1] for s in sp], [str(c) for c in ids],
                      [[0]] * n, ["speed"], [0], ["speed"], E, [float(A[i, j]) for i, j in E],
                      dt_label="5 min", T=T, mean=mu, std=sd)


def _corr_graph(S, k=4):
    """Join each node to the k nodes whose series S[:, n] (nan = missing) correlates most with its own."""
    C = pd.DataFrame(S).corr(min_periods=50).fillna(0).values.copy()
    np.fill_diagonal(C, -1)
    E = set()
    for i in range(len(C)):
        for j in np.argsort(-C[i])[:k]:
            E.add((min(i, int(j)), max(i, int(j))))
    E = sorted(E)
    return E, [float(np.clip(C[i, j], 0.05, 1)) for i, j in E]


KDD_VARS = ["PM2.5", "PM10", "NO2", "CO", "O3", "SO2"]


def _read_kdd(city):
    S, on = {}, False
    with open(f"{DATA}/kdd/kdd_cup_2018_dataset_with_missing_values.tsf", encoding="cp1252") as f:
        for ln in f:
            ln = ln.strip()
            if on and ln:
                a = ln.split(":")
                if a[1] != city:
                    continue
                v = np.array([np.nan if z == "?" else float(z) for z in a[-1].split(",")])
                S.setdefault(a[2], {})[a[3]] = v
            elif ln.startswith("@data"):
                on = True
    L = max(len(v) for s in S.values() for v in s.values())
    return S, L


def _load_kdd(city, label, T=24, neighbors=4):
    S, L = _read_kdd(city)
    names = sorted(S)
    node_slots, D = [], 0
    for n in names:                     # a channel lost for more than 90% of the record is left out
        node_slots.append([k for k, v in enumerate(KDD_VARS) if v in S[n] and np.isnan(S[n][v]).mean() < 0.9])
    used = sorted({k for s in node_slots for k in s})
    remap = {k: i for i, k in enumerate(used)}
    D = max(len(s) for s in node_slots)
    X = np.full((L, len(names), D), np.nan)
    for i, n in enumerate(names):
        for d, k in enumerate(node_slots[i]):
            v = S[n][KDD_VARS[k]]
            X[L - len(v):, i, d] = v    # all records end at the same hour
    O = ~np.isnan(X)
    X = np.nan_to_num(X)
    Xn, mu, sd = _standardize(X, O)
    sp = _split_series(Xn, O, T, train_stride=6, val_stride=6, test_stride=6)
    a = int(L * 0.7)
    E, w = _corr_graph(np.where(O, Xn, np.nan)[:a, :, 0], neighbors)      # PM2.5 is measured at each station
    nm = [KDD_VARS[k] for k in used]
    ds = SensorData(label, [s[0] for s in sp], [s[1] for s in sp], names,
                    [[remap[k] for k in s] for s in node_slots], nm, list(range(len(nm))), nm, E, w,
                    dt_label="1 h", T=T, mean=mu, std=sd)
    ds.learn_mean = True
    return _add_gaps(ds, O, T, 6)


def load_london(T=24, k=23):
    """The 24 stations are linked to each other; k = 4 gives a higher validation error."""
    return _load_kdd("London", "London-AQ", T, k)


def load_kddbj(T=24):
    return _load_kdd("Beijing", "Beijing-KDD", T)


# (first column in the file, number of channels, channel types, sensor family)
_ACC, _GYR, _MAG = [0, 1, 2], [3, 4, 5], [6, 7, 8]
OPP_NODES = ([(1 + 3 * i, _ACC, "body acc") for i in range(12)] +
             [(37 + 13 * i, _ACC + _GYR + _MAG, "body imu") for i in range(5)] +
             [(c, _ACC + _GYR, "shoe") for c in (108, 124)] +
             [(134 + 5 * i, _ACC + _GYR[:2], "object") for i in range(12)] +
             [(207 + 3 * i, _ACC, "ambient") for i in range(8)])


def load_opportunity(T=50, down=3):
    """30 Hz recordings averaged to 10 Hz; ADL1-3 and Drill train, ADL4 validates, ADL5 tests."""
    slots = [s for _, s, _ in OPP_NODES]
    N, D = len(slots), max(len(s) for s in slots)
    parts = {"tr": [], "va": [], "te": []}
    for f in sorted(glob.glob(f"{DATA}/opportunity/S*.dat")):
        R = pd.read_csv(f, sep=" ", header=None, dtype=np.float32).values
        L = len(R) // down
        X = np.full((L, N, D), np.nan)
        for n, (c0, sl, fam) in enumerate(OPP_NODES):
            V = R[:L * down, c0:c0 + len(sl)].astype(float)
            lim = np.array([16000.0 if k in _ACC else (np.inf) for k in sl])     # accelerometer range, mg
            bad = np.abs(V) > lim
            if fam == "object":                                                    # 10-bit turn-rate output
                bad |= np.array([k in _GYR for k in sl]) & ((V < 0) | (V > 1023))
            V[bad] = np.nan
            V = V.reshape(L, down, -1)
            ok = (~np.isnan(V)).sum(1) >= 2
            X[:, n, :len(sl)] = np.where(ok, np.nansum(V, 1) / np.maximum((~np.isnan(V)).sum(1), 1), np.nan)
        k = "va" if "ADL4" in f else "te" if "ADL5" in f else "tr"
        parts[k].append(X)
    tr = np.concatenate(parts["tr"])
    O = ~np.isnan(tr)
    _, mu, sd = _standardize(np.nan_to_num(tr), O, train_frac=1.0)
    # objects and doors rest most of the time; readings are limited to ten standard deviations
    z = lambda X: np.where(np.isnan(X), 0.0, np.clip((np.nan_to_num(X) - mu) / sd, -10, 10)).astype(np.float32)
    out = []
    for k, st in [("tr", 3 * T), ("va", 2 * T), ("te", T)]:
        out.append((np.concatenate([_windows(z(X), T, st) for X in parts[k]]),
                    np.concatenate([_windows(~np.isnan(X), T, st) for X in parts[k]])))
    # movement intensity per second of each sensor, for the graph
    A = []
    for X in parts["tr"]:
        L = len(X) // 10
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                A.append(np.nanmean(np.nanstd(X[:L * 10, :, :3].reshape(L, 10, N, 3), 1), -1))
    E, w = _corr_graph(np.log1p(np.concatenate(A)))
    fam = [f for _, _, f in OPP_NODES]
    names = [f"{f} {i}" for i, f in enumerate(fam)]
    types = ["acc-x", "acc-y", "acc-z", "gyr-x", "gyr-y", "gyr-z", "mag-x", "mag-y", "mag-z"]
    ds = SensorData("OPPORTUNITY", [o[0] for o in out], [o[1] for o in out], names, slots, types,
                    [0, 0, 0, 1, 1, 1, 2, 2, 2], ["acc", "gyro", "mag"], E, w, dt_label="0.1 s", T=T,
                    mean=mu, std=sd)
    ds.family = fam
    ds.learn_mean = True
    G = np.concatenate([_windows(~np.isnan(X), T, T) for k in parts for X in parts[k]])
    fr = 1 - G[:, :, ds.valid].mean((1, 2))
    ds.gap_masks = G[(fr >= 0.05) & (fr < 1)]
    return ds


MH_SLOTS = ["acc-x", "acc-y", "acc-z", "ecg-1", "ecg-2", "gyr-x", "gyr-y", "gyr-z",
            "mag-x", "mag-y", "mag-z"]
MH_SLOT_MOD = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3]


def load_mhealth(down=5):
    d = np.load(f"{DATA}/mhealth/MHEALTH.npz", allow_pickle=True)
    X = d["X"][:, 0]                                     # (W, 250, 23) at 50 Hz
    folds = d["folds"]
    subj = np.zeros(len(X), int)
    for s, (tr, te) in enumerate(folds):
        subj[np.asarray(te, int)] = s
    W, L, C = X.shape
    X = X.reshape(W, L // down, down, C).mean(2)          # 10 Hz, 50 steps
    # channel layout of MHEALTH: chest acc(0:3), ecg(3:5), ankle acc/gyr/mag (5:14), arm (14:23)
    node_ch = [list(range(0, 5)), list(range(5, 14)), list(range(14, 23))]
    node_slots = [[0, 1, 2, 3, 4], [0, 1, 2, 5, 6, 7, 8, 9, 10], [0, 1, 2, 5, 6, 7, 8, 9, 10]]
    D = 9
    Xp = np.zeros((W, X.shape[1], 3, D))
    Op = np.zeros((W, X.shape[1], 3, D), bool)
    for n, ch in enumerate(node_ch):
        Xp[:, :, n, :len(ch)] = X[:, :, ch]
        Op[:, :, n, :len(ch)] = True
    tr_idx = np.isin(subj, [0, 1, 2, 3, 4, 5, 6])
    va_idx = subj == 7
    te_idx = np.isin(subj, [8, 9])
    # standardize with train statistics
    mu = Xp[tr_idx].reshape(-1, 3, D).mean(0)
    sd = Xp[tr_idx].reshape(-1, 3, D).std(0) + 1e-6
    Xn = np.where(Op, (Xp - mu) / sd, 0).astype(np.float32)
    E = [(0, 1), (0, 2), (1, 2)]
    return SensorData("MHEALTH", [Xn[tr_idx], Xn[va_idx], Xn[te_idx]],
                      [Op[tr_idx], Op[va_idx], Op[te_idx]], ["chest", "ankle", "arm"],
                      node_slots, MH_SLOTS, MH_SLOT_MOD, ["acc", "ecg", "gyro", "mag"], E, [1, 1, 1],
                      dt_label="0.1 s", T=X.shape[1], mean=mu, std=sd)


LOADERS = {"mhealth": load_mhealth, "beijing": load_beijing, "pems08": load_pems08,
           "pemsd7": load_pemsd7, "opportunity": load_opportunity, "london": load_london,
           "kddbj": load_kddbj, "pemsbay": load_pemsbay, "pemsd7l": load_pemsd7l}


def load(name):
    import pickle
    f = f"{CACHE}/{name}.pkl"
    if os.path.exists(f):
        with open(f, "rb") as fh:
            return pickle.load(fh)
    base, _, long = name.partition("_t")
    ds = LOADERS[base](T=int(long)) if long else LOADERS[base]()
    with open(f, "wb") as fh:
        pickle.dump(ds, fh, protocol=4)
    return ds


# ----------------------------------------------------------------------------------
# Missing-pattern generators.  All return an evaluation mask E (entries hidden from
# the imputer and scored); E is always a subset of the natural observation mask O.
# ----------------------------------------------------------------------------------
def _block(T, rng):
    L = rng.integers(int(np.ceil(T / 2)), T + 1)
    s = rng.integers(0, T - L + 1)
    return s, s + L


def mask_point(ds, O, p, rng):
    return O & (rng.random(O.shape) < p)


def mask_node(ds, O, q, rng, base=0.05):
    W, T, N, D = O.shape
    E = rng.random(O.shape) < base
    for w in range(W):
        fail = rng.random(N) < q
        if fail.all():
            fail[rng.integers(N)] = False
        if not fail.any():
            fail[rng.integers(N)] = True if N > 1 else False
        for n in np.nonzero(fail)[0]:
            a, b = _block(T, rng)
            E[w, a:b, n, :] = True
    return O & E


def mask_modality(ds, O, rng, frac=0.7, base=0.05):
    W, T, N, D = O.shape
    E = rng.random(O.shape) < base
    for w in range(W):
        m = rng.integers(ds.M)
        has = np.nonzero((ds.mod_of == m).any(1))[0]
        fail = has[rng.random(len(has)) < frac]
        if len(fail) == 0:
            fail = has[[rng.integers(len(has))]]
        for n in fail:
            a, b = _block(T, rng)
            E[w, a:b, n, :] |= (ds.mod_of[n] == m)[None, :]
    return O & E


def mask_gaps(ds, O, rng):
    """Hide known values where a randomly chosen raw window of the same network lost them."""
    G = ds.gap_masks
    return O & ~G[rng.integers(len(G), size=len(O))]


def make_eval_mask(ds, O, pattern, rate, seed):
    rng = np.random.default_rng(seed)
    if pattern == "gaps":
        return mask_gaps(ds, O, rng)
    if pattern == "point":
        return mask_point(ds, O, rate, rng)
    if pattern == "node":
        return mask_node(ds, O, rate, rng)
    if pattern == "modality":
        return mask_modality(ds, O, rng, frac=rate)
    raise ValueError(pattern)


def sample_train_mask(ds, O, rng):
    """Pattern-agnostic training mixture used by every learned method."""
    W = O.shape[0]
    E = np.zeros_like(O)
    kinds = ["point", "node", "modality"] if ds.M > 1 else ["point", "node"]
    probs = [0.4, 0.3, 0.3] if ds.M > 1 else [0.5, 0.5]
    choice = rng.choice(len(kinds), size=W, p=probs)
    for k, kind in enumerate(kinds):
        idx = np.nonzero(choice == k)[0]
        if len(idx) == 0:
            continue
        if kind == "point":
            p = rng.uniform(0.1, 0.9, size=(len(idx), 1, 1, 1))
            E[idx] = O[idx] & (rng.random(O[idx].shape) < p)
        elif kind == "node":
            E[idx] = mask_node(ds, O[idx], rng.uniform(0.1, 0.6), rng)
        else:
            E[idx] = mask_modality(ds, O[idx], rng, frac=rng.uniform(0.4, 1.0))
    return E


_MULTI = [("point", 0.5), ("point", 0.8), ("node", 0.3), ("modality", 0.7)]
_SINGLE = [("point", 0.5), ("point", 0.8), ("node", 0.3)]
EVAL_CELLS = {  # main-table cells (pattern, rate)
    "mhealth": _MULTI, "beijing": _MULTI, "pems08": _MULTI, "pemsd7": _SINGLE,
    "opportunity": _MULTI, "london": _MULTI, "kddbj": _MULTI, "pemsbay": _SINGLE, "pemsd7l": _SINGLE,
}
GAP_SETS = ("beijing", "opportunity", "london", "kddbj")     # networks with natural gaps
SWEEP = {"point": [0.2, 0.4, 0.6, 0.8, 0.9], "node": [0.1, 0.3, 0.5, 0.7]}


def eval_cells(name):
    return EVAL_CELLS[name.partition("_t")[0]]


if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or LOADERS):
        ds = load(n)
        print(json.dumps(ds.summary()))
