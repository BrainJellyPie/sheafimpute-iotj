"""Classical imputation baselines operating on channel-flat windows (W,T,C)."""
import numpy as np
from scipy.stats import norm


def linear_interp(Xf, obs):
    """Per-channel linear interpolation inside each window; edges held; empty -> 0 (train mean)."""
    W, T, C = Xf.shape
    out = np.zeros_like(Xf)
    t = np.arange(T)
    for w in range(W):
        for c in range(C):
            o = obs[w, :, c]
            if o.sum() == 0:
                continue
            out[w, :, c] = np.interp(t, t[o], Xf[w, o, c])
    return out


def softimpute(Xf, obs, lam, iters=100, rank_cap=None, tol=1e-4):
    """SoftImpute (Mazumder et al. 2010) on the stacked (W*T, C) matrix."""
    W, T, C = Xf.shape
    M = Xf.reshape(-1, C).astype(np.float64)
    O = obs.reshape(-1, C)
    Z = np.where(O, M, 0.0)
    for it in range(iters):
        A = np.where(O, M, Z)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        s = np.maximum(s - lam, 0)
        k = (s > 0).sum()
        Zn = (U[:, :k] * s[:k]) @ Vt[:k]
        d = np.linalg.norm(Zn - Z) / max(np.linalg.norm(Z), 1e-9)
        Z = Zn
        if d < tol:
            break
    return np.where(O, M, Z).reshape(W, T, C).astype(np.float32)


class GaussCond:
    """Spatial-only Gaussian conditional: empirical (ridge-shrunk) covariance over channels."""

    def __init__(self, Xf_tr, obs_tr, ridge=1e-2):
        X = Xf_tr.reshape(-1, Xf_tr.shape[-1]).astype(np.float64)
        O = obs_tr.reshape(-1, Xf_tr.shape[-1]).astype(np.float64)
        Xc = X * O
        cnt = O.T @ O
        self.mu = (Xc.sum(0) / np.maximum(O.sum(0), 1))
        Xz = (X - self.mu) * O
        S = (Xz.T @ Xz) / np.maximum(cnt, 1)
        d = np.sqrt(np.clip(np.diag(S), 1e-6, None))
        R = S / d[:, None] / d[None]
        w, V = np.linalg.eigh(R)
        if w[0] < 0:                    # pairwise estimates with many gaps need not be a covariance matrix
            R = (V * np.maximum(w, 0)) @ V.T
            q = np.sqrt(np.diag(R)); R = R / q[:, None] / q[None]
        R = (1 - ridge) * R + ridge * np.eye(len(d))
        self.S = R * d[:, None] * d[None]

    def predict(self, Xf, obs, return_std=False):
        W, T, C = Xf.shape
        X = Xf.reshape(-1, C).astype(np.float64)
        O = obs.reshape(-1, C)
        out = np.tile(self.mu, (len(X), 1))
        std = np.tile(np.sqrt(np.diag(self.S)), (len(X), 1))
        # group rows by identical mask pattern for speed
        keys = np.packbits(O, axis=1)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        for g in range(inv.max() + 1):
            rows = np.nonzero(inv == g)[0]
            o = O[rows[0]]
            m = ~o
            if m.sum() == 0:
                out[rows] = X[rows]; std[rows] = 0; continue
            if o.sum() == 0:
                continue
            Soo = self.S[np.ix_(o, o)]; Smo = self.S[np.ix_(m, o)]
            K = np.linalg.solve(Soo, Smo.T).T                 # (m, o)
            out[np.ix_(rows, np.nonzero(m)[0])] = self.mu[m] + (X[np.ix_(rows, np.nonzero(o)[0])] - self.mu[o]) @ K.T
            out[np.ix_(rows, np.nonzero(o)[0])] = X[np.ix_(rows, np.nonzero(o)[0])]
            cv = np.diag(self.S[np.ix_(m, m)]) - np.einsum("ij,ij->i", K, Smo)
            std[np.ix_(rows, np.nonzero(m)[0])] = np.sqrt(np.clip(cv, 1e-8, None))
            std[np.ix_(rows, np.nonzero(o)[0])] = 0
        out = out.reshape(W, T, C).astype(np.float32)
        if return_std:
            return out, std.reshape(W, T, C).astype(np.float32)
        return out
