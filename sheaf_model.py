"""SheafImpute: learned space-time cellular sheaf GMRF with temporal refinement.

Notation (one window):  x in R^{T x N x D} (padded node stalks).
  spatial edge e=(u,v):  (delta x)_e,t = F_v,e x_v,t - F_u,e x_u,t     in R^K   (edge stalk)
  temporal lag l       :  (delta_l x)_v,t = x_v,t+l - A_v,l x_v,t      in R^D
  energy  = sum_e,t |W_e^1/2 delta|^2 + sum_l,v,t |U_v,l^1/2 delta_l|^2 + sum tau |x|^2
  Q (precision of the GMRF prior) is the Hessian of that energy (a space-time sheaf Laplacian + ridge).
Posterior given observed entries o: mean solves Q_mm z = -Q_mo y_o (batched preconditioned CG);
marginal variances use perturbation sampling with Rao-Blackwellised estimation.
Gradients w.r.t. the sheaf parameters use the implicit adjoint: dL/dtheta = d/dtheta [-<lambda, Q(theta) xhat>],
lambda = Q_mm^{-1} dL/dz.
"""
import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

DT = torch.float32


def isp(x):  # inverse softplus
    return math.log(math.expm1(x)) if x < 20 else x


class SheafGMRF(nn.Module):
    def __init__(self, ds, lags=(1, 2, 4), learn_maps=True, learn_tmaps=True, learn_weights=True,
                 identity_edges_only=False, same_type=False, init_tau=0.05, tw=(1.0, 0.3, 0.1)):
        super().__init__()
        N, D, K = ds.N, ds.D, ds.K
        self.N, self.D, self.K, self.T = N, D, K, ds.T
        self.lags = tuple(lags)
        src = torch.tensor(ds.edges[:, 0]); dst = torch.tensor(ds.edges[:, 1])
        self.register_buffer("src", src); self.register_buffer("dst", dst)
        E = len(ds.edges)
        valid = torch.tensor(ds.valid, dtype=DT)                    # (N, D)
        self.register_buffer("valid", valid)
        P = torch.zeros(N, K, D)
        for n in range(N):
            for d, s in enumerate(ds.node_slots[n]):
                P[n, s, d] = 1.0
        has = P.sum(2) > 0                                          # (N, K) node has slot
        match = (has[src] & has[dst]).to(DT)                        # (E, K)
        self.register_buffer("match", match)
        Fs0 = P[src] * match[:, :, None]
        Fd0 = P[dst] * match[:, :, None]
        self.register_buffer("Fs0", Fs0); self.register_buffer("Fd0", Fd0)
        # rows allowed to be non-zero
        rowmask = match if identity_edges_only else torch.ones(E, K)
        self.register_buffer("rowmask", rowmask)
        # same_type: each edge row reads only the channel of its own type, and lag maps are diagonal
        self.same_type = same_type
        self.register_buffer("Ps", P[src]); self.register_buffer("Pd", P[dst])
        self.learn_maps = learn_maps
        if learn_maps:
            self.Fs = nn.Parameter(Fs0.clone()); self.Fd = nn.Parameter(Fd0.clone())
        w0 = torch.tensor(ds.edge_w, dtype=DT)[:, None].expand(E, K).clone()
        w0 = torch.where(match > 0, w0, torch.full_like(w0, 0.05))
        self.w_raw = nn.Parameter(torch.log(torch.expm1(w0.clamp_min(1e-3))), requires_grad=learn_weights)
        # temporal maps and weights
        self.learn_tmaps = learn_tmaps
        eye = torch.eye(D)[None].expand(N, D, D).clone() * valid[:, :, None] * valid[:, None, :]
        self.register_buffer("A0", eye)
        if learn_tmaps:
            self.A = nn.ParameterList([nn.Parameter(eye.clone()) for _ in self.lags])
        self.u_raw = nn.ParameterList([nn.Parameter(torch.full((N, D), isp(tw[i] if i < len(tw) else 0.05)),
                                                    requires_grad=learn_weights) for i, _ in enumerate(self.lags)])
        self.tau_raw = nn.Parameter(torch.full((N, D), isp(init_tau)), requires_grad=learn_weights)
        # prior mean of each channel, learned where long gaps make the training means refer to different periods
        self.mean = nn.Parameter(torch.zeros(N, D), requires_grad=learn_maps and getattr(ds, "learn_mean", False))

    # ---------------- parameters -------------------------------------------------
    def maps(self):
        cm = self.valid
        if self.learn_maps:
            Fs = self.Fs * self.rowmask[:, :, None] * cm[self.src][:, None, :]
            Fd = self.Fd * self.rowmask[:, :, None] * cm[self.dst][:, None, :]
            if self.same_type:
                Fs, Fd = Fs * self.Ps, Fd * self.Pd
        else:
            Fs, Fd = self.Fs0, self.Fd0
        return Fs, Fd

    def tmaps(self):
        if self.learn_tmaps:
            vm = self.valid[:, :, None] * self.valid[:, None, :]
            if self.same_type:
                vm = vm * torch.eye(self.D)[None]
            return [a * vm for a in self.A]
        return [self.A0 for _ in self.lags]

    def weights(self):
        W = Fnn.softplus(self.w_raw)
        U = [Fnn.softplus(u) for u in self.u_raw]
        tau = Fnn.softplus(self.tau_raw) + 1e-4
        return W, U, tau

    def shrink_penalty(self):
        p = 0.0
        if self.learn_maps:
            Fs, Fd = self.maps()
            p = p + ((Fs - self.Fs0) ** 2).sum() + ((Fd - self.Fd0) ** 2).sum()
        if self.learn_tmaps:
            for a in self.tmaps():
                p = p + ((a - self.A0) ** 2).sum()
        return p

    # ---------------- operators --------------------------------------------------
    # Internal layout: xn (N, D, B, T) contiguous -> spatial work is a batched matmul over edges.
    def pack(self):
        Fs, Fd = self.maps(); W, U, tau = self.weights(); A = self.tmaps()
        return dict(Fs=Fs, Fd=Fd, W=W, U=U, tau=tau, A=A, mean=self.mean * self.valid)

    @staticmethod
    def to_int(x):
        return x.permute(2, 3, 0, 1).contiguous()

    @staticmethod
    def to_ext(xn):
        return xn.permute(2, 3, 0, 1).contiguous()

    def _cob(self, xn, P):
        N, D, B, T = xn.shape
        xf = xn.view(N, D, B * T)
        ds_ = torch.bmm(P["Fd"], xf[self.dst]) - torch.bmm(P["Fs"], xf[self.src])       # (E,K,BT)
        dts = []
        for l, A in zip(self.lags, P["A"]):
            if l >= T:
                dts.append(None); continue
            prev = xn[..., :-l].reshape(N, D, B * (T - l))
            dts.append(xn[..., l:] - torch.bmm(A, prev).view(N, D, B, T - l))
        return ds_, dts

    def _cobT(self, rs, rts, P, shape):
        N, D, B, T = shape
        out = torch.zeros(N, D, B * T, dtype=rs.dtype)
        out.index_add_(0, self.dst, torch.bmm(P["Fd"].transpose(1, 2), rs))
        out.index_add_(0, self.src, -torch.bmm(P["Fs"].transpose(1, 2), rs))
        out = out.view(N, D, B, T)
        for l, A, r in zip(self.lags, P["A"], rts):
            if r is None:
                continue
            out[..., l:] += r
            back = torch.bmm(A.transpose(1, 2), r.reshape(N, D, B * (T - l))).view(N, D, B, T - l)
            out[..., :-l] -= back
        return out

    def _assemble(self, P):
        """Sparse matrices of one precision product, assembled once per parameter set (solves only)."""
        N, D = self.N, self.D
        k = torch.nonzero(self.valid.reshape(-1)).ravel()
        pos = torch.full((N * D,), -1, dtype=torch.long); pos[k] = torch.arange(len(k))
        nd = torch.arange(N)

        def csr(blocks):                       # blocks: list of (row nodes, column nodes, (n, D, D) values)
            r, c, v = [], [], []
            for a, b, B in blocks:
                i = (a[:, None, None] * D + torch.arange(D)[None, :, None]).expand_as(B)
                j = (b[:, None, None] * D + torch.arange(D)[None, None, :]).expand_as(B)
                ok = (pos[i] >= 0) & (pos[j] >= 0) & (B != 0)
                r.append(pos[i][ok]); c.append(pos[j][ok]); v.append(B[ok])
            M = torch.sparse_coo_tensor(torch.stack([torch.cat(r), torch.cat(c)]), torch.cat(v), (len(k), len(k)))
            return M.coalesce().to_sparse_csr()

        def spatial(W, ridge):
            Fs, Fd = P["Fs"], P["Fd"]
            g = torch.diag_embed(ridge)
            g = g.index_add(0, self.dst, torch.einsum("ekd,ek,ekf->edf", Fd, W, Fd))
            g = g.index_add(0, self.src, torch.einsum("ekd,ek,ekf->edf", Fs, W, Fs))
            off = -torch.einsum("ekd,ek,ekf->edf", Fd, W, Fs)
            return g, [(self.dst, self.src, off), (self.src, self.dst, off.transpose(1, 2))]

        g, off = spatial(P["W"], P["tau"])
        lags = []
        for l, A, U in zip(self.lags, P["A"], P["U"]):
            UA = U[:, :, None] * A
            AUA = A.transpose(1, 2) @ UA
            g = g + torch.diag_embed(U) + AUA
            lags.append((l, U.reshape(-1)[k][:, None, None], csr([(nd, nd, AUA)]), csr([(nd, nd, UA)]),
                         csr([(nd, nd, UA.transpose(1, 2))])))
        out = dict(k=k, Q=csr([(nd, nd, g)] + off), lags=lags)
        if "Wc" in P:
            g, off = spatial(P["Wc"], P["kappa"])
            out["Qc"] = csr([(nd, nd, g)] + off)
        return out

    def _fast(self, P, T):
        if max(self.lags) >= T:
            return None
        if "_asm" not in P:
            P["_asm"] = self._assemble(P)
        return P["_asm"]

    def _Qmv_fast(self, xn, a):
        N, D, B, T = xn.shape
        x = xn.reshape(N * D, B * T)[a["k"]]
        C = len(x)
        y = (a["Q"] @ x).view(C, B, T)
        x = x.view(C, B, T)
        for l, U, AUA, UA, UAt in a["lags"]:
            y[..., :l] -= U * x[..., :l]
            y[..., T - l:] -= (AUA @ x[..., T - l:].reshape(C, -1)).view(C, B, l)
            y[..., l:] -= (UA @ x[..., :-l].reshape(C, -1)).view(C, B, T - l)
            y[..., :-l] -= (UAt @ x[..., l:].reshape(C, -1)).view(C, B, T - l)
        out = torch.zeros(N * D, B * T, dtype=xn.dtype)
        out[a["k"]] = y.view(C, B * T)
        return out.view(N, D, B, T)

    def _Qmv(self, xn, P):
        if not torch.is_grad_enabled():
            a = self._fast(P, xn.shape[-1])
            if a is not None:
                return self._Qmv_fast(xn, a)
        ds_, dts = self._cob(xn, P)
        rs = ds_ * P["W"][:, :, None]
        rts = [None if d is None else d * u[:, :, None, None] for d, u in zip(dts, P["U"])]
        return self._cobT(rs, rts, P, xn.shape) + P["tau"][:, :, None, None] * xn

    def Qmv(self, x, P):
        """External layout (B,T,N,D)."""
        return self.to_ext(self._Qmv(self.to_int(x), P))

    def Qdiag(self, P, T):
        """Diagonal of Q in internal layout (N, D, 1, T)."""
        N, D = self.N, self.D
        sp = torch.zeros(N, D)
        sp.index_add_(0, self.dst, torch.einsum("ek,ekd->ed", P["W"], P["Fd"] ** 2))
        sp.index_add_(0, self.src, torch.einsum("ek,ekd->ed", P["W"], P["Fs"] ** 2))
        dg = (sp + P["tau"])[:, :, None].expand(N, D, T).clone()
        for l, A, u in zip(self.lags, P["A"], P["U"]):
            if l >= T:
                continue
            dg[..., l:] += u[:, :, None]
            dg[..., :-l] += torch.einsum("ni,nid->nd", u, A ** 2)[:, :, None]
        return dg[:, :, None, :]

    def _noise(self, P, shape, gen=None):
        N, D, B, T = shape
        E, K = P["W"].shape
        rs = torch.randn(E, K, B * T, generator=gen) * P["W"].sqrt()[:, :, None]
        rts = []
        for l, u in zip(self.lags, P["U"]):
            if l >= T:
                rts.append(None); continue
            rts.append(torch.randn(N, D, B, T - l, generator=gen) * u.sqrt()[:, :, None, None])
        return self._cobT(rs, rts, P, shape) + torch.randn(shape, generator=gen) * P["tau"].sqrt()[:, :, None, None]

    # ---------------- linear system abstraction (internal layout) ----------------------
    # Base model: unknowns are the missing entries of x.  Subclasses may augment the state.
    def _op(self, u, P):
        return self._Qmv(u, P)

    def _sysdiag(self, P, T):
        return self.Qdiag(P, T)

    def _sysnoise(self, P, shape, gen):
        return self._noise(P, shape, gen)

    def _lift(self, xn):                 # full system state from an x tensor (N,D,B,T)
        return xn

    def _umask(self, m):                 # unknown mask of the system
        return m

    def _xpart(self, u):
        return u

    @torch.no_grad()
    def _cg(self, b, m, P, dg, iters=600, tol=1e-5, make_op=None):
        """Solve A_mm z = b on the unknown set m, batched over dim 2.

        make_op(idx) returns the system operator for the windows idx (None: all).  Windows that have
        converged leave the batch, so a few difficult windows do not hold back the others."""
        if make_op is None:
            make_op = lambda idx: (lambda v: self._op(v, P))
        sub = lambda t, i: t if t.shape[2] == 1 else t[:, :, i]
        red = lambda a: a.sum((0, 1, 3))
        out = torch.zeros_like(b)
        live = torch.arange(b.shape[2])
        op, Minv = make_op(None), m / dg
        x, r = torch.zeros_like(b), b.clone()
        z = Minv * r
        p = z.clone()
        rz = red(r * z)
        bn = red(b * b).sqrt().clamp_min(1e-12)
        total = 0
        for it in range(iters):
            Ap = m * op(p)
            alpha = rz / red(p * Ap).clamp_min(1e-30)
            x += alpha[None, None, :, None] * p
            r -= alpha[None, None, :, None] * Ap
            total += len(live)
            open_ = red(r * r).sqrt() / bn >= tol
            n = int(open_.sum())
            if n == 0:
                break
            z = Minv * r
            rz_new = red(r * z)
            beta = rz_new / rz.clamp_min(1e-30)
            p = z + beta[None, None, :, None] * p
            rz = rz_new
            if n <= 0.7 * len(live) and it % 5 == 4:
                done = torch.nonzero(~open_).ravel(); keep = torch.nonzero(open_).ravel()
                out[:, :, live[done]] = x[:, :, done]
                live = live[keep]
                x, r, p = x[:, :, keep], r[:, :, keep], p[:, :, keep]
                m, Minv, rz, bn = sub(m, keep), sub(Minv, keep), rz[keep], bn[keep]
                op = make_op(live)
        out[:, :, live] = x
        self.last_iters = total / b.shape[2]                # average number of iterations per system
        return out

    @staticmethod
    def detach_pack(P):
        return {k: (v.detach() if torch.is_tensor(v) else [a.detach() for a in v]) for k, v in P.items() if k != "_asm"}

    @torch.no_grad()
    def _solve_mean(self, y, obs, Pd, iters=600, tol=1e-5):
        yn = self.to_int(y) - Pd["mean"][:, :, None, None]; on = self.to_int(obs)
        m = self.valid[:, :, None, None] * (1 - on)
        wo = self._lift(yn * on)
        mu = self._umask(m)
        b = -mu * self._op(wo, Pd)
        dg = self._sysdiag(Pd, y.shape[1])
        z = self._cg(b, mu, Pd, dg, iters=iters, tol=tol)
        w = wo + mu * z
        return w, mu, m, dg

    def posterior_mean(self, y, obs, P=None, iters=600, tol=1e-5):
        """y (B,T,N,D) values (anything at unobserved), obs float mask (1=observed & valid)."""
        if P is None:
            P = self.pack()
        Pd = self.detach_pack(P)
        w, mu, m, dg = self._solve_mean(y, obs, Pd, iters, tol)
        return self.to_ext(self._xpart(w) + Pd["mean"][:, :, None, None]), self.to_ext(m), Pd, dg

    def train_surrogate(self, X, obs, Ef, P, tol=1e-5):
        """Returns (loss, surrogate) where d surrogate/d theta = d loss/d theta (implicit adjoint)."""
        Pd = self.detach_pack(P)
        w, mu, m, dg = self._solve_mean(X, obs, Pd, tol=tol)
        xh = self.to_ext(self._xpart(w) + Pd["mean"][:, :, None, None]).requires_grad_(True)
        loss = ((xh - X) ** 2 * Ef).sum() / Ef.sum().clamp_min(1)
        g = torch.autograd.grad(loss, xh)[0]
        g_sys = self._lift(self.to_int(g)) * mu
        lam = self._cg(g_sys, mu, Pd, dg, tol=tol)
        if self.mean.requires_grad:             # observed part of the state depends on the mean
            on = self.to_int(obs)
            w = w.detach() * (1 - on) + (self.to_int(X) - P["mean"][:, :, None, None]) * on
        surrogate = -(lam * self._op(w, P)).sum()
        if self.mean.requires_grad:
            surrogate = surrogate + (self.to_int(g) * m * P["mean"][:, :, None, None]).sum()
        return loss.detach(), surrogate

    @torch.no_grad()
    def posterior_var(self, obs, P=None, S=16, iters=600, tol=1e-3, seed=0):
        """Rao-Blackwellised Monte-Carlo marginal variances of x_m | x_o (unit scale)."""
        if P is None:
            P = self.pack()
        Pd = self.detach_pack(P)
        gen = torch.Generator().manual_seed(seed)
        on = self.to_int(obs)
        N, D, B, T = on.shape
        m = self.valid[:, :, None, None] * (1 - on)
        mu = self._umask(m)
        dg = self._sysdiag(Pd, T)
        muS = mu.repeat(1, 1, S, 1)
        rhs = muS * self._sysnoise(Pd, muS.shape, gen)
        z = self._cg(rhs, muS, Pd, dg, iters=iters, tol=tol)
        Az = muS * self._op(muS * z, Pd)
        cm = (Az - dg * z) / dg
        Ts = muS.shape[-1]
        acc = (cm ** 2).view(N, D, S, B, Ts).mean(2)
        var = mu * (1.0 / dg + acc)
        return self.to_ext(self._xpart(var)) * self.to_ext(m)


class LevelSheafGMRF(SheafGMRF):
    """Two-scale sheaf GMRF: x = 1 c + s.

    s : space-time sheaf GMRF (within-window dynamics, precision Q_s)
    c : per-window channel level with a spatial sheaf GMRF prior (same restriction maps,
        own edge weights W_c, ridge kappa), precision Q_c.
    Solved in the (s_m, c) parametrisation: observed entries fix s_o = y_o - c, so the level
    direction is a coordinate direction and Jacobi-preconditioned CG stays well conditioned.
    """

    def __init__(self, ds, init_kappa=0.02, wc_scale=1.0, **kw):
        super().__init__(ds, **kw)
        E = len(ds.edges)
        w0 = torch.tensor(ds.edge_w, dtype=DT)[:, None].expand(E, self.K).clone() * wc_scale
        w0 = torch.where(self.match > 0, w0, torch.full_like(w0, 0.05))
        self.wc_raw = nn.Parameter(torch.log(torch.expm1(w0.clamp_min(1e-3))))
        self.kappa_raw = nn.Parameter(torch.full((self.N, self.D), isp(init_kappa)))

    def pack(self):
        P = super().pack()
        P["Wc"] = Fnn.softplus(self.wc_raw)
        P["kappa"] = Fnn.softplus(self.kappa_raw) + 1e-4
        return P

    def _Qc(self, c, P):
        if not torch.is_grad_enabled() and "_asm" in P:
            N, D, B, _ = c.shape
            a = P["_asm"]
            out = torch.zeros(N * D, B, dtype=c.dtype)
            out[a["k"]] = a["Qc"] @ c.reshape(N * D, B)[a["k"]]
            return out.view(N, D, B, 1)
        Pc = dict(Fs=P["Fs"], Fd=P["Fd"], W=P["Wc"], U=[], tau=P["kappa"], A=[])
        ds_, _ = self._cob(c, Pc)
        rs = ds_ * Pc["W"][:, :, None]
        return self._cobT(rs, [], Pc, c.shape) + Pc["tau"][:, :, None, None] * c

    # energy gradient wrt unknowns u=(s_m, c) given data y (zero -> Hessian matvec)
    def _gradE(self, u, yo, o, m, P):
        s, c = u[..., :-1], u[..., -1:]
        sf = m * s + o * (yo - c)
        r = self._Qmv(sf, P)
        return torch.cat([m * r, -(o * r).sum(-1, keepdim=True) + self._Qc(c, P)], -1)

    def _make_op(self, o, m, P):
        def make(idx):
            oi, mi = (o, m) if idx is None else (o[:, :, idx], m[:, :, idx])
            zero = torch.zeros(1)
            return lambda v: self._gradE(v, zero, oi, mi, P)
        return make

    def _diag_sys(self, P, o, m):
        N, D, B, T = o.shape
        dx = self.Qdiag(P, T).expand(N, D, B, T)
        # exact diagonal of the c-block: 1_o^T Q_s 1_o (per channel) + diag(Q_c)
        sp = torch.zeros(N, D)
        sp.index_add_(0, self.dst, torch.einsum("ek,ekd->ed", P["W"], P["Fd"] ** 2))
        sp.index_add_(0, self.src, torch.einsum("ek,ekd->ed", P["W"], P["Fs"] ** 2))
        spc = torch.zeros(N, D)
        spc.index_add_(0, self.dst, torch.einsum("ek,ekd->ed", P["Wc"], P["Fd"] ** 2))
        spc.index_add_(0, self.src, torch.einsum("ek,ekd->ed", P["Wc"], P["Fs"] ** 2))
        no = o.sum(-1)                                                    # (N,D,B)
        dc = no * (sp + P["tau"])[:, :, None] + (spc + P["kappa"])[:, :, None]
        for l, A, u in zip(self.lags, P["A"], P["U"]):
            if l >= T:
                continue
            a2 = torch.einsum("ni,nid->nd", u, A ** 2)                    # sum_i U_i A_id^2
            add = (o[..., l:].sum(-1) * u[:, :, None] + o[..., :-l].sum(-1) * a2[:, :, None]
                   - 2 * (o[..., l:] * o[..., :-l]).sum(-1) * (u * torch.diagonal(A, dim1=1, dim2=2))[:, :, None])
            dc = dc + add
        return torch.cat([torch.where(m > 0, dx, torch.ones_like(dx)), dc[..., None]], -1)

    def _solve(self, y, obs, Pd, iters=600, tol=1e-5):
        yn = self.to_int(y); o = self.to_int(obs)
        m = self.valid[:, :, None, None] * (1 - o)
        yo = (yn - Pd["mean"][:, :, None, None]) * o
        mu = torch.cat([m, self.valid[:, :, None, None].expand_as(m[..., :1])], -1)
        zero = torch.zeros_like(mu)
        b = -mu * self._gradE(zero, yo, o, m, Pd)
        dg = self._diag_sys(Pd, o, m)
        op = self._make_op(o, m, Pd)
        u = self._cg(b, mu, Pd, dg, iters=iters, tol=tol, make_op=op)
        return u, yo, o, m, mu, dg, op

    def _x_of(self, u, yo, o, m, mean):
        return yo + m * (u[..., :-1] + u[..., -1:]) + mean[:, :, None, None]

    def posterior_mean(self, y, obs, P=None, iters=600, tol=1e-5):
        if P is None:
            P = self.pack()
        Pd = self.detach_pack(P)
        with torch.no_grad():
            u, yo, o, m, mu, dg, op = self._solve(y, obs, Pd, iters, tol)
            xhat = self._x_of(u, yo, o, m, Pd["mean"])
        self.last_level = self.to_ext(u[..., -1:].expand_as(m) * self.valid[:, :, None, None])
        return self.to_ext(xhat), self.to_ext(m), Pd, dg

    def train_surrogate(self, X, obs, Ef, P, tol=1e-5):
        Pd = self.detach_pack(P)
        with torch.no_grad():
            u, yo, o, m, mu, dg, op = self._solve(X, obs, Pd, tol=tol)
        xh = self.to_ext(self._x_of(u, yo, o, m, Pd["mean"])).requires_grad_(True)
        loss = ((xh - X) ** 2 * Ef).sum() / Ef.sum().clamp_min(1)
        gx = self.to_int(torch.autograd.grad(loss, xh)[0]) * m
        g = torch.cat([gx, gx.sum(-1, keepdim=True)], -1) * mu
        lam = self._cg(g, mu, Pd, dg, tol=tol, make_op=op)
        if self.mean.requires_grad:
            yo = (self.to_int(X) - P["mean"][:, :, None, None]) * o
        surrogate = -(lam * self._gradE(u, yo, o, m, P)).sum()
        if self.mean.requires_grad:
            surrogate = surrogate + (gx * P["mean"][:, :, None, None]).sum()
        return loss.detach(), surrogate

    @torch.no_grad()
    def posterior_var(self, obs, P=None, S=16, iters=600, tol=1e-3, seed=0):
        if P is None:
            P = self.pack()
        Pd = self.detach_pack(P)
        gen = torch.Generator().manual_seed(seed)
        o = self.to_int(obs)
        N, D, B, T = o.shape
        oS = o.repeat(1, 1, S, 1)
        m = self.valid[:, :, None, None] * (1 - oS)
        mu = torch.cat([m, self.valid[:, :, None, None].expand_as(m[..., :1])], -1)
        dg = self._diag_sys(Pd, oS, m)
        op = self._make_op(oS, m, Pd)
        # rhs with covariance = system matrix:  T^T blkdiag(Q_s, Q_c) eta
        eta_s = self._noise(Pd, (N, D, B * S, T), gen)
        E_, K = Pd["Wc"].shape
        rs = torch.randn(E_, K, B * S, generator=gen) * Pd["Wc"].sqrt()[:, :, None]
        eta_c = self._cobT(rs, [], dict(Fs=Pd["Fs"], Fd=Pd["Fd"], A=[]), (N, D, B * S, 1)) + \
            torch.randn(N, D, B * S, 1, generator=gen) * Pd["kappa"].sqrt()[:, :, None, None]
        rhs = mu * torch.cat([m * eta_s, -(oS * eta_s).sum(-1, keepdim=True) + eta_c], -1)
        z = self._cg(rhs, mu, Pd, dg, iters=iters, tol=tol, make_op=op)
        zs, zc = z[..., :-1], z[..., -1:]
        zx = m * (zs + zc)
        sf = m * zs - oS * zc                      # = x - 1c in the homogeneous problem
        r = self._Qmv(sf, Pd)
        dq = self.Qdiag(Pd, T)
        cm = (m * r - dq * zx) / dq
        acc = (cm ** 2).view(N, D, S, B, T).mean(2)
        mm = self.valid[:, :, None, None] * (1 - o)
        var = mm * (1.0 / dq + acc)
        return self.to_ext(var)


# ======================================================================================
class Refiner(nn.Module):
    """Graph-temporal residual refiner on top of the GMRF posterior.

    Per node, shared weights: input [mean, log-std, observed-mask] of the node's D slots + node
    embedding; dilated temporal convolutions; one-hop graph mixing after each block.  Outputs a
    residual for the mean and a log-scale correction for the posterior std.
    """

    def __init__(self, ds, hidden=64, dil=(1, 2, 4, 8), emb=8, graph_mix=True, dropout=0.1):
        super().__init__()
        N, D = ds.N, ds.D
        self.N, self.D = N, D
        self.emb = nn.Parameter(torch.randn(N, emb) * 0.1)
        self.inp = nn.Conv1d(3 * D + emb, hidden, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Linear(hidden, hidden) for _ in dil]) if graph_mix else None
        self.norms = nn.ModuleList([nn.GroupNorm(1, hidden) for _ in dil])
        self.out = nn.Conv1d(hidden, 2 * D, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.drop = nn.Dropout(dropout)
        A = torch.tensor(ds.adj, dtype=DT)
        A = A + torch.eye(N) * 0
        deg = A.sum(1, keepdim=True).clamp_min(1e-6)
        self.register_buffer("Ahat", A / deg)
        self.register_buffer("valid", torch.tensor(ds.valid, dtype=DT))

    def forward(self, mu, logsd, obs, nodes=None):
        # tensors (B,T,N',D); `nodes` selects a node subset (shared per-node weights allow subsampling)
        B, T, N, D = mu.shape
        emb = self.emb if nodes is None else self.emb[nodes]
        valid = self.valid if nodes is None else self.valid[nodes]
        if self.mix is not None:
            A = self.Ahat if nodes is None else self.Ahat[nodes][:, nodes]
            A = A / A.sum(1, keepdim=True).clamp_min(1e-6)
        x = torch.cat([mu, logsd * (1 - obs), obs], -1)                       # (B,T,N,3D)
        x = torch.cat([x, emb[None, None].expand(B, T, N, -1)], -1)
        x = x.permute(0, 2, 3, 1).reshape(B * N, -1, T)
        h = self.inp(x)
        for i, c in enumerate(self.convs):
            r = Fnn.gelu(self.norms[i](c(h)))
            if self.mix is not None:
                hn = r.view(B, N, -1, T)
                agg = torch.einsum("nm,bmht->bnht", A, hn).permute(0, 1, 3, 2)
                r = r + self.mix[i](agg).permute(0, 1, 3, 2).reshape(B * N, -1, T)
            h = h + self.drop(r)
        o = self.out(h).view(B, N, 2 * D, T).permute(0, 3, 1, 2)
        delta, s = o[..., :D], o[..., D:]
        return delta * valid, s.clamp(-3, 3) * valid
