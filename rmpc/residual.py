"""Residual MLP d_theta(x, tau) -> Delta x and its training loop."""
import numpy as np
import torch
import torch.nn as nn
from .dynamics import TorchResidual


class MLP(nn.Module):
    def __init__(self, n_in=21, n_out=14, hidden=(128, 128)):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]   # smooth -> well-behaved Jacobians
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


def train_residual(data, val_frac=0.15, epochs=150, batch=512, lr=2e-3, wd=1e-6,
                   hidden=(128, 128), seed=0, verbose=True, use_ctx=False, input_noise=0.0,
                   jac_reg=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Z = np.concatenate([data["x"], data["tau"]] + ([data["ctx"]] if use_ctx else []), 1)
    Y = data["dx"]
    episode = data["episode"]
    ids = rng.permutation(np.unique(episode))
    if len(ids) < 2 or not 0 < val_frac < 1:
        raise ValueError("An episode split requires at least two episodes and 0 < val_frac < 1")
    nv = max(1, int(len(ids) * val_frac))
    validation = np.isin(episode, ids[:nv])
    vi = np.flatnonzero(validation)
    ti = np.flatnonzero(~validation)
    assert not np.intersect1d(episode[ti], episode[vi]).size
    im, isd = Z[ti].mean(0), Z[ti].std(0) + 1e-6
    om, osd = Y[ti].mean(0), Y[ti].std(0) + 1e-9
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    Zt, Yt = T((Z[ti] - im) / isd), T((Y[ti] - om) / osd)
    Zv, Yv = T((Z[vi] - im) / isd), T((Y[vi] - om) / osd)
    net = MLP(Z.shape[1], 14, hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Zt))
        for i in range(0, len(Zt), batch):
            b = perm[i:i + batch]
            zb = Zt[b]
            if input_noise > 0:   # smoothness regularizer (≈ penalty on ||dd/dz||^2)
                zb = zb + input_noise * torch.randn_like(zb)
            if jac_reg > 0:
                zb = zb.clone().requires_grad_(True)
            out = net(zb)
            loss = ((out - Yt[b]) ** 2).mean()
            if jac_reg > 0:  # Hutchinson-style estimate of ||J||_F^2 w.r.t. inputs
                v = torch.randn_like(out)
                g, = torch.autograd.grad((out * v).sum(), zb, create_graph=True)
                loss = loss + jac_reg * (g ** 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            tr = ((net(Zt) - Yt) ** 2).mean().item(); va = ((net(Zv) - Yv) ** 2).mean().item()
        hist.append((tr, va))
        if verbose and (ep % 25 == 0 or ep == epochs - 1):
            print(f"    epoch {ep:3d}  train {tr:.4f}  val {va:.4f} (normalized MSE)")
    with torch.no_grad():
        pred = net(Zv).numpy() * osd + om
    val_rmse_raw = np.sqrt(np.mean((Y[vi]) ** 2, 0))
    val_rmse_res = np.sqrt(np.mean((Y[vi] - pred) ** 2, 0))
    stats = dict(in_mean=im, in_std=isd, out_mean=om, out_std=osd, use_ctx=use_ctx)
    split = dict(train_ids=sorted(ids[nv:].tolist()), val_ids=sorted(ids[:nv].tolist()),
                 train_rows=len(ti), val_rows=len(vi), seed=seed)
    return net, stats, dict(hist=hist, val_rmse_f0=val_rmse_raw, val_rmse_aug=val_rmse_res, split=split)


def save(path, net, stats, hidden=(128, 128)):
    use_ctx = bool(stats.get("use_ctx", False))
    torch.save(dict(state=net.state_dict(), hidden=hidden, use_ctx=use_ctx,
                    ctx_len=int(stats.get("ctx_len", 5)),
                    **{k: torch.as_tensor(v) for k, v in stats.items()
                       if k not in ("use_ctx", "ctx_len")}), path)


def load(path):
    d = torch.load(path, weights_only=False)
    use_ctx = bool(d.get("use_ctx", False))
    n_in = 28 if use_ctx else 21
    net = MLP(n_in, 14, tuple(d["hidden"])); net.load_state_dict(d["state"])
    cls = ContextResidual if use_ctx else TorchResidual
    r = cls(net, d["in_mean"].numpy(), d["in_std"].numpy(),
            d["out_mean"].numpy(), d["out_std"].numpy())
    if use_ctx:
        r.ctx_len = int(d.get("ctx_len", 5))
    return r


class ContextResidual(TorchResidual):
    """d_theta(x, tau, c) where c = mean of recently observed velocity residuals.

    c is held fixed over the MPC horizon (it summarizes the current plant). The
    runner calls observe(x_prev, tau_prev, x) after every real transition.
    """

    def __init__(self, net, *a, f0=None):
        super().__init__(net, *a)
        self.f0 = f0
        self.hist = []
        self.ctx = np.zeros(7)

    def reset(self):
        self.hist, self.ctx = [], np.zeros(7)

    def observe(self, x_prev, tau_prev, x, f0):
        from .data import context_from_history
        self.hist.append((x - f0.step(x_prev, tau_prev))[7:])
        self.ctx = context_from_history(self.hist, getattr(self, "ctx_len", 5))

    def __call__(self, x, tau):
        with self.torch.no_grad():
            z = self.torch.as_tensor(np.concatenate([x, tau, self.ctx]), dtype=self.torch.float64)
            return self._f(z).numpy()

    def jacobian(self, x, tau):
        z = self.torch.as_tensor(np.concatenate([x, tau, self.ctx]), dtype=self.torch.float64)
        J = self.torch.autograd.functional.jacobian(self._f, z).numpy()
        return J[:, :14], J[:, 14:21]
