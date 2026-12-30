from hgm import paths as HP
import numpy as np, torch
from hgm.data import load
from hgm.models.forecaster import BenchMem
from hgm.online import run, FROZEN
from hgm.models.controllers import Ctrl, Zero, EventMemoryController
torch.set_grad_enabled(False); torch.set_num_threads(1)


def experts(data, H, seed, lr=None):
    """Forecasts of policies A, B and C on every origin from the start of the validation period."""
    z, tr, va, end = load(data); zt = torch.tensor(z.T); T1 = end - H + 1
    def ld(k):
        m = BenchMem(L=336, H=H); m.load_state_dict(torch.load(f"{HP.CKPT}/{data}_H{H}_{k}_linear_s{seed}.pt")); m.eval(); return m
    mm, mp = ld("mem"), ld("plain")
    cal = run(mm, zt, tr, va, Ctrl(None, None), keep_eps=True); Ev = cal["E"][H:]
    mu = torch.tensor(np.nanmean(Ev, axis=(0, 2))); sdv = torch.tensor(np.nanstd(Ev, axis=(0, 2)) + 1e-6)
    et = np.nanmean((Ev - mu.numpy()[None, :, None]) / sdv.numpy()[None, :, None], axis=1); u = float(np.nanpercentile(et, 95))
    if lr is None:
        vm = {l: float(np.nanmean(run(mp, zt, tr, va, Zero(None, None), write=False, gd_lr=l)["mse"])) for l in (1e-5, 1e-4, 1e-3)}
        lr = min(vm, key=vm.get)
    Y = {}
    Y["A"] = run(mp, zt, tr, T1, Zero(None, None), write=False, gd_lr=lr, keep_yhat=True)["Y"]
    Y["B"] = run(mm, zt, tr, T1, EventMemoryController(mu, sdv, u, arbitrate=False, **FROZEN), gd_lr=lr, keep_yhat=True)["Y"]
    Y["C"] = run(mm, zt, tr, T1, EventMemoryController(mu, sdv, u, arbitrate=False, **FROZEN), keep_yhat=True)["Y"]
    tgt = np.stack([z[t:t + H].T for t in range(tr, T1)])
    return Y, tgt, tr, va, T1, lr


def gate(Y, tgt, H, names, par, nval=None):
    """Discounted Hedge over the policies in names (half-life 2000 origins) on losses revealed H origins later.
    With nval, losses are scaled by the mean loss of names[0] over the first nval origins."""
    n, B, _ = tgt.shape; K = len(names)
    L = np.stack([((Y[k] - tgt) ** 2).mean(2) for k in names])
    if nval is not None: L = L / (L[0, H:nval - H].mean(0)[None, None] + 1e-12)
    out = np.empty((n, B, H)); w_hist = np.zeros((n, B)); cum = np.zeros((K, B)); lam = 0.5 ** (1 / 2000)
    for i in range(n):
        o = i - H
        if o >= 0: cum = lam * cum + L[:, o]
        if i <= H:
            wt = np.zeros((K, B)); wt[0] = 1
        else:
            wt = np.exp(-par * (cum - cum.min(0))); wt /= wt.sum(0)
        out[i] = np.einsum("kb,kbh->bh", wt, np.stack([Y[k][i] for k in names]))
        w_hist[i] = 1 - wt[0]
    return out, w_hist
