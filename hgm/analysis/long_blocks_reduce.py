"""Per-origin series behind the H2 gates and H3 (same definitions as hgm/analysis/stats.py), from a saved forecast stream.
They are the input of hgm/analysis/long_blocks.py. usage: python -m hgm.analysis.long_blocks_reduce DATA SEED [H]"""
import math, os, shutil, sys, zipfile
import numpy as np
from hgm import paths as HP
from hgm.data import load

data, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 24
outd = os.path.join(HP.OUT, "reduced"); pol = HP.POLICY; os.makedirs(outd, exist_ok=True)
fn = f"{outd}/{data}_s{seed}.npz"
if os.path.exists(fn): sys.exit()
z, tr, va, end = load(data)
tmp = f"{outd}/tmp_{data}_{seed}_{os.getpid()}"; os.makedirs(tmp)
def mm(path, key):
    with zipfile.ZipFile(path) as Z, Z.open(key + ".npy") as s, open(f"{tmp}/{os.path.basename(path)}{key}.npy", "wb") as d: shutil.copyfileobj(s, d, 1 << 24)
    return np.load(f"{tmp}/{os.path.basename(path)}{key}.npy", mmap_mode="r")
try:
    G = {k: mm(f"{pol}/{data}_H{H}_s{seed}.npz", k) for k in "ABC"}
    P_ = mm(HP.proceed(data, H, seed), "pred")        # (n, H, B)
    n, B, _ = G["A"].shape; nv = va - tr; m = len(P_); warm = 720; te = slice(nv + 720, n - 168 - H)
    def win(t0, k, c): return np.lib.stride_tricks.sliding_window_view(z[t0:t0 + k + H - 1, c], H, axis=0)
    h = {k: 0. for k in ("cr", "ca", "hm", "wr", "wa")}; g = {}
    def add(d, k, v): d[k] = d.get(k, 0.) + v
    q = 0.5 ** (1 / 168)
    def aci(W, aR, cal):
        srt = np.sort(aR[cal] / (W[cal] + 1e-12), 0); nc = len(srt); b, hh = aR.shape[1:]; a = np.full((b, hh), .1); out = np.zeros_like(aR)
        for i in range(n):
            ix = np.clip(np.ceil(np.clip(1 - a, 0, 1) * (nc + 1)).astype(int) - 1, 0, nc - 1)
            out[i] = W[i] * np.take_along_axis(srt, ix[None], 0)[0]; o = i - H
            if o >= 0: a = a + .005 * (.1 - (aR[o] > out[o]).astype(float))
        return out
    ncdf = np.vectorize(lambda t: .5 * math.erfc(-t / math.sqrt(2)))
    for s in range(0, B, 32):
        c = slice(s, min(B, s + 32))
        R = win(tr, n, c) - np.asarray(G["A"][:, c]); aR = np.abs(R); L = (R ** 2).mean(2); b = L.shape[1]; del R
        sig = np.zeros((n, b)); s2 = L[:max(1, nv - H)].mean(0)
        for i in range(n):
            if i >= H: s2 = q * s2 + (1 - q) * L[i - H]
            sig[i] = np.sqrt(s2)
        cal = slice(H, nv - H)
        Ws = np.broadcast_to(np.quantile(aR[cal], .9, axis=0), aR.shape); Wr = sig[..., None] * np.quantile(aR[cal] / sig[cal][..., None], .9, axis=0)[None]
        cs = np.vstack([np.zeros((1, b)), np.cumsum(L.astype(np.float64), 0)]); fut = np.empty((n, b)); fut[:n - 168] = (cs[168:n] - cs[:n - 168]) / 168; fut[n - 168:] = L[-168:].mean(0)
        hm = np.zeros((n, b), bool); hm[te] = fut[te] >= np.quantile(fut[te], .9, axis=0)
        for tag, W0 in (("a", Ws), ("r", Wr)):
            w = aci(W0, aR, cal); cov = (aR <= w).mean(2); wk = (2 * w + 20 * np.clip(aR - w, 0, None)).mean(2)
            h["c" + tag] = h["c" + tag] + (cov * hm).sum(1); h["w" + tag] = h["w" + tag] + wk.sum(1)
        h["hm"] = h["hm"] + hm.sum(1); del aR, Ws, Wr, w
        # ---- H2 gates
        tg = win(va, m, c); P = np.asarray(P_[:, :, c]).transpose(0, 2, 1); lP = ((P - tg) ** 2).mean(2)
        for X in "ABC":
            Y = np.asarray(G[X][nv:nv + m, c]); lX = ((Y - tg) ** 2).mean(2)
            add(g, f"avg_{X}", (((P + Y) / 2 - tg) ** 2).mean(2, dtype=np.float64).sum(1))
            d = lP - lX; nb = m // H; bk = d[:nb * H].reshape(nb, H, b).mean(1); nbr = max(2, (warm + 1) // H - 1); r = np.var(bk[:nbr], axis=0) + 1e-12
            lam = .5 ** (H / 168); neff = (1 + lam) / (1 - lam); mm_ = np.zeros(b); v = r.copy(); em = np.zeros(b); ev = r.copy(); pb = np.zeros((nb, b)); lb = np.zeros((nb, b))
            for k in range(nb):
                v = v + .05 * r; K = v / (v + r); mm_ = mm_ + K * (bk[k] - mm_); v = (1 - K) * v; pb[k] = 1 - ncdf(-mm_ / np.sqrt(v))
                em = lam * em + (1 - lam) * bk[k]; ev = lam * ev + (1 - lam) * (bk[k] - em) ** 2; lb[k] = em - np.sqrt(ev / neff)
            ki = (np.arange(m) + 1) // H - 2; ok = (ki >= 0)[:, None]; p = np.where(ok, pb[np.maximum(ki, 0)], 0.); l = np.where(ok, lb[np.maximum(ki, 0)] > 0, False)
            LL = np.stack([lP, lX]); LL = LL / (LL[0, H:warm - H].mean(0)[None, None] + 1e-12); cum = np.zeros((2, b)); wh = np.zeros((m, b)); dec = .5 ** (1 / 2000)
            for i in range(m):
                if i >= H: cum = dec * cum + LL[:, i - H]
                if i > H: e = np.exp(-.1 * (cum - cum.min(0))); wh[i] = e[1] / e.sum(0)
            for nm, w in (("bayes_sw", (p > .9) * 1.), ("bayes_mix", p), ("lcb", l * 1.), ("hedge", wh)):
                w = w.astype(np.float32)[..., None]; add(g, f"{nm}_{X}", (((1 - w) * P + w * Y - tg) ** 2).mean(2, dtype=np.float64).sum(1))
    np.savez(fn, te=[te.start, te.stop], B=B, m=m, **{"h_" + k: v for k, v in h.items()}, **{"g_" + k: v for k, v in g.items()}); print(fn, n, m, B, flush=True)
finally: shutil.rmtree(tmp)
