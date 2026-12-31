"""Two post hoc checks of the memory at H = 24 on ETT and Weather (Section 5.2 and Supplementary Section S1).
Normalisation: the same untrained memory reads the last 16 values raw or after instance normalisation (statistics of the 336-step input,
as in the benchmark memory); AUROC of its daily surprise on the pre-specified harm labels. Read-out: test MSE of the memory forecaster with
the memory read-out and with the read-out set to zero at forecast time; the writes are the same. Needs the forecast stream of policy A.
usage: python -m hgm.experiments.memory_checks DATA SEED   (without arguments: print the summary)"""
import glob, json, os, sys
import numpy as np, torch
from hgm import paths as HP
from hgm.data import load
from hgm.models.forecaster import BenchMem, views
from hgm.experiments.harm_detection import auc, SPD
torch.set_num_threads(1); torch.set_grad_enabled(False)


def main(data, seed, H=24):
    out = f"{HP.DIAG}/memory_checks_{data}_s{seed}.json"
    if os.path.exists(out): print("exists", out); return
    z, tr, va, end = load(data); T1 = end - H + 1; n = T1 - tr; nv = va - tr; d = SPD[data]; W = 7 * d; B = z.shape[1]
    tgt = np.lib.stride_tricks.sliding_window_view(z[tr:T1 + H - 1], H, axis=0)
    A = np.load(f"{HP.POLICY}/{data}_H{H}_s{seed}.npz")["A"]; assert A.shape == tgt.shape
    L = ((A - tgt) ** 2).mean(2)                                    # losses of policy A, which define harm
    m = BenchMem(L=336, H=H); m.load_state_dict(torch.load(f"{HP.CKPT}/{data}_H{H}_mem_linear_s{seed}.pt")); m.eval()
    zt = torch.tensor(z.T.copy()); M, S = m.init_state(B); g = torch.ones(B)
    s, with_read, zero_read = (np.zeros((n, B)) for _ in range(3))
    rng = np.random.default_rng(seed); R1 = rng.standard_normal((16, 16)); R2 = rng.standard_normal((16, 16))
    state = {k: [np.zeros((B, 16, 16)), np.zeros((B, 16, 16))] for k in ("raw", "normalised")}
    sur = {k: np.zeros((n, B)) for k in state}
    for i, t in enumerate(range(tr, T1)):
        tok, xn, mu, sd = views(zt, t, 336, 16)
        f = m.features(tok); y0 = m.lin(xn) + m.head(torch.cat([torch.zeros_like(f[0]), f[0]], -1))
        y, M, S, info = m.step(tok, xn, None, M, S, g, feats=f); s[i] = info["s"].numpy()
        with_read[i] = (((y * sd + mu).numpy() - tgt[i]) ** 2).mean(1); zero_read[i] = (((y0 * sd + mu).numpy() - tgt[i]) ** 2).mean(1)
        for k, x in (("raw", z[t - 16:t].T.astype(float)), ("normalised", tok[:, -16:].numpy().astype(float))):
            Mk, Sk = state[k]; key = x @ R1.T; key /= np.linalg.norm(key, axis=1, keepdims=True) + 1e-8
            e = np.einsum("bij,bj->bi", Mk, key) - x @ R2.T; sur[k][i] = np.linalg.norm(e, axis=1)
            Sk = .5 * Sk - .5 * e[:, :, None] * key[:, None, :]; state[k] = [.95 * Mk + Sk, Sk]
    lval = L[H:nv - H].mean(0); ts = np.arange(nv + W + H, n - d - W - H, d)
    R = np.array([np.log(L[t + d:t + d + W].mean(0) / lval) for t in ts])
    dX = np.array([np.abs(z[tr + t + d:tr + t + d + W].mean(0) - z[tr + t - W:tr + t].mean(0)) / (z[tr + t - W:tr + t].std(0) + 1e-6) for t in ts])
    harm = R >= np.quantile(R, .9, axis=0); calm = (R <= np.median(R, axis=0)) & (dX >= np.quantile(dX, .75, axis=0))
    ok = [b for b in range(B) if harm[:, b].sum() >= 5 and calm[:, b].sum() >= 5]
    def score(q):
        q = np.array([q[t:t + d].mean(0) for t in ts]); return round(float(np.mean([auc(q[harm[:, b], b], q[calm[:, b], b]) for b in ok])), 3)
    te = slice(nv + 720, None); a, b = float(with_read[te].mean()), float(zero_read[te].mean())
    res = {"data": data, "seed": seed, "H": H, "variates": len(ok),
           "auroc": {"untrained_raw": score(sur["raw"]), "untrained_normalised": score(sur["normalised"]), "benchmark_memory": score(s)},
           "test_mse": {"with_readout": round(a, 6), "zero_readout": round(b, 6), "change_pct": round(100 * (b / a - 1), 2)}}
    json.dump(res, open(out, "w"), indent=1); print("wrote", out, flush=True)


def report():
    res = [json.load(open(f)) for f in sorted(glob.glob(f"{HP.DIAG}/memory_checks_*_s*.json"))]
    print("run          untrained memory: raw  normalised   benchmark memory   test MSE change with a zero read-out")
    for o in res: print(f"{o['data'] + ' s' + str(o['seed']):12} {o['auroc']['untrained_raw']:22.3f} {o['auroc']['untrained_normalised']:11.3f} {o['auroc']['benchmark_memory']:18.3f} {o['test_mse']['change_pct']:+18.2f}%")
    for k in ("untrained_raw", "untrained_normalised", "benchmark_memory"):
        v = [o["auroc"][k] for o in res]; print(f"AUROC {k}: {min(v):.2f} to {max(v):.2f} in {len(v)} runs")
    v = [o["test_mse"]["change_pct"] for o in res]
    print(f"test MSE change with a zero read-out: {min(v):+.0f}% to {max(v):+.0f}%; the read-out lowers the error in", ", ".join(f"{o['data']} s{o['seed']}" for o in res if o["test_mse"]["change_pct"] > 0))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2])) if len(sys.argv) > 2 else report()
