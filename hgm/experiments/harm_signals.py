"""Signals, target and input change at the daily decision times of H1, per variate: the input of hgm/analysis/loss_thresholds.py and
hgm/analysis/added_value.py. Definitions of hgm/experiments/harm_detection.py and surprise_change.py; needs the forecast stream of policy A.
The daily means of the raw-memory surprise and of the 16-value volatility leave out the last step of the day, unlike surprise_change.py.
usage: python -m hgm.experiments.harm_signals DATA SEED"""
import os, sys
import numpy as np, torch
from hgm import paths as HP
from hgm.data import load
from hgm.models.forecaster import BenchMem
from hgm.monitors.memory_stream import run as run_mem
from hgm.experiments.harm_detection import SPD
from hgm.experiments.surprise_change import raw_memory_surprise


def main(data, seed, H=24):
    out = f"{HP.OUT}/harm_signals/{data}_s{seed}.npz"; os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): print("exists", out); return
    z, tr, va, end = load(data); T1 = end - H + 1; n = T1 - tr; nv = va - tr; d = SPD[data]; W = 7 * d
    A = np.load(f"{HP.POLICY}/{data}_H{H}_s{seed}.npz")["A"]
    w = np.lib.stride_tricks.sliding_window_view(z[tr:T1 + H - 1], H, axis=0); assert A.shape == w.shape
    L = np.concatenate([((np.asarray(A[i:i + 512]) - w[i:i + 512]) ** 2).mean(2) for i in range(0, n, 512)]); del A
    m = BenchMem(L=336, H=H); m.load_state_dict(torch.load(f"{HP.CKPT}/{data}_H{H}_mem_linear_s{seed}.pt")); m.eval()
    _, s = run_mem(m, torch.tensor(z.T.copy()), tr, T1); raw = raw_memory_surprise(z, tr, T1, seed)
    v16 = np.lib.stride_tricks.sliding_window_view(z[tr - 15:T1], 16, axis=0).std(-1)
    lval = L[H:nv - H].mean(0); ts = np.arange(nv + W + H, n - d - W - H, d); a = ts + d
    S = {"risk": [np.log(L[t - H - W:t - H].mean(0) / lval) for t in a],                 # weekly revealed log-risk
         "err_day": [np.log(L[t - H - d:t - H].mean(0) / lval) for t in a],              # daily revealed log-risk
         "surprise": [np.nanmean(s[t - d:t], 0) for t in a], "surprise_week": [np.nanmean(s[t - W:t], 0) for t in a],
         "raw": [np.nanmean(raw[t - d:t - 1], 0) for t in a],                            # untrained memory on raw values
         "vol_day": [v16[t - d:t - 1].mean(0) for t in a], "vol_week": [z[tr + t - W:tr + t].std(0) for t in a],
         "R": [np.log(L[t:t + W].mean(0) / lval) for t in a],                            # future log-risk
         "dX": [np.abs(z[tr + t:tr + t + W].mean(0) - z[tr + t - d - W:tr + t - d].mean(0)) / (z[tr + t - d - W:tr + t - d].std(0) + 1e-6) for t in a]}
    np.savez_compressed(out + ".tmp.npz", a=a, d=d, W=W, H=H, **{k: np.array(x, np.float32) for k, x in S.items()}); os.replace(out + ".tmp.npz", out)
    print("wrote", out, len(ts), z.shape[1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
