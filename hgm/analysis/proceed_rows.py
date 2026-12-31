"""PROCEED with and without the first H-1 test rows in its validation updates (post hoc, Sections 3.1 and 5.5, Table S8): test MSE, every H2 decision, and
the gain of the best gate over the best static choice in hindsight (percentage points of the MSE of PROCEED; positive favours the gate).
Both versions run on the same machine. The version without these rows needs patch 0006 of third_party/onlinetsf_patches.
usage: python -m hgm.analysis.proceed_rows DATA SEED [H]     H = 24 (default), 48 or 96; test MSE only for a run without policy streams
       python -m hgm.analysis.proceed_rows                   summary of the saved results, one block per horizon"""
import glob, json, os, subprocess, sys
import numpy as np
from hgm import paths as HP

if len(sys.argv) > 3 and sys.argv[1] == "--version":              # one version, in its own process, so that both use the same bootstrap draws
    from hgm.data import load
    data, seed, H = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); z, tr, va, end = load(data); P = np.load(HP.proceed(data, H, seed))["pred"]
    w = np.lib.stride_tricks.sliding_window_view(z[va:va + len(P) + H - 1], H, axis=0); warm = 720
    r = {"mse": float(np.mean([((P[i].T - w[i]) ** 2).mean(dtype=np.float64) for i in range(warm, len(P))]))}; del P
    pol = HP.POLICY if H == 24 else os.path.join(HP.ROOT, "outputs", "phase4", f"titans_H{H}", "policies")
    if os.path.exists(f"{pol}/{data}_H{H}_s{seed}.npz"):
        from hgm.analysis import stats
        from hgm.experiments import utility
        stats.H = H; r.update(stats.h6(data, seed, pol, digits=(4, 4)))
        m = utility.main(data, H, seed, pol); Y, tgt = utility.streams(data, H, seed, pol); mse = lambda y: float(((y[warm:] - tgt[warm:]) ** 2).mean())
        static = [mse(Y[k]) for k in "PABC"] + [v for k, v in m.items() if k.startswith("avg")]
        r["best_gate_vs_best_static_pp"] = round(100 * (min(static) - min(v for k, v in m.items() if not k.startswith("avg") and not k.endswith("_share"))) / mse(Y["P"]), 6)
    json.dump(r, open(sys.argv[5], "w"), default=float); sys.exit()

if len(sys.argv) > 2:
    data, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    out = f"{HP.DIAG}/proceed_rows_{data}_s{seed}_H{H}.json"; res = {"data": data, "seed": seed, "H": H}
    if os.path.exists(out): sys.exit()
    for k, flag in (("with_test_rows", ""), ("without_test_rows", "1")):
        tmp = f"{out}.{k}.tmp"; subprocess.run([sys.executable, "-m", "hgm.analysis.proceed_rows", "--version", data, str(seed), str(H), tmp], check=True, env=dict(os.environ, HGM_PROCEED_NO_TEST_ROWS=flag))
        res[k] = json.load(open(tmp)); os.remove(tmp)
    json.dump(res, open(out, "w"), indent=1)

R = [json.load(open(f)) for f in sorted(glob.glob(f"{HP.DIAG}/proceed_rows_*_H*.json"))]
for H in sorted({r["H"] for r in R}):
    tot = np.zeros((2, 3), int); changed = []; crit = []; best = []; n = 0
    for r in (r for r in R if r["H"] == H):
        a, b = r["with_test_rows"], r["without_test_rows"]; run = f"{r['data']} s{r['seed']}"; line = f"{r['data']:8} s{r['seed']} H{H:<3} test MSE {100 * (b['mse'] / a['mse'] - 1):+.2f}%"
        if "gates" in a:
            n += 1; g = [[x["supported"] for x in v["gates"].values()] for v in (a, b)]; t = [[x["tost"] for x in v["pred"].values()] for v in (a, b)]
            tot += np.array([[sum(g[i]), sum(t[i]), all(g[i])] for i in (0, 1)]); crit += [run] if all(g[0]) != all(g[1]) else []
            changed += [f"{run} {k}: upper bound {a['gates'][k]['upper95_pct']:.3f}% to {b['gates'][k]['upper95_pct']:.3f}%" for k, x, y in zip(a["gates"], *g) if x != y]
            best.append([v["best_gate_vs_best_static_pp"] for v in (a, b)])
            line += f" | gates within the rule {sum(g[0])} to {sum(g[1])} of 12 | equivalence {sum(t[0])} to {sum(t[1])} of 6, {sum(x != y for x, y in zip(*t))} changed"
        print(line)
    if n:
        print(f"H = {H}, {n} runs: gate decisions {tot[0, 0]} to {tot[1, 0]} of {12 * n}, equivalence {tot[0, 1]} to {tot[1, 1]} of {6 * n}, gate criterion of H2 met in {tot[0, 2]} to {tot[1, 2]} runs"
              + (f" (changed: {', '.join(crit)})" if crit else ""))
        print("best gate against the best static choice: at most {:+.2f} to {:+.2f} percentage points".format(*np.max(best, axis=0)))
        print("changed gate decisions:", *changed, sep="\n  ")
