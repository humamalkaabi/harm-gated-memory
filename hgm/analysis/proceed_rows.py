"""PROCEED with and without the first H-1 test rows in its validation updates (post hoc, Section 3.1 and Table S8): test MSE and every H2 decision.
Both versions run on the same machine. The version without these rows needs patch 0006 of third_party/onlinetsf_patches.
usage: python -m hgm.analysis.proceed_rows DATA SEED [H]     H2 decisions at H=24, test MSE only at other horizons
       python -m hgm.analysis.proceed_rows                   summary of the saved results"""
import glob, json, os, subprocess, sys
import numpy as np
from hgm import paths as HP

if len(sys.argv) > 3 and sys.argv[1] == "--version":              # one version, in its own process, so that both use the same bootstrap draws
    from hgm.data import load
    data, seed, H = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); z, tr, va, end = load(data); P = np.load(HP.proceed(data, H, seed))["pred"]
    w = np.lib.stride_tricks.sliding_window_view(z[va:va + len(P) + H - 1], H, axis=0); warm = 720
    r = {"mse": float(np.mean([((P[i].T - w[i]) ** 2).mean(dtype=np.float64) for i in range(warm, len(P))]))}; del P
    if H == 24:
        from hgm.analysis import stats
        r.update(stats.h6(data, seed, HP.POLICY, digits=(4, 4)))
    json.dump(r, open(sys.argv[5], "w"), default=float); sys.exit()

if len(sys.argv) > 2:
    data, seed = sys.argv[1], int(sys.argv[2]); H = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    out = f"{HP.DIAG}/proceed_rows_{data}_s{seed}_H{H}.json"; res = {"data": data, "seed": seed, "H": H}
    if os.path.exists(out): sys.exit()
    for k, flag in (("with_test_rows", ""), ("without_test_rows", "1")):
        tmp = f"{out}.{k}.tmp"; subprocess.run([sys.executable, "-m", "hgm.analysis.proceed_rows", "--version", data, str(seed), str(H), tmp], check=True, env=dict(os.environ, HGM_PROCEED_NO_TEST_ROWS=flag))
        res[k] = json.load(open(tmp)); os.remove(tmp)
    json.dump(res, open(out, "w"), indent=1)

R = [json.load(open(f)) for f in sorted(glob.glob(f"{HP.DIAG}/proceed_rows_*_H*.json"))]; tot = np.zeros((2, 3), int); changed = []; n = 0
for r in R:
    a, b = r["with_test_rows"], r["without_test_rows"]; line = f"{r['data']:8} s{r['seed']} H{r['H']:<3} test MSE {100 * (b['mse'] / a['mse'] - 1):+.2f}%"
    if "gates" in a:
        n += 1; g = [[x["supported"] for x in v["gates"].values()] for v in (a, b)]; t = [[x["tost"] for x in v["pred"].values()] for v in (a, b)]
        tot += np.array([[sum(g[i]), sum(t[i]), all(g[i])] for i in (0, 1)])
        changed += [f"{r['data']} s{r['seed']} {k}: upper bound {a['gates'][k]['upper95_pct']:.3f}% to {b['gates'][k]['upper95_pct']:.3f}%" for k, x, y in zip(a["gates"], *g) if x != y]
        line += f" | gates within the rule {sum(g[0])} to {sum(g[1])} of 12 | equivalence {sum(t[0])} to {sum(t[1])} of 6, {sum(x != y for x, y in zip(*t))} changed"
    print(line)
if n: print(f"{n} runs: gate decisions {tot[0, 0]} to {tot[1, 0]} of {12 * n}, equivalence {tot[0, 1]} to {tot[1, 1]} of {6 * n}, gate criterion of H2 met in {tot[0, 2]} to {tot[1, 2]} runs"); print("changed:", *changed, sep="\n  ")
