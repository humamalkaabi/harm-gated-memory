"""Post hoc repetition of the H2 gate and H3 intervals with longer bootstrap blocks (Supplementary Section S5).
usage: python -m hgm.analysis.long_blocks 168|504|cal     (cal: three calendar weeks, the reported setting)"""
import glob, json, os, sys
import numpy as np
from hgm import paths as HP

mode = sys.argv[1] if len(sys.argv) > 1 else "cal"; rd = os.path.join(HP.OUT, "reduced"); pub = HP.DIAG if mode == "168" else "-"
os.makedirs(os.path.join(HP.OUT, "long_blocks"), exist_ok=True); out = os.path.join(HP.OUT, "long_blocks", f"blocks_{mode}.json")
WARM = 720; NB = 2000
CAL = dict(ETTh1=504, ETTh2=504, ECL=504, Traffic=504, ETTm1=2016, ETTm2=2016, Weather=3024)
def draws(rng, n, size): nb = -(-n // size); return [rng.integers(0, nb, nb) for _ in range(NB)]
def sums(x, size): return np.add.reduceat(x, np.arange(0, len(x), size))
res = {}
for f in sorted(glob.glob(rd + "/*_s*.npz")):
    k = os.path.basename(f)[:-4]; data = k.split("_")[0]; D = np.load(f); size = CAL[data] if mode == "cal" else int(mode); rng = np.random.default_rng(1); H = int(os.environ.get("H", 24))
    m = int(D["m"]); gates = {}
    for X in "ABC":
        if size == 168:                                     # replay the generator calls of the predictability bootstraps
            for W in (24, 168):
                ni = len(np.arange(WARM + W + H, m - W, 24)); draws(rng, ni, 7); draws(rng, ni, 21)
        la = sums(D[f"g_avg_{X}"][WARM:], size)
        for g in ("bayes_sw", "bayes_mix", "lcb", "hedge"):
            lg = sums(D[f"g_{g}_{X}"][WARM:], size); bs = np.array([1 - lg[j].sum() / la[j].sum() for j in draws(rng, m - WARM, size)])
            gates[f"{g}(P,{X})"] = [100 * (1 - lg.sum() / la.sum()), 100 * np.percentile(bs, 95)]
    a, b = D["te"]; S = {q: sums(np.asarray(D["h_" + q][a:b], float), size) for q in ("cr", "ca", "hm", "wr", "wa")}
    st = lambda j: ((S["cr"][j].sum() - S["ca"][j].sum()) / S["hm"][j].sum(), S["wr"][j].sum() / S["wa"][j].sum())
    dr = draws(rng, b - a, size); bs = np.array([st(j) for j in dr]); pt = st(slice(None)); lo = np.percentile(bs[:, 0], 5); hi = np.percentile(bs[:, 1], 95)
    r = dict(size=size, blocks=len(S["cr"]), blocks_h2=-(-(m - WARM) // size), gain=pt[0], gain_lo=lo, wink=pt[1], wink_hi=hi, cov_ok=bool(lo > 0), wink_ok=bool(hi < 1.05),
             gates=gates, h2_ok=all(v[1] < .5 for v in gates.values()), gates_ok=sum(v[1] < .5 for v in gates.values()), max_ub=max(v[1] for v in gates.values()))
    if pub != "-":
        p = json.load(open(f"{pub}/stats_{k}.json")); h = p["H7"]; pg = p["H6"]["gates"]
        r["diff"] = dict(gain=abs(h["cov_gain"] - pt[0]), lo=abs(h["cov_gain_lower95"] - lo), wink=abs(h["winkler_ratio"] - pt[1]), hi=abs(h["winkler_upper95"] - hi),
                         gate_pt=max(abs(pg[q]["improvement_pct"] - gates[q][0]) for q in gates), gate_ub=max(abs(pg[q]["upper95_pct"] - gates[q][1]) for q in gates),
                         decisions=(h["coverage_ok"], h["width_ok"]) == (r["cov_ok"], r["wink_ok"]) and all(pg[q]["supported"] == (gates[q][1] < .5) for q in gates))
    res[k] = r
json.dump(res, open(out, "w"), indent=1, default=float); R = res.values()
print(mode, "runs", len(res), "| H2 met", sum(r["h2_ok"] for r in R), "| H3 cov", sum(r["cov_ok"] for r in R), "| H3 winkler", sum(r["wink_ok"] for r in R))
for k, r in res.items(): print(f"{k:11} blk {r['size']:4} n={r['blocks']:3}/{r['blocks_h2']:3} gain {r['gain']:.4f} lo {r['gain_lo']:.4f} {r['cov_ok']} W {r['wink']:.4f} hi {r['wink_hi']:.4f} {r['wink_ok']} gates {r['gates_ok']}/12 max {r['max_ub']:.2f}", {a: (round(v, 4) if not isinstance(v, bool) else v) for a, v in r.get("diff", {}).items()})
