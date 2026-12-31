"""Does surprise add out-of-sample value for future harm once revealed loss and input volatility are known? (post hoc, Section 5.2 and Table S5)
usage: python -m hgm.analysis.added_value [JOBS]     writes outputs/results/added_value.json and outputs/tables/tab_added.tex, and
outputs/results/added_value_clipped.json: the linear model with the target also clipped at 8 training standard deviations (a check made after the results)."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import rankdata
from hgm import paths as HP
from hgm.analysis.loss_thresholds import auc_w

LOGS = ("surprise", "surprise_week", "raw", "vol_day", "vol_week"); BASE = ["risk", "err_day", "vol_day", "vol_week"]
SETS = {"base": BASE, "daily": BASE + ["surprise"], "weekly": BASE + ["surprise_week"], "raw": BASE + ["raw"], "volatility": ["vol_day", "vol_week"]}
FIRST, EVERY, NB = 90, 7, 2000


def features(D):
    X = {k: D[k].astype(float) for k in ("risk", "err_day") + LOGS}
    for k in LOGS: X[k] = np.log(np.maximum(X[k], 1e-6))
    return X


def rolling(X, R, gap, names, kind, every, clip=np.inf):
    """Predictions of the standardised target; the training decisions of decision i are those up to i - gap, whose target week is fully revealed."""
    m, B = R.shape; F = np.stack([X[k] for k in names], -1); P = np.full((m, B), np.nan); Z = np.full((m, B), np.nan); i0 = FIRST + gap - 1; q = F.shape[-1]
    for i in range(i0, m, every):
        tr = slice(0, i - gap + 1); te = slice(i, min(m, i + every)); mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-8; ry, rs = R[tr].mean(0), R[tr].std(0) + 1e-8
        A = np.clip((F[tr] - mu) / sd, -8, 8); T = np.clip((F[te] - mu) / sd, -8, 8); y = np.clip((R[tr] - ry) / rs, -clip, clip); Z[te] = np.clip((R[te] - ry) / rs, -clip, clip)
        if kind == "linear":
            a = A.reshape(-1, q); P[te] = T @ np.linalg.solve(a.T @ a + 1e-3 * len(a) * np.eye(q), a.T @ y.reshape(-1))
        elif kind == "per_variate":
            for b in range(B): P[te, b] = T[:, b] @ np.linalg.solve(A[:, b].T @ A[:, b] + 10 * np.eye(q), A[:, b].T @ y[:, b])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor as Trees
            a, yy = A.reshape(-1, q), y.reshape(-1)
            if len(a) > 200000: r = np.random.default_rng(i).choice(len(a), 200000, replace=False); a, yy = a[r], yy[r]
            P[te] = Trees(max_iter=100, max_depth=3, learning_rate=.05, min_samples_leaf=50, early_stopping=False, random_state=0).fit(a, yy).predict(T.reshape(-1, q)).reshape(T.shape[:2])
    return P, Z, i0


def interval(v): return [round(float(v[0]), 5), *np.round(np.nanpercentile(v[1:], [2.5, 97.5]), 5).tolist()]


def counts(m, size, seed=1):
    g = np.random.default_rng(seed); nb = -(-m // size); K = np.stack([np.bincount(g.integers(0, nb, nb), minlength=nb) for _ in range(NB)])
    return np.vstack([np.ones(m), K[:, np.arange(m) // size]])


def gain(P0, P1, Z, i0, C):
    e0 = np.nansum((Z - P0)[i0:] ** 2, 1); e1 = np.nansum((Z - P1)[i0:] ** 2, 1); return interval(1 - (C @ e1) / (C @ e0))


def one(f):
    D = np.load(f); R = D["R"].astype(float); m, B = R.shape; X = features(D); gap = int(np.ceil((D["W"] + D["H"]) / D["d"]))
    fit = {k: rolling(X, R, gap, v, "linear", EVERY) for k, v in SETS.items()}; Z, i0 = fit["base"][1:]; C = counts(m - i0, 21); p = {k: v[0] for k, v in fit.items()}
    r2 = lambda P, Z_=Z: round(float(1 - ((Z_ - P)[i0:] ** 2).sum() / (Z_[i0:] ** 2).sum()), 4)
    o = {"run": os.path.basename(f)[:-4], "variates": B, "decisions": m, "evaluated": m - i0, "r2": {k: r2(v) for k, v in p.items()}}
    o["daily"] = gain(p["base"], p["daily"], Z, i0, C); o["weekly"] = gain(p["base"], p["weekly"], Z, i0, C); o["raw_memory"] = gain(p["base"], p["raw"], Z, i0, C)
    o["revealed_loss_over_volatility"] = gain(p["volatility"], p["base"], Z, i0, C)
    v = {k: rolling(X, R, gap, SETS[k], "per_variate", EVERY)[0] for k in ("base", "daily")}; o["daily_per_variate"] = gain(v["base"], v["daily"], Z, i0, C)
    t = {k: rolling(X, R, gap, SETS[k], "trees", 28) for k in ("base", "daily")}; o["daily_trees"] = gain(t["base"][0], t["daily"][0], t["base"][1], i0, C)
    # AUROC of the predictions on the pre-specified labels, evaluated decisions
    dX = D["dX"]; pos = (R >= np.quantile(R, .9, axis=0))[i0:]; neg = ((R <= np.median(R, axis=0)) & (dX >= np.quantile(dX, .75, axis=0)))[i0:]
    ok = [b for b in range(B) if pos[:, b].sum() >= 5 and neg[:, b].sum() >= 5]; nb = NB if B < 100 else 300
    au = {k: np.nanmean([auc_w(p[k][i0:, b], pos[:, b], neg[:, b], C[:nb + 1].astype(np.float32)) for b in ok], 0) for k in ("base", "daily")}
    o["auroc"] = {"base": round(float(au["base"][0]), 4), "daily": round(float(au["daily"][0]), 4), "difference": interval(au["daily"] - au["base"])}
    # partial rank correlation of surprise with the target given the base signals, all decisions
    rk = lambda x: np.apply_along_axis(rankdata, 0, x); Cr = counts(m, 21); M = np.stack([rk(X[k]) for k in BASE], -1); s, y = rk(X["surprise"]), rk(R); num = np.zeros(NB + 1)
    for b in range(B):
        A = np.c_[np.ones(m), (M[:, b] - M[:, b].mean(0)) / m]; V = np.c_[A, (s[:, b] - s[:, b].mean()) / m, (y[:, b] - y[:, b].mean()) / m]; q = A.shape[1]
        G = np.einsum("ri,ij,ik->rjk", Cr, V, V, optimize=True); a_, b_, c_ = G[:, :q, :q], G[:, :q, q:], G[:, q:, q:]
        S = c_ - np.swapaxes(b_, 1, 2) @ np.linalg.solve(a_ + 1e-9 * np.eye(q), b_); num += S[:, 0, 1] / np.sqrt(S[:, 0, 0] * S[:, 1, 1])
    o["partial_rank_correlation"] = interval(num / B); return o


def clipped(f):
    """A few variates of Traffic whose loss hardly varies in the first training decisions dominate the pooled error; here the target is clipped as the features are."""
    D = np.load(f); R = D["R"].astype(float); m = len(R); X = features(D); gap = int(np.ceil((D["W"] + D["H"]) / D["d"])); o = {"run": os.path.basename(f)[:-4]}
    for key, clip in (("share_of_largest_0.1pct_errors_unclipped", np.inf), ("share_of_largest_0.1pct_errors", 8)):
        P, Z, i0 = rolling(X, R, gap, BASE, "linear", EVERY, clip); e = np.sort(((Z - P)[i0:] ** 2).ravel())[::-1]; o[key] = round(float(e[:max(1, e.size // 1000)].sum() / e.sum()), 3)
    C = counts(m - i0, 21); p = {k: rolling(X, R, gap, SETS[k], "linear", EVERY, 8)[0] for k in ("daily", "weekly", "volatility")}
    o["daily"] = gain(P, p["daily"], Z, i0, C); o["weekly"] = gain(P, p["weekly"], Z, i0, C); o["revealed_loss_over_volatility"] = gain(p["volatility"], P, Z, i0, C); return o


def table(res):
    f = lambda x, k: (lambda t: "0" + "." + "0" * k if float(t) == 0 else t)(f"{x:.{k}f}"); mt = lambda t: f"${t}$" if t.startswith("-") else t
    def rng(v, k=1):
        a, b = f(min(v), k), f(max(v), k); return mt(a) if a == b else f"{mt(a)} to {mt(b)}"
    L = []
    for d in ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL", "Traffic"):
        X = [o for o in res if o["run"].split("_")[0] == d]; n = len(X); g = lambda k: rng([100 * o[k][0] for o in X]); lo = lambda k: f"{sum(o[k][1] > 0 for o in X)}/{n}"
        L.append(" & ".join([d, rng([o["r2"]["base"] for o in X], 2), g("daily"), lo("daily"), f"{sum(o['daily'][2] < .01 for o in X)}/{n}", g("weekly"), g("daily_trees"),
                             g("revealed_loss_over_volatility"), lo("revealed_loss_over_volatility")]) + r" \\")
    return "\n".join([r"\begin{tabular}{lcccccccc}", r"\toprule", r" & & \multicolumn{3}{c}{Daily surprise, linear} & Weekly surprise & Daily surprise, & \multicolumn{2}{c}{Revealed loss over volatility} \\",
                      r"\cmidrule(lr){3-5}\cmidrule(lr){8-9}", r"Dataset & $R^2$ of base & Gain & Lower $>0$ & Upper $<1\%$ & linear: gain & trees: gain & Gain & Lower $>0$ \\", r"\midrule", *L, r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    out, out_clipped = f"{HP.DIAG}/added_value.json", f"{HP.DIAG}/added_value_clipped.json"
    for g, fn in ((one, out), (clipped, out_clipped)):
        if os.path.exists(fn): continue
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as e: res = list(e.map(g, sorted(glob.glob(f"{HP.OUT}/harm_signals/*_s*.npz"))))
        json.dump(res, open(fn, "w"), indent=1)
    res = json.load(open(out)); t = table(res); open(f"{HP.TABLES}/tab_added.tex", "w").write(t + "\n"); print(t)
    for k in ("daily", "weekly", "daily_trees", "daily_per_variate", "raw_memory", "revealed_loss_over_volatility"):
        print(f"{k:30} {100 * min(o[k][0] for o in res):6.1f}% to {100 * max(o[k][0] for o in res):5.1f}%   lower bound above zero in {sum(o[k][1] > 0 for o in res)}/{len(res)} runs, upper bound below 1% in {sum(o[k][2] < .01 for o in res)}")
    print("target clipped at 8 training standard deviations")
    for name, X in (("Traffic", [o for o in json.load(open(out_clipped)) if "Traffic" in o["run"]]), ("other datasets", [o for o in json.load(open(out_clipped)) if "Traffic" not in o["run"]])):
        for k in ("daily", "weekly", "revealed_loss_over_volatility"):
            print(f"{name:15} {k:30} {100 * min(o[k][0] for o in X):6.1f}% to {100 * max(o[k][0] for o in X):5.1f}%   lower bound above zero in {sum(o[k][1] > 0 for o in X)}/{len(X)} runs")
