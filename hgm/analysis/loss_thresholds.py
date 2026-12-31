"""Harm defined by the size of the loss (post hoc, Section 5.2): the loss of the coming week above 1.25, 1.5 or 2 times the validation loss,
against weeks of large input change whose loss is at or below it. Risk monitor against daily surprise, block-bootstrap intervals.
usage: python -m hgm.analysis.loss_thresholds [JOBS]"""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from hgm import paths as HP


def auc_w(x, p, q, C):
    """AUROC of one variate under resampling counts C (draws, decisions); ties count one half."""
    xp, xq = x[p], x[q]; G = (xp[:, None] > xq[None]) + .5 * (xp[:, None] == xq[None]); Cp, Cq = C[:, p], C[:, q]
    with np.errstate(all="ignore"): return np.einsum("ri,ri->r", Cp @ G.astype(np.float32), Cq) / (Cp.sum(1) * Cq.sum(1))


def one(f):
    D = np.load(f); R, dX = D["R"], D["dX"]; m, B = R.shape; nb = 300 if B > 100 else 1000
    rng = np.random.default_rng(1); k = -(-m // 7); K = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(nb)])
    C = np.vstack([np.ones(m), K[:, np.arange(m) // 7]]).astype(np.float32)
    change = dX >= np.quantile(dX, .75, axis=0); decile = R >= np.quantile(R, .9, axis=0)
    labels = {"prespecified": (decile, (R <= np.median(R, axis=0)) & change)}
    for c in (1.25, 1.5, 2.): labels[f"loss_above_{c}"] = (R > np.log(c), (R <= 0) & change)
    o = {"run": os.path.basename(f)[:-4], "decisions": m, "harm_weeks_not_above_validation_pct": 100 * float((R[decile] <= 0).mean())}
    for name, (p, q) in labels.items():
        ok = [b for b in range(B) if p[:, b].sum() >= 5 and q[:, b].sum() >= 5]; r = {"variates": len(ok), "of": B}
        if ok:
            with np.errstate(all="ignore"): V = {s: np.nanmean([auc_w(D[s][:, b], p[:, b], q[:, b], C) for b in ok], 0) for s in ("risk", "surprise")}
            V["difference"] = V["risk"] - V["surprise"]
            for s, v in V.items(): r[s] = [round(float(v[0]), 4), *np.round(np.nanpercentile(v[1:], [2.5, 97.5]), 4).tolist()]
        o[name] = r
    return o


def report(res):
    print("harmful weeks (top decile) with a loss at or below the validation loss: at most %.1f%% per run" % max(o["harm_weeks_not_above_validation_pct"] for o in res))
    for c in (1.25, 1.5, 2.):
        k = f"loss_above_{c}"
        for name, X in (("outside Traffic", [o[k] for o in res if "Traffic" not in o["run"]]), ("Traffic", [o[k] for o in res if "Traffic" in o["run"]])):
            v = {s: [x[s][0] for x in X] for s in ("risk", "surprise")}
            print(f"{k:15} {name:15} risk {min(v['risk']):.2f} to {max(v['risk']):.2f}  surprise {min(v['surprise']):.2f} to {max(v['surprise']):.2f}  "
                  f"risk above surprise in {sum(x['difference'][1] > 0 for x in X)}/{len(X)} runs")


if __name__ == "__main__":
    out = f"{HP.DIAG}/loss_thresholds.json"
    if not os.path.exists(out):
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as e: res = list(e.map(one, sorted(glob.glob(f"{HP.OUT}/harm_signals/*_s*.npz"))))
        json.dump(res, open(out, "w"), indent=1)
    report(json.load(open(out)))
