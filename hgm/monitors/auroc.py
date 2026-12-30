import numpy as np
from scipy.stats import rankdata


def auroc(pos, neg, n_boot=500, seed=0):
    """AUROC of pos over neg (ties count one half) with a 95% bootstrap interval."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    def a(p, q):
        r = rankdata(np.r_[p, q])
        return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(q))
    rng = np.random.default_rng(seed); bs = [a(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return float(a(pos, neg)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
