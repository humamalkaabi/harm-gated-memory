import numpy as np, torch
from hgm.models.forecaster import views
torch.set_grad_enabled(False); torch.set_num_threads(1)


def run(m, zt, t0, T1):
    """Forecasts and surprise of the memory forecaster with uncontrolled, input-only writes."""
    B = zt.shape[0]; H = m.H; M, S = m.init_state(B); n = T1 - t0
    Y = np.zeros((n, B, H), np.float32); s = np.zeros((n, B), np.float32); g = torch.ones(B)
    for i, t in enumerate(range(t0, T1)):
        tok, xn, mu, sd = views(zt, t, m.L, m.P); yn, M, S, info = m.step(tok, xn, None, M, S, g)
        Y[i] = (yn * sd + mu).numpy(); s[i] = info["s"].numpy()
    return Y, s
