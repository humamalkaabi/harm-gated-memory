import copy
from collections import deque
import numpy as np, torch
from hgm.models.forecaster import views

torch.set_grad_enabled(False); torch.set_num_threads(1)
FROZEN = dict(K=3, kappa=4.0, nb=4, Rt=16, R=24, recall_at=8, margin=0.1, snap_every=8, max_event=150)


def run(model, zt, t0, t1, ctrl, write=True, gd_lr=0.0, keep_eps=False, keep_yhat=False):
    """Forecast every origin in [t0, t1). With gd_lr > 0, one Adam step per revealed origin updates the backbone, the encoder
    and the head; the read-out of the memory enters the step as a constant, so its projections and gates stay as trained."""
    model = copy.deepcopy(model) if gd_lr > 0 else model
    B = zt.shape[0]; H = model.H; L = model.L
    M, S = model.init_state(B)
    opt = torch.optim.Adam(model.parameters(), lr=gd_lr) if gd_lr > 0 else None
    buf, gdbuf = {}, {}
    hist = deque(maxlen=getattr(ctrl, "R", 24))
    n = t1 - t0
    mse = np.full(n, np.nan, np.float32); mae = np.full(n, np.nan, np.float32)
    E = np.full((n, H, B), np.nan, np.float32) if keep_eps else None
    Y = np.full((n, B, H), np.nan, np.float32) if keep_yhat else None
    rec_e = np.zeros((n, B), np.float32); rec_s = np.zeros((n, B), np.float32)
    g1 = torch.full((B,), 1.0 if write else 0.0)
    for i, t in enumerate(range(t0, t1)):
        tok, xn, mu, sd = views(zt, t, L, model.P)
        row = zt[:, t - 1]
        eps = [((buf[t - h][:, h - 1] - row) ** 2) if (t - h) in buf else None for h in range(1, H + 1)]
        if keep_eps:
            for h, e in enumerate(eps):
                if e is not None: E[i, h] = e.numpy()
        feats = model.features(tok)
        s_now = model.assoc_grad(M, feats[2], feats[3])[1]
        et = ctrl.etilde(eps, B)
        dec = ctrl.decide(t, s_now, et)
        g, fs = dec[0] * g1, dec[1]
        rho = dec[2] if len(dec) > 2 else None
        yn, M, S, info = model.step(tok, xn, None, M, S, g, fs, feats=feats, rho=rho)
        yhat = yn * sd + mu
        M, S = ctrl.after(t, model, M, S, hist, zt)
        hist.append((t, feats[1], feats[0], xn, mu, sd))
        buf[t] = yhat; buf.pop(t - H - 1, None)
        if t + H <= zt.shape[1]:
            y = zt[:, t:t + H]
            mse[i] = ((yhat - y) ** 2).mean().item(); mae[i] = (yhat - y).abs().mean().item()
        if keep_yhat: Y[i] = yhat.numpy()
        rec_e[i] = et.numpy(); rec_s[i] = s_now.numpy()
        if opt is not None:
            r = model.read(M, feats[1]).detach()
            gdbuf[t] = (tok, xn, mu, sd, r)
            o = t - H
            if o in gdbuf:
                tk, x_, m_, s_, r_ = gdbuf.pop(o)
                with torch.enable_grad():
                    h_ = model.enc(tk[:, -model.P:])
                    p = (model.lin(x_) + model.head(torch.cat([r_, h_], -1))) * s_ + m_
                    loss = ((p - zt[:, o:o + H]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
    return dict(mse=mse, mae=mae, e=rec_e, s=rec_s, E=E, Y=Y)
