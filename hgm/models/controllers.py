from collections import deque
import torch


class Ctrl:
    """Uncontrolled writes: the memory follows its own gates."""
    def __init__(self, mu=None, sd=None):
        self.mu, self.sd = mu, sd

    def etilde(self, eps, B):
        vals = [((e - self.mu[h]) / self.sd[h]) if self.mu is not None else e for h, e in enumerate(eps) if e is not None]
        return torch.stack(vals).mean(0) if vals else torch.zeros(B)

    def decide(self, t, s, e):
        return torch.ones_like(s), None

    def after(self, t, model, M, S, hist, zt):
        return M, S


class Zero(Ctrl):
    """No writes: the memory stays empty (plain forecaster)."""
    def decide(self, t, s, e): return torch.zeros_like(s), None


class EventMemoryController(Ctrl):
    """Forget-and-recall controller of policies B and C. Read arbitration (arbitrate=True) is not used in the paper."""
    def __init__(self, mu, sd, thr, K=3, kappa=4.0, forget=True, recall=True, arbitrate=True,
                 nb=4, Rt=16, recall_at=8, margin=0.1, snap_every=8, max_event=150, R=24, signal="error", arb_margin=0.0, arb_min=2):
        super().__init__(mu, sd)
        self.signal = signal; self.arb_margin, self.arb_min = arb_margin, arb_min
        self.thr, self.K, self.kappa, self.forget, self.recall, self.arbitrate = thr, K, kappa, forget, recall, arbitrate
        self.nb, self.Rt, self.recall_at, self.margin, self.snap_every, self.max_event, self.R = nb, Rt, recall_at, margin, snap_every, max_event, R
        self.c = None; self.snaps = deque(maxlen=4); self.bank = None
        self.n_events = 0; self.n_recall = 0; self.bypass_steps = 0; self.steps = 0; self.boost_steps = 0

    def _init(self, s):
        B = s.shape[0]
        self.c = torch.zeros(B); self.mode = torch.zeros(B, dtype=torch.bool); self.age = torch.zeros(B, dtype=torch.long)
        self.t_on = torch.zeros(B, dtype=torch.long); self.recalled = torch.zeros(B, dtype=torch.bool)
        self.rho_next = torch.ones(B); self.last_slot = torch.full((B,), -1, dtype=torch.long)

    def decide(self, t, s, e):
        if self.c is None: self._init(s)
        if self.signal == "surprise":
            trig = (s > self.thr).float()
        else:
            trig = (e > self.thr).float() if e.numel() == s.numel() else torch.zeros_like(s)
        self.c = (self.c + 1) * trig
        self.enter = (~self.mode) & (self.c >= self.K)
        self.t_on = torch.where(self.enter, torch.full_like(self.t_on, t) - self.c.long() + 1, self.t_on)
        self.mode = self.mode | self.enter
        self.age = torch.where(self.enter, torch.zeros_like(self.age), self.age + self.mode.long())
        self.decide_recall = self.mode & (self.age == max(self.recall_at - self.K, 1))
        on = self.mode & ~self.recalled & torch.tensor(self.forget)
        fs = torch.where(on, torch.full_like(s, self.kappa), torch.ones_like(s))
        rho = torch.where(self.mode, self.rho_next, torch.ones_like(s)) if self.arbitrate else None
        self.boost_steps += on.float().sum().item(); self.steps += s.numel()
        if rho is not None: self.bypass_steps += (rho < 1).float().sum().item()
        return torch.ones_like(s), fs, rho

    def _score(self, model, Mc, hist, zt, t, lo, rho=None):
        """Mean error of memory state Mc on the targets observed since lo; hist holds the last R origins."""
        B = zt.shape[0]; tot = torch.zeros(B); cnt = torch.zeros(B)
        for j, (tj, q, h, xn, mu, sd) in enumerate(reversed(hist), start=1):
            yc = (model.predict(Mc, q, h, xn, None, rho) * sd + mu)[:, :j]
            tgt = zt[:, tj:tj + j]
            m = (torch.arange(tj, tj + j)[None, :] >= lo[:, None]).float()
            tot = tot + (((yc - tgt) ** 2) * m).sum(1); cnt = cnt + m.sum(1)
        return tot / cnt.clamp(min=1), cnt

    def after(self, t, model, M, S, hist, zt):
        B = M[0].shape[0]
        if t % self.snap_every == 0:
            self.snaps.append([x.clone() for x in M])
        if self.bank is None:
            self.bank = [torch.zeros((B, self.nb) + x.shape[1:]) for x in M]
            self.valid = torch.zeros(B, self.nb, dtype=torch.bool); self.ptr = torch.zeros(B, dtype=torch.long)
        if self.enter.any():
            self.n_events += int(self.enter.sum())
            if self.recall and len(self.snaps) > 0:
                idx = self.enter.nonzero().squeeze(-1)
                pre = self.snaps[0]
                self.last_slot[idx] = self.ptr[idx]
                for bi, x in zip(self.bank, pre):
                    bi[idx, self.ptr[idx]] = x[idx]
                self.valid[idx, self.ptr[idx]] = True
                self.ptr[idx] = (self.ptr[idx] + 1) % self.nb
        lo = torch.maximum(self.t_on, torch.full_like(self.t_on, t - self.Rt + 1))
        if self.recall and self.decide_recall.any() and len(hist) > 0:
            fire = self.decide_recall
            cur, _ = self._score(model, M, hist, zt, t, lo)
            best = cur.clone(); best_k = torch.full((B,), -1, dtype=torch.long)
            for k in range(self.nb):
                sc, _ = self._score(model, [bi[:, k] for bi in self.bank], hist, zt, t, lo)
                ok = self.valid[:, k] & ~(self.last_slot == k)
                sc = torch.where(ok, sc, torch.full_like(sc, float("inf")))
                better = sc < best
                best = torch.where(better, sc, best); best_k = torch.where(better, torch.full_like(best_k, k), best_k)
            take = fire & (best_k >= 0) & (best < cur * (1 - self.margin))
            if take.any():
                ti = take.nonzero().squeeze(-1)
                for mi, si, bi in zip(M, S, self.bank):
                    mi[ti] = bi[ti, best_k[ti]]; si[ti] = 0.0
                self.recalled |= take; self.n_recall += int(take.sum())
        if self.mode.any():
            if self.arbitrate:
                sm, n = self._score(model, M, hist, zt, t, lo)
                sb, _ = self._score(model, M, hist, zt, t, lo, rho=torch.zeros(B))
                enough = n >= self.arb_min
                resume = self.mode & enough & (sm <= sb)
                bypass = self.mode & enough & (sb < sm * (1 - self.arb_margin))
                self.rho_next = torch.where(bypass, torch.zeros(B), torch.ones(B))
                end = resume
            else:
                end = self.mode & (self.c == 0)
            end = end | (self.mode & (self.age >= self.max_event))
            self.mode = self.mode & ~end
            self.recalled = self.recalled & self.mode
            self.rho_next = torch.where(self.mode, self.rho_next, torch.ones(B))
        return M, S
