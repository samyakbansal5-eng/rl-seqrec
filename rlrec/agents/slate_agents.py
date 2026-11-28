"""MNL-Q for slates of up to K items (the extension of Lee & Oh's structure to the simulator).

Networks output, for every item a: the MNL utility v(s, a), the return after a click on a (qc, click included)
and the return after no click (n). The value of showing slate A is
        Q(s, A) = (n + sum_{a in A} w_a qc_a) / (1 + sum_{a in A} w_a),     w_a = exp(v(s, a)),
a ratio of linear functions, so the best slate is an assortment-optimisation problem. Here it is solved for a whole
batch at once by bisection on the optimal value (the Charnes-Cooper / parametric argument of rlrec/slate/assortment.py):
Q* >= lam  iff  n - lam + max_{|A|<=K} sum_{a in A} w_a (qc_a - lam) >= 0, and the inner max is the sum of the
K largest positive terms.
"""
import copy

import torch

from rlrec.agents.sim_agents import RecNet, choice_nll, masked_topk, to_t


def best_slate(v, qc, n, hist, K, iters=30):
    """Batched exact assortment solver. v, qc: (B, N); n: (B,). Returns (slate (B, K) with -1 = empty, value (B,))."""
    w = torch.exp(v.clamp(max=15.0))
    forbidden = torch.zeros_like(w, dtype=torch.bool)
    rows = torch.arange(len(w))[:, None].expand_as(hist)
    m = hist >= 0
    forbidden[rows[m], hist[m]] = True  # never re-show items clicked in this session
    w = w.masked_fill(forbidden, 0.0)
    q_lo = torch.minimum(n, qc.min(1).values)
    q_hi = torch.maximum(n, qc.max(1).values)
    lo, hi = q_lo.clone(), q_hi.clone()
    for _ in range(iters):
        lam = (lo + hi) / 2
        gain = (w * (qc - lam[:, None])).topk(K, 1).values.clamp(min=0).sum(1)
        ok = n - lam + gain >= 0
        lo, hi = torch.where(ok, lam, lo), torch.where(ok, hi, lam)
    gain_all = w * (qc - lo[:, None])
    top = gain_all.topk(K, 1)
    slate = torch.where(top.values > 0, top.indices, torch.full_like(top.indices, -1))
    sel = slate >= 0
    ws = torch.where(sel, w.gather(1, slate.clamp(min=0)), torch.zeros(()))
    qs = qc.gather(1, slate.clamp(min=0))
    value = (n + (ws * qs).sum(1)) / (1 + ws.sum(1))
    return slate, value


def slate_value(out, hist, K):
    return best_slate(out["choice"], out["q"], out["n"], hist, K)[1]


def train_mnlq_slate(sim, logs, epochs=8, batch=512, lr=3e-3, gamma=0.9, seed=0, log=None):
    """Offline training on logged K-slates: MNL log-loss on the choices, TD targets for qc (clicked item) and n."""
    torch.manual_seed(seed)
    K = sim.cfg.K
    net = RecNet(sim.n_users, sim.n_items, ("choice", "q", "n"), H=sim.cfg.H)
    tgt = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n_rows = len(logs["reward"])
    for ep in range(epochs):
        perm, tot = torch.randperm(n_rows), 0.0
        for i in range(0, n_rows, batch):
            b = {k: v[perm[i:i + batch]] for k, v in logs.items()}
            out = net(b["user"].long(), b["hist"].long(), b["t"].long())
            loss = choice_nll(out["choice"], b["slate"].long(), b["choice"].long())
            click = (b["choice"] > 0).float()
            a = b["slate"].long().gather(1, (b["choice"].long() - 1).clamp(min=0)[:, None]).squeeze(1)
            with torch.no_grad():
                s2 = (b["user2"].long(), b["hist2"].long(), b["t2"].long())
                y = b["reward"].float() + gamma * (1 - b["done"].float()) * slate_value(tgt(*s2), s2[1], K)
            qc = out["q"].gather(1, a[:, None]).squeeze(1)
            loss = loss + (click * (qc - y) ** 2).sum() / click.sum().clamp(min=1) \
                + ((1 - click) * (out["n"] - y) ** 2).sum() / (1 - click).sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(0.99).add_(p, alpha=0.01)
            tot += loss.item()
        if log:
            log(f"mnlq-slate K={K} epoch {ep}: loss {tot / (n_rows // batch + 1):.4f}")
    return net


def slate_policy(net):
    @torch.no_grad()
    def policy(sim, obs):
        u, h, t = to_t(obs)
        out = net(u, h, t)
        return best_slate(out["choice"], out["q"], out["n"], h, sim.cfg.K)[0].numpy()
    return policy


def supervised_policy(net):
    """Supervised K-slate: the K items with the highest click utility (the myopic policy, Lemma 1)."""
    @torch.no_grad()
    def policy(sim, obs):
        u, h, t = to_t(obs)
        return masked_topk(net(u, h, t)["choice"], h, sim.cfg.K).numpy()
    return policy
