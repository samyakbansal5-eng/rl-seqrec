"""Export real simulation traces and results for the web frontend (web/data.json).

python scripts/export_web_data.py
For each (strength s, slate size K) the trained supervised and MNL-Q agents play the same simulated users with identical
random draws (as in app/demo.py); every step of every session is stored, so the site replays real agent behaviour.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
from rlrec.agents.sim_agents import RecNet, net_policy  # noqa: E402
from rlrec.agents.slate_agents import slate_policy, supervised_policy  # noqa: E402
from rlrec.sim.policies import POLICIES  # noqa: E402
from rlrec.sim.user_sim import SimConfig, UserSim, rollout  # noqa: E402

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
CKPT = ROOT / "results/checkpoints"
STRENGTHS, SLATES = (0.0, 0.5, 1.0), (1, 3, 5)
N_USERS, N_AVG = 12, 300


def load(kind, s, K):
    tag = f"s{s}" if K == 1 else f"K{K}-s{s}"
    sim = UserSim(SimConfig(strength=s, K=K))
    net = RecNet(sim.n_users, sim.n_items, ("choice",) if kind == "supervised" else ("choice", "q", "n"), H=sim.cfg.H)
    net.load_state_dict(torch.load(CKPT / f"{kind}-{tag}.pt"))
    net.eval()
    if K == 1:
        return net_policy(net, "choice" if kind == "supervised" else "mnlq")
    return supervised_policy(net) if kind == "supervised" else slate_policy(net)


def trace(policy, s, K, user, seed):
    sim = UserSim(SimConfig(strength=s, K=K), seed=seed)
    obs = sim.reset(users=np.array([user]))
    steps = []
    while obs["active"][0]:
        slate = policy(sim, obs)
        obs, r, done, info = sim.step(slate)
        steps.append({"slate": [int(i) for i in slate[0] if i >= 0], "clicked": int(info["clicked"][0]),
                      "p": round(float(info["p_click"][0]), 3), "sigma": round(float(info["sigma"][0]), 3),
                      "left": bool(info["left"][0])})
    return steps


if __name__ == "__main__":
    torch.set_num_threads(2)
    base = UserSim(SimConfig())
    items = [{"t": str(base.titles[i]), "junk": bool(base.junk[i]), "r": round(float(base.r_hat[:, i].mean()), 2),
              "g": [GENRES[j] for j in np.nonzero(base.genres[i])[0]]} for i in range(base.n_items)]
    users = [int(u) for u in np.random.default_rng(3).choice(base.n_users, N_USERS, replace=False)]
    out = {"items": items, "users": users, "traces": {}, "avg": {}, "regime": {}}
    for s in STRENGTHS:
        for K in SLATES:
            key = f"{s}|{K}"
            pols = {"supervised": load("supervised", s, K), "rl": load("mnlq", s, K)}
            out["traces"][key] = {name: [trace(p, s, K, u, 100 + j) for j, u in enumerate(users)] for name, p in pols.items()}
            sim = UserSim(SimConfig(strength=s, K=K), seed=0)
            au = np.random.default_rng(0).choice(sim.n_users, N_AVG, replace=False)
            out["avg"][key] = {}
            for name, p in pols.items():
                m = rollout(UserSim(SimConfig(strength=s, K=K), seed=0), p, users=au)
                out["avg"][key][name] = {k: round(float(np.mean(m[k])), 3) for k in ("return", "length", "junk_clicks", "ctr_first")}
            print("done", key, flush=True)
    for f in sorted((ROOT / "results/sim_slate").glob("*.json")):
        d = json.load(open(f))
        k = f"{d['_strength']}|{d['_K']}"
        out["regime"].setdefault(k, []).append({a: {m: d[a][m] for m in ("return", "length", "junk_clicks", "ctr_first")}
                                                 for a in ("supervised", "mnlq", "rating", "quality", "popular")})
    (ROOT / "web").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "web/data.json", "w"), separators=(",", ":"))
    print("wrote web/data.json", (ROOT / "web/data.json").stat().st_size // 1024, "KB")
