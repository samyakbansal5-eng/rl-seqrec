"""Regime map: supervised vs MNL-Q (slate) over slate size K and long-term-effect strength s.

python scripts/run_sim_slate.py --Ks 1 3 5 --strengths 0 0.25 0.5 1.0 --seeds 0 1 2
Writes results/sim_slate/K<K>-s<strength>-seed<seed>.json and results/sim_slate_table.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rlrec.agents.sim_agents import collect_logs, train_offline  # noqa: E402
from rlrec.agents.slate_agents import slate_policy, supervised_policy, train_mnlq_slate  # noqa: E402
from rlrec.sim.policies import POLICIES  # noqa: E402
from rlrec.sim.user_sim import SimConfig, UserSim  # noqa: E402
from run_sim_m1 import evaluate, rating_policy  # noqa: E402

AGENTS = ["popular", "rating", "supervised", "mnlq", "myopic", "quality"]
LABEL = {"popular": "Popularity", "rating": "Highest estimated rating", "supervised": "Supervised (CE, top-K)",
         "mnlq": "Offline RL (MNL-Q slate, ours)", "myopic": "Oracle myopic", "quality": "Oracle quality"}


def run(K, strength, seed, log):
    torch.set_num_threads(1)
    cfg = SimConfig(strength=strength, K=K)
    sim = UserSim(cfg, seed=seed)
    rng = np.random.default_rng(seed)
    users = rng.permutation(sim.n_users)
    train_u, test_u = users[: int(0.8 * len(users))], users[int(0.8 * len(users)):]
    t0 = time.time()
    logs = collect_logs(sim, train_u, sessions_per_user=2, seed=seed)
    log(f"K={K} s={strength} seed={seed}: {len(logs['reward'])} logged transitions ({time.time() - t0:.0f}s)")
    pols = {n: POLICIES[n] for n in ("popular", "myopic", "quality")} | {"rating": rating_policy()}
    pols["supervised"] = supervised_policy(train_offline(sim, logs, "supervised", seed=seed))
    pols["mnlq"] = slate_policy(train_mnlq_slate(sim, logs, seed=seed))
    out = {}
    for name in AGENTS:
        out[name] = evaluate(cfg, pols[name], test_u, seed)
        log(f"  {name:10s} ctr1 {out[name]['ctr_first']:.3f}  return {out[name]['return']:.2f}  "
            f"len {out[name]['length']:.1f}  junk {out[name]['junk_clicks']:.2f}")
    out["_meta"] = {"secs": time.time() - t0, "n_logged": int(len(logs["reward"]))}
    return out


def table():
    rows = ["| K | strength s | agent | first-slate CTR | clicks / session | session length | junk clicks | seeds |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    by = {}
    for f in sorted((ROOT / "results/sim_slate").glob("*.json")):
        d = json.load(open(f))
        by.setdefault((d["_K"], d["_strength"]), []).append(d)
    for (K, s), runs in sorted(by.items()):
        for a in AGENTS:
            g = lambda k: np.array([r[a][k] for r in runs])
            rows.append(f"| {K} | {s} | {LABEL[a]} | {g('ctr_first').mean():.3f} | {g('return').mean():.2f} ± {g('return').std():.2f} | "
                        f"{g('length').mean():.1f} | {g('junk_clicks').mean():.2f} | {len(runs)} |")
    txt = "\n".join(rows) + "\n"
    (ROOT / "results/sim_slate_table.md").write_text(txt)
    return txt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ks", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--table_only", action="store_true")
    a = ap.parse_args()
    (ROOT / "results/sim_slate").mkdir(parents=True, exist_ok=True)
    if not a.table_only:
        for seed in a.seeds:
            for K in a.Ks:
                for s in a.strengths:
                    res = run(K, s, seed, lambda m: print(m, flush=True))
                    res["_K"], res["_strength"] = K, s
                    json.dump(res, open(ROOT / f"results/sim_slate/K{K}-s{s}-seed{seed}.json", "w"), indent=1)
    print(table())
