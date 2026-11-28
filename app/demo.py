"""Streamlit demo (v1).

    streamlit run app/demo.py

Page "Live session": one simulated MovieLens user, two recommenders side by side, same random draws, slate sizes 1, 3, 5.
Page "Average over many users": the same two recommenders on a few hundred held-out users.
Page "Regime map": when does RL beat supervised? Advantage by slate size K and long-term-effect strength s.
Page "Results": the reproduction tables and simulator results produced by scripts/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlrec.agents.sim_agents import RecNet, net_policy  # noqa: E402
from rlrec.agents.slate_agents import slate_policy, supervised_policy  # noqa: E402
from rlrec.sim.policies import POLICIES  # noqa: E402
from rlrec.sim.user_sim import SimConfig, UserSim, rollout  # noqa: E402

st.set_page_config(page_title="RL vs supervised recommender", layout="wide")
CKPT = ROOT / "results/checkpoints"
STRENGTHS = [0.0, 0.5, 1.0]
SLATES = [1, 3, 5]


@st.cache_resource
def load_net(kind, strength, K):
    tag = f"s{strength}" if K == 1 else f"K{K}-s{strength}"
    f = CKPT / f"{kind}-{tag}.pt"
    if not f.exists():
        return None
    sim = UserSim(SimConfig(strength=strength, K=K))
    net = RecNet(sim.n_users, sim.n_items, ("choice",) if kind == "supervised" else ("choice", "q", "n"), H=sim.cfg.H)
    net.load_state_dict(torch.load(f))
    net.eval()
    if K == 1:
        return net_policy(net, "choice" if kind == "supervised" else "mnlq")
    return supervised_policy(net) if kind == "supervised" else slate_policy(net)


def agent_options(strength, K):
    opts = {"Supervised next-click model": load_net("supervised", strength, K),
            "RL (MNL-Q, offline)": load_net("mnlq", strength, K),
            "Oracle: most clickable now (myopic)": POLICIES["myopic"],
            "Oracle: good items, no junk": POLICIES["quality"],
            "Popularity": POLICIES["popular"]}
    return {k: v for k, v in opts.items() if v is not None}


def run_session(policy, strength, K, user, seed):
    sim = UserSim(SimConfig(strength=strength, K=K), seed=seed)
    obs = sim.reset(users=np.array([user]))
    steps = []
    while obs["active"][0]:
        slate = policy(sim, obs)
        obs, r, done, info = sim.step(slate)
        items = [int(i) for i in slate[0] if i >= 0]
        clicked = int(info["clicked"][0])
        steps.append({"step": len(steps) + 1, "items": items, "clicked_item": clicked,
                      "junk_clicked": bool(info["junk_click"][0]), "p_click": float(info["p_click"][0]),
                      "satisfaction": float(info["sigma"][0]), "left": bool(info["left"][0])}, )
    return sim, steps


def describe(sim, step):
    parts = []
    for i in step["items"]:
        mark = ("⚠ " if sim.junk[i] else "") + str(sim.titles[i])
        parts.append(f"✔ {mark} [CLICKED]" if i == step["clicked_item"] else mark)
    return "  |  ".join(parts)


def regime_table():
    runs = {}
    for f in sorted((ROOT / "results/sim_slate").glob("*.json")):
        d = json.load(open(f))
        runs.setdefault((d["_K"], d["_strength"]), []).append(d)
    return runs


page = st.sidebar.radio("Page", ["Live session", "Average over many users", "Regime map", "Results"])

if page in ("Live session", "Average over many users"):
    st.title("Clicks now vs engagement later")
    st.caption("A simulated MovieLens user. Junk = popular but low-rated movies: easy to click, but they lower satisfaction "
               "and can make the user leave. Slate size K = how many movies are shown at once; the user clicks at most one.")
    c1, c2, c3, c4 = st.columns(4)
    strength = c1.select_slider("Long-term effect strength s", STRENGTHS, value=1.0)
    K = c2.select_slider("Slate size K", SLATES, value=5)
    user = c3.number_input("User id (0-6039)", 0, 6039, 42)
    seed = c4.number_input("Random seed", 0, 10_000, 7)
    opts = agent_options(strength, K)
    names = list(opts)
    if len(names) < 5:
        st.info("Trained agents not found; run `python scripts/train_demo_models.py` to add them. Showing oracles only.")

if page == "Live session":
    left, right = st.columns(2)
    for col, default in ((left, 0), (right, 1 if len(names) > 1 else 0)):
        with col:
            name = st.selectbox("Recommender", names, index=default, key=f"agent{default}")
            sim, steps = run_session(opts[name], strength, K, int(user), int(seed))
            clicks = sum(s["clicked_item"] >= 0 for s in steps)
            junk = sum(s["junk_clicked"] for s in steps)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Clicks in session", clicks)
            m2.metric("Session length", len(steps))
            m3.metric("Junk clicks", junk)
            m4.metric("First-step click prob.", f"{steps[0]['p_click']:.2f}")
            st.line_chart({"satisfaction": [s["satisfaction"] for s in steps]}, height=160)
            st.table(pd.DataFrame([{"step": s["step"], "shown (⚠ = junk)": describe(sim, s),
                                    "P(click)": round(s["p_click"], 2), "user left": "LEFT" if s["left"] else ""} for s in steps]
                                  ).set_index("step"))
elif page == "Average over many users":
    n_users = st.slider("Number of users", 50, 600, 300, step=50)
    rows = []
    for name in names:
        sim = UserSim(SimConfig(strength=strength, K=K), seed=int(seed))
        users = np.random.default_rng(int(seed)).choice(sim.n_users, n_users, replace=False)
        m = rollout(sim, opts[name], users=users)
        rows.append({"recommender": name, "clicks / session": float(np.mean(m["return"])),
                     "session length": float(np.mean(m["length"])), "junk clicks / session": float(np.mean(m["junk_clicks"])),
                     "first-slate click prob.": float(np.mean(m["ctr_first"]))})
    df = pd.DataFrame(rows).set_index("recommender")
    st.dataframe(df.style.format("{:.2f}"), width="stretch")
    st.bar_chart(df["clicks / session"])
    st.caption("Supervised wins or ties on first-slate click probability; the RL agent wins on clicks per session "
               "once long-term effects are on (s > 0), more so for larger K. At s = 0 it should not win (Proposition 2).")
elif page == "Regime map":
    st.title("When does RL beat supervised?")
    st.markdown("Advantage of the offline RL agent (MNL-Q) over the supervised top-K model, in clicks per session, "
                "by slate size K and long-term-effect strength s (3 seeds). **Blue = RL wins, red = supervised wins.**")
    runs = regime_table()
    if not runs:
        st.info("No results found in results/sim_slate.")
    else:
        Ks = sorted({k for k, _ in runs})
        Ss = sorted({s for _, s in runs})
        adv = pd.DataFrame({f"s = {s}": {f"K = {k}": 100 * np.mean([r["mnlq"]["return"] / r["supervised"]["return"] - 1
                                                                   for r in runs[(k, s)]]) for k in Ks} for s in Ss})
        st.dataframe(adv.style.format("{:+.1f}%").background_gradient(cmap="RdBu", vmin=-50, vmax=50), width="stretch")
        k_sel = st.select_slider("Slate size K for details", Ks, value=Ks[-1])
        rows = []
        for s in Ss:
            r = runs[(k_sel, s)]
            row = {"s": s}
            for a, lab in (("supervised", "Supervised"), ("mnlq", "MNL-Q (RL)"), ("rating", "Highest est. rating"), ("quality", "Oracle quality")):
                row[lab] = float(np.mean([x[a]["return"] for x in r]))
            row["Supervised junk clicks"] = float(np.mean([x["supervised"]["junk_clicks"] for x in r]))
            row["RL junk clicks"] = float(np.mean([x["mnlq"]["junk_clicks"] for x in r]))
            rows.append(row)
        st.subheader(f"Clicks per session, K = {k_sel}")
        st.dataframe(pd.DataFrame(rows).set_index("s").style.format("{:.2f}"), width="stretch")
        st.markdown("**Reading it.** At s = 0 nothing the user picks affects their future, so by Proposition 2 the myopic "
                    "(supervised) policy is optimal and RL loses a little to estimation noise. As s grows, junk clicks hurt "
                    "later sessions and RL pulls ahead; a larger slate gives the supervised model more room to fill with junk, "
                    "so the gap widens. A non-learned rating heuristic still beats our learned agent: a limitation.")
        if (ROOT / "results/fig_regime_map.png").exists():
            st.image(str(ROOT / "results/fig_regime_map.png"))
else:
    st.title("Results so far")
    for title, f in [("Simulator: regime map, advantage of RL over supervised (%)", "results/regime_map.md"),
                     ("Simulator: supervised vs RL, slate size 1", "results/sim_m1_table.md"),
                     ("Simulator: reference policies", "results/sim_sanity.md"),
                     ("Labarca et al. reproduction on RetailRocket", "results/nip_table.md"),
                     ("Lee & Oh synthetic experiment", "results/synthetic_table.md")]:
        st.subheader(title)
        p = ROOT / f
        st.markdown(p.read_text() if p.exists() else "_not produced yet_")
    for fig, cap in [("results/fig_regime_map.png", "Regime map over slate size and effect strength"),
                     ("results/fig_sim_m1.png", "Simulator: clicks per session as the long-term effect strength grows (K = 1)"),
                     ("results/fig_synthetic.png", "Episodic return on the synthetic budget MDP (Lee & Oh, Figure 1 setting)")]:
        if (ROOT / fig).exists():
            st.image(str(ROOT / fig), caption=cap)
