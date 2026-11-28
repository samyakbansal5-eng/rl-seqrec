"""Regime map figure and table: relative clicks/session advantage of MNL-Q over supervised top-K, by slate size K and strength s.
python scripts/plot_regime_map.py   (reads results/sim_slate/*.json; writes results/fig_regime_map.png, results/regime_map.md)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
runs = {}
for f in sorted((ROOT / "results/sim_slate").glob("*.json")):
    d = json.load(open(f))
    runs.setdefault((d["_K"], d["_strength"]), []).append(d)
Ks = sorted({k for k, _ in runs})
S = sorted({s for _, s in runs})
adv = np.zeros((len(Ks), len(S)))
se = np.zeros_like(adv)
for i, K in enumerate(Ks):
    for j, s in enumerate(S):
        r = runs[(K, s)]
        rel = np.array([x["mnlq"]["return"] / x["supervised"]["return"] - 1 for x in r]) * 100
        adv[i, j], se[i, j] = rel.mean(), rel.std()
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
im = ax[0].imshow(adv, cmap="RdBu", vmin=-50, vmax=50, origin="lower", aspect="auto")
ax[0].set_xticks(range(len(S)), [str(s) for s in S]); ax[0].set_yticks(range(len(Ks)), [str(k) for k in Ks])
ax[0].set_xlabel("long-term effect strength s"); ax[0].set_ylabel("slate size K")
for i in range(len(Ks)):
    for j in range(len(S)):
        ax[0].text(j, i, f"{adv[i, j]:+.0f}%", ha="center", va="center", fontsize=10)
ax[0].set_title("MNL-Q vs supervised, clicks / session")
for i, K in enumerate(Ks):
    ax[1].errorbar(S, adv[i], yerr=se[i], marker="o", capsize=3, label=f"K = {K}")
ax[1].axhline(0, color="gray", lw=0.8)
ax[1].set_xlabel("long-term effect strength s"); ax[1].set_ylabel("advantage (%)"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "results/fig_regime_map.png", dpi=180)
rows = ["| K \\ s | " + " | ".join(str(s) for s in S) + " |", "|---" * (len(S) + 1) + "|"]
for i, K in enumerate(Ks):
    rows.append(f"| {K} | " + " | ".join(f"{adv[i, j]:+.1f}% ± {se[i, j]:.1f}" for j in range(len(S))) + " |")
(ROOT / "results/regime_map.md").write_text("\n".join(rows) + "\n")
print("\n".join(rows))
