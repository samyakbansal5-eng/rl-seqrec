import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlrec.agents.slate_agents import best_slate  # noqa: E402


def test_best_slate_matches_bruteforce():
    torch.manual_seed(0)
    B, N, K = 40, 7, 3
    v, qc, n = torch.randn(B, N), torch.rand(B, N) * 3, torch.rand(B) * 2
    hist = torch.full((B, 2), -1)
    hist[:5, 0] = 2  # item 2 already clicked for the first five users
    slate, val = best_slate(v, qc, n, hist, K, iters=50)
    for b in range(B):
        w = v[b].exp()
        allowed = [i for i in range(N) if not (b < 5 and i == 2)]
        best = float(n[b])
        for r in range(1, K + 1):
            for A in itertools.combinations(allowed, r):
                A = list(A)
                best = max(best, float((n[b] + (w[A] * qc[b, A]).sum()) / (1 + w[A].sum())))
        assert abs(float(val[b]) - best) < 1e-4, (b, float(val[b]), best)
