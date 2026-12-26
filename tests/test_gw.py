import numpy as np
import pytest

from gwmaxcut import cut_value, solve


def brute_force_max_cut(W):
    n = len(W)
    return max(cut_value(W, np.array([1] + [1 if (s >> i) & 1 else -1 for i in range(n - 1)]))
               for s in range(1 << (n - 1)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gw_is_bracketed_by_guarantee_and_sdp_bound(seed):
    W = np.triu(np.random.default_rng(seed).random((9, 9)), 1)
    W += W.T
    best = brute_force_max_cut(W)
    result = solve(W, trials=64, seed=0, polish=False)
    assert result["value"] == pytest.approx(cut_value(W, result["labels"]))
    assert 0.878 * best <= result["value"] <= best + 1e-9
    assert result["sdp_ub"] >= best - 1e-3
