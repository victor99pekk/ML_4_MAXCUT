import numpy as np
import pytest

from gwmaxcut import cut_value, solve, solve_sdp
from helpers import brute_force, random_graph


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gw_is_bracketed_by_guarantee_and_sdp_bound(seed):
    W = random_graph(9, seed)
    best = brute_force(W)
    result = solve(W, trials=64, seed=0, polish=False)
    assert result["value"] == pytest.approx(cut_value(W, result["labels"]))
    assert 0.878 * best <= result["value"] <= best + 1e-9
    assert result["sdp_ub"] >= best


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_gw_accepts_negative_weights(scale):
    W = scale * random_graph(9, 0, signed=True)
    best = brute_force(W)
    plain, polished = (solve(W, trials=64, seed=0, polish=p) for p in (False, True))
    assert plain["value"] <= polished["value"] <= best * (1 + 1e-9)
    assert polished["value"] == pytest.approx(best)
    assert best <= plain["sdp_ub"] <= 1.2 * best


def test_upper_bound_holds_when_the_solver_is_inaccurate():
    for seed in range(5):
        W = random_graph(9, seed, signed=True)
        loose, tight = (solve_sdp(W, eps=eps)[1] for eps in (0.3, 1e-6))
        assert brute_force(W) <= tight * (1 + 1e-9)
        assert tight <= loose * (1 + 1e-6)


def test_sdp_reaches_a_known_optimum():
    # The SDP value of the 5-cycle is 5/2 * (1 + cos(36 degrees)); its maximum cut is 4.
    W = np.roll(np.eye(5), 1, axis=1)
    W += W.T
    V, bound = solve_sdp(W)
    exact = 2.5 * (1 + np.cos(np.pi / 5))
    assert bound == pytest.approx(exact, rel=1e-4)
    assert 0.25 * np.sum(W * (1 - V @ V.T)) == pytest.approx(exact, rel=1e-4)
