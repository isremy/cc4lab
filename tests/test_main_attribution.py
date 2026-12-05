"""Main attribution driver: the pure parts (no simulator)."""

import importlib
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from cc4lab.attribution import coalition_masks

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
main_attribution = importlib.import_module("main_attribution")


def test_primary_cost_mode_follows_whether_the_reference_can_restore():
    assert main_attribution.primary_cost_mode("L2") == "raw"
    assert main_attribution.primary_cost_mode("L1") == "raw"
    assert main_attribution.primary_cost_mode("sleep") == "raw"
    assert main_attribution.primary_cost_mode("L5") == "busy_corrected"


def test_key_zero_is_the_episode_key_and_the_rest_do_not_depend_on_k():
    keys = np.asarray(main_attribution.branch_keys(3, 5))
    assert keys.shape == (5, 2)
    assert np.array_equal(keys[0], np.asarray(jax.random.PRNGKey(3)))
    assert len({tuple(k) for k in keys}) == 5
    fresh = np.asarray(jax.random.split(jax.random.PRNGKey(main_attribution.FRESH_KEY_BASE + 3), 4))
    assert np.array_equal(keys[1:], fresh)


def test_summary_of_an_additive_game_gives_each_agent_its_own_weight():
    weights = np.array([[1.0, 2.0], [-3.0, -1.0], [0.0, 0.0], [5.0, 4.0], [-2.0, -2.0]])  # (agents, K)
    v = coalition_masks(5).astype(float) @ weights  # (32, K)
    s = main_attribution.summarize_attribution(v)
    np.testing.assert_allclose(s["shapley"], weights, atol=1e-4)
    np.testing.assert_allclose(s["loo"], weights, atol=1e-4)
    assert s["shapley_realized"] == pytest.approx(weights[:, 0].tolist())
    assert s["shapley_mean"] == pytest.approx(weights.mean(1).tolist())
    assert s["shapley_se"][2] == 0.0 and s["efficiency_max_error"] < 1e-4
    assert s["v_all_mean"] == pytest.approx(weights.sum(0).mean()) and s["v_none_mean"] == 0.0
