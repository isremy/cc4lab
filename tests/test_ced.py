"""Unit and integration tests for Counterfactual Effect Decomposition (Triantafyllou et al., 2025)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxborg.actions.encoding import (
    BLUE_ALLOW_TRAFFIC_START,
    BLUE_ANALYSE_START,
    BLUE_BLOCK_TRAFFIC_START,
    BLUE_DECOY_START,
    BLUE_MONITOR,
    BLUE_REMOVE_START,
    BLUE_RESTORE_END,
    BLUE_RESTORE_START,
    BLUE_SLEEP,
)

from cc4lab import actions as A
from cc4lab import ced as C
from cc4lab import env as E
from cc4lab import rollout as R
from cc4lab.policies.trivial import always_sleep, random_valid

HORIZON = 15


@pytest.fixture(scope="module")
def branch_world():
    env = E.make_env()
    _, s0 = E.reset(env, jax.random.PRNGKey(0))
    obs_key = jax.random.PRNGKey(100)
    # Advance 10 steps so red has started acting and state is non-trivial, then find an idle agent.
    s_t, _ = R.rollout(env, random_valid, s0, obs_key, 10)
    obs = jnp.stack([env.get_obs(s_t)[a] for a in E.BLUE_AGENTS])
    masks = E.action_masks(env, s_t)
    _, agent_keys = R.step_keys(obs_key, s_t.state.time)
    fac_0 = random_valid(agent_keys, obs, masks)
    keys = jnp.concatenate([obs_key[None], jax.random.split(jax.random.PRNGKey(200), 3)])
    return env, s_t, obs, masks, fac_0, keys


def _first_valid_in_range(mask_row: np.ndarray, start: int, end: int) -> int:
    rel = np.flatnonzero(mask_row[start:end])
    assert rel.size > 0
    return int(start + rel[0])


def test_null_intervention_produces_all_zeros(branch_world):
    env, s_t, _, _, fac_0, keys = branch_world
    fn = C.make_ced_fn(env, random_valid, HORIZON)
    agent_id = 0
    raw = fn(s_t, keys[:2], jnp.int32(agent_id), fac_0[agent_id], fac_0)
    res = C.summarize_ced(*raw)
    np.testing.assert_allclose(res.tcfe, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.tot_ase, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.sse, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.r_sse, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.ase_sv, 0.0, atol=1e-6)
    assert res.empty_replay_max_error == 0.0


@pytest.mark.parametrize("busy_mode", ["sleep_when_busy", "raw"])
@pytest.mark.parametrize("cost_mode", ["raw", "busy_corrected"])
def test_theorems_33_and_53_and_empty_replay(branch_world, busy_mode, cost_mode):
    env, s_t, _, masks, fac_0, keys = branch_world
    # Pick an idle agent if possible, and intervene with a valid Restore (duration 5).
    pending = np.asarray(s_t.state.blue_pending_ticks)
    agent_id = int(np.argmin(pending))
    alt = _first_valid_in_range(np.asarray(masks[agent_id]), int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))
    if alt == int(fac_0[agent_id]):
        alt = int(BLUE_SLEEP)

    fn = C.make_ced_fn(env, random_valid, HORIZON, cost_mode=cost_mode, busy_action_mode=busy_mode)
    raw = fn(s_t, keys, jnp.int32(agent_id), jnp.int32(alt), fac_0)
    res = C.summarize_ced(*raw)

    assert res.empty_replay_max_error == 0.0
    assert res.thm33_max_error < 1e-4
    assert res.thm53_max_error < 1e-3
    assert res.ase_sv.shape == (E.N_BLUE, keys.shape[0])


def test_null_player_invariance_in_ase_sv(branch_world):
    """If non-intervened agents always sleep (unresponsive to state), their ASE-SV must be 0."""
    env, s_t, _, masks, _, keys = branch_world
    agent_id = 0
    fac_0 = jnp.full((E.N_BLUE,), BLUE_SLEEP, dtype=jnp.int32)
    alt = _first_valid_in_range(np.asarray(masks[agent_id]), int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))

    def only_agent0_reacts(k, o, m):
        # Agent 0 picks random_valid, agents 1..4 always sleep (never change actions).
        rnd = random_valid(k, o, m)
        slp = always_sleep(k, o, m)
        return slp.at[0].set(rnd[0])

    fn = C.make_ced_fn(env, only_agent0_reacts, HORIZON)
    res = C.summarize_ced(*fn(s_t, keys[:2], jnp.int32(agent_id), jnp.int32(alt), fac_0))
    assert res.thm33_max_error < 1e-4
    assert res.thm53_max_error < 1e-4
    # Agents 1..4 take identical actions (Sleep) in fac and cf, so their Shapley scores are 0.
    np.testing.assert_allclose(res.ase_sv[1:], 0.0, atol=1e-6)
    np.testing.assert_allclose(res.ase_sv[0], res.tot_ase, atol=1e-4)


def test_tcfe_scan_matches_ced_tcfe(branch_world):
    env, s_t, _, masks, fac_0, keys = branch_world
    agent_id = 0
    alt = _first_valid_in_range(np.asarray(masks[agent_id]), int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))
    cands = jnp.asarray([BLUE_SLEEP, BLUE_MONITOR, alt], dtype=jnp.int32)

    scan_fn = C.make_tcfe_scan_fn(env, random_valid, HORIZON)
    y_fac, y_cf, tcfe = scan_fn(s_t, keys[0], jnp.int32(agent_id), cands, fac_0)

    ced_fn = C.make_ced_fn(env, random_valid, HORIZON)
    res = C.summarize_ced(*ced_fn(s_t, keys[:1], jnp.int32(agent_id), jnp.int32(alt), fac_0))
    assert float(y_fac) == pytest.approx(float(res.y_fac[0]), abs=1e-5)
    assert float(y_cf[2]) == pytest.approx(float(res.y_cf[0]), abs=1e-5)
    assert float(tcfe[2]) == pytest.approx(float(res.tcfe[0]), abs=1e-5)


def test_r_sse_icc_theorem_42_and_zero_variance_edge_case():
    env = E.make_env()
    _, s0 = E.reset(env, jax.random.PRNGKey(3))
    masks = E.action_masks(env, s0)
    fac_0 = jnp.full((E.N_BLUE,), BLUE_SLEEP, dtype=jnp.int32)
    alt = _first_valid_in_range(np.asarray(masks[0]), int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))

    # Stochastic policy + env: Theorem 4.2 must hold to float precision.
    delta_fn = C.make_r_sse_delta_fn(env, random_valid, 12)
    icc = C.compute_r_sse_icc(
        delta_fn, s0, agent_id=0, alt_action=alt, fac_actions_0=fac_0, horizon=12, block_size=4, n_outer=6, n_inner=4, seed=7
    )
    assert len(icc.psi) == 3
    assert icc.block_starts == [1, 5, 9]
    assert icc.block_ends == [4, 8, 12]
    assert np.isfinite(icc.psi).all()
    if icc.var_delta > 0.0:
        assert icc.thm42_error < 1e-6
    assert 0.0 <= icc.gini <= 1.0

    # Zero-effect intervention (alt == fac): var_delta == 0, must return zeros without NaN.
    icc_zero = C.compute_r_sse_icc(
        delta_fn, s0, agent_id=0, alt_action=int(BLUE_SLEEP), fac_actions_0=fac_0, horizon=12, block_size=4, n_outer=4, n_inner=3, seed=7
    )
    assert icc_zero.var_delta == 0.0
    np.testing.assert_array_equal(icc_zero.psi, np.zeros(3))
    assert icc_zero.thm42_error == 0.0


def test_busy_action_mode_sanitizes_ignored_submissions():
    """Verify sleep_when_busy removes phantom busy-tick Restore submissions in open-loop ASE replay."""
    env = E.make_env()
    _, s0 = E.reset(env, jax.random.PRNGKey(0))
    masks = E.action_masks(env, s0)
    restore_0 = _first_valid_in_range(np.asarray(masks[0]), int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))
    fac_0 = jnp.full((E.N_BLUE,), BLUE_SLEEP, dtype=jnp.int32)

    def submit_restore_agent0(k, o, m):
        del k, o, m
        return jnp.full((E.N_BLUE,), BLUE_SLEEP, dtype=jnp.int32).at[0].set(restore_0)

    # At s=0: fac does Sleep (idle at s=1..4), cf does Restore (busy at s=1..4).
    # In cf, agent 0 submits restore_0 at s=1..4 while busy (ignored by env).
    # Under sleep_when_busy, those ignored submissions become Sleep in ASE replay, so tot-ASE differs from raw.
    keys = jax.random.PRNGKey(42)[None]
    raw_res = C.summarize_ced(
        *C.make_ced_fn(env, submit_restore_agent0, 6, cost_mode="raw", busy_action_mode="raw")(
            s0, keys, jnp.int32(0), jnp.int32(restore_0), fac_0
        )
    )
    san_res = C.summarize_ced(
        *C.make_ced_fn(env, submit_restore_agent0, 6, cost_mode="raw", busy_action_mode="sleep_when_busy")(
            s0, keys, jnp.int32(0), jnp.int32(restore_0), fac_0
        )
    )
    assert raw_res.thm33_max_error < 1e-4
    assert san_res.thm33_max_error < 1e-4
    assert raw_res.empty_replay_max_error == 0.0
    assert san_res.empty_replay_max_error == 0.0
    # In raw mode, tot-ASE executes restore_0 at s=1..4 (not busy in ASE) unlike sleep_when_busy (sleeps at s=1..4).
    assert raw_res.tot_ase[0] != san_res.tot_ase[0]


def test_action_decoding_and_candidates(branch_world):
    env, s_t, obs, masks, fac_0, _ = branch_world
    mask0 = np.asarray(masks[0])
    # Decode one valid action from every action family.
    sample_actions = [
        int(BLUE_SLEEP),
        int(BLUE_MONITOR),
        _first_valid_in_range(mask0, int(BLUE_ANALYSE_START), int(BLUE_REMOVE_START)),
        _first_valid_in_range(mask0, int(BLUE_REMOVE_START), int(BLUE_RESTORE_START)),
        _first_valid_in_range(mask0, int(BLUE_RESTORE_START), int(BLUE_RESTORE_END)),
        _first_valid_in_range(mask0, int(BLUE_DECOY_START), int(BLUE_BLOCK_TRAFFIC_START)),
        _first_valid_in_range(mask0, int(BLUE_BLOCK_TRAFFIC_START), int(BLUE_ALLOW_TRAFFIC_START)),
        _first_valid_in_range(mask0, int(BLUE_ALLOW_TRAFFIC_START), int(E.ACTION_DIM)),
    ]
    labels = [A.describe_blue_action(a, 0, s_t.const) for a in sample_actions]
    assert labels[0] == "Sleep"
    assert labels[1] == "Monitor"
    assert labels[2].startswith("Analyse(")
    assert labels[3].startswith("Remove(")
    assert labels[4].startswith("Restore(")
    assert labels[5].startswith("Decoy(")
    assert labels[6].startswith("BlockTraffic(")
    assert labels[7].startswith("AllowTraffic(")

    cands = A.candidate_actions(obs, masks, s_t, agent_id=0, factual_action=int(fac_0[0]))
    assert int(fac_0[0]) not in cands
    assert len(cands) == len(set(cands))
    assert all(mask0[a] for a in cands)
