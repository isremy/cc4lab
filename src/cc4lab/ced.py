"""Counterfactual Effect Decomposition (Triantafyllou et al., ICML 2025) for CC4.

Implements the bi-level causal explanation framework from:
    Stelios Triantafyllou, Aleksa Sukovic, Yasaman Zolfimoselo, Goran Radanovic,
    "Counterfactual Effect Decomposition in Multi-Agent Sequential Decision Making",
    ICML 2025 (arXiv:2410.12539v3).

Given a branch state ``S_t``, factual step-t joint action ``a_fac_0``, and a hard
intervention ``do(A_{i,t} := a_alt)`` on blue agent ``i``, over horizon ``H``:

* Level 1 (Section 3, Theorem 3.3):
    - ``TCFE = E[Y_cf - Y_fac]``
    - ``tot-ASE = E[Y_I(all) - Y_fac]``  (factual at t, counterfactual actions for t' > t)
    - ``SSE = E[Y_sse - Y_fac]``         (counterfactual at t, factual actions for t' > t)
    - ``r-SSE = E[Y_I(all) - Y_cf]``     (reverse state-specific effect)
    - Exact identity: ``TCFE == tot-ASE - r-SSE``.

* Level 2a (Section 5, Theorem 5.3):
    - ``ASE^N = E[Y_I(N) - Y_fac]`` for all 32 blue defender subsets ``N``
      (agents in ``N`` replay counterfactual actions for t' > t; agents outside ``N``
      replay factual actions).
    - ``ASE-SV``: exact Shapley values over ``ASE^N``, summing to ``tot-ASE``.

* Level 2b (Section 4, Theorem 4.2 & Algorithm 1):
    - ``r-SSE-ICC``: chronological Intrinsic Causal Contributions decomposing
      ``r-SSE`` across post-intervention state time steps (or blocks of consecutive
      steps per Appendix I.2) via nested conditional-variance estimation.

Compilation note: ``jaxborg.step_env`` compiles slowly on CPU when duplicated multiple
times inside a single ``jax.jit`` graph. We therefore factor execution into two small,
reusable single-``step_env`` jitted primitives (batched policy rollout and batched
open-loop replay) so compile time stays ~15-20s per primitive and is shared across
``make_tcfe_scan_fn``, ``make_ced_fn``, and ``make_r_sse_delta_fn``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxborg.actions.encoding import BLUE_RESTORE_END, BLUE_RESTORE_START, BLUE_SLEEP

from cc4lab import env as E
from cc4lab import rollout as R
from cc4lab.attribution import coalition_masks
from cc4lab.attribution.shapley import shapley_values
from cc4lab.failures import TERMS, per_subnet_terms

OUTCOME_MODES = ("total", *TERMS)
COST_MODES = ("raw", "busy_corrected")
BUSY_ACTION_MODES = ("raw", "sleep_when_busy")
BATCH_MODES = ("map", "vmap")

# Cache single-step_env jitted primitives so scan/ced/icc reuse the same XLA modules.
_ROLLOUT_CACHE: dict[tuple, object] = {}
_REPLAY_CACHE: dict[tuple, object] = {}


@dataclass(frozen=True)
class CEDResult:
    """Level-1 and Level-2a decomposition across ``K`` exogenous noise keys."""

    y_fac: np.ndarray  # (K,)
    y_cf: np.ndarray  # (K,)
    y_sse: np.ndarray  # (K,)
    y_ase: np.ndarray  # (32, K)
    tcfe: np.ndarray  # (K,)
    tot_ase: np.ndarray  # (K,)
    sse: np.ndarray  # (K,)
    r_sse: np.ndarray  # (K,)
    ase_sv: np.ndarray  # (N_BLUE, K)
    non_additivity: np.ndarray  # (K,) TCFE - (tot-ASE + SSE)
    thm33_max_error: float
    thm53_max_error: float
    empty_replay_max_error: float


@dataclass(frozen=True)
class ICCResult:
    """Level-2b temporal ``r-SSE-ICC`` decomposition (Algorithm 1, Theorem 4.2)."""

    block_starts: list[int]  # local post-intervention step index (1-based: S_{t+k})
    block_ends: list[int]  # inclusive 1-based end index
    r_sse: float
    var_delta: float
    unc_curve: np.ndarray  # (M + 1,) expected conditional variance at cuts 0..M
    icc: np.ndarray  # (M,) variance reduction per block
    psi: np.ndarray  # (M,) attributed r-SSE per block
    thm42_error: float
    gini: float


def _validate_modes(outcome_mode: str, cost_mode: str, busy_action_mode: str, batch_mode: str = "map") -> None:
    if outcome_mode not in OUTCOME_MODES:
        raise ValueError(f"outcome_mode must be one of {OUTCOME_MODES}, got {outcome_mode!r}")
    if cost_mode not in COST_MODES:
        raise ValueError(f"cost_mode must be one of {COST_MODES}, got {cost_mode!r}")
    if busy_action_mode not in BUSY_ACTION_MODES:
        raise ValueError(f"busy_action_mode must be one of {BUSY_ACTION_MODES}, got {busy_action_mode!r}")
    if batch_mode not in BATCH_MODES:
        raise ValueError(f"batch_mode must be one of {BATCH_MODES}, got {batch_mode!r}")


def split_step_keys(
    key_cond: jax.Array,
    key_non: jax.Array,
    local_step: jax.Array,
    abs_time: jax.Array,
    cut_k: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Per-step ``(env_key, agent_keys)`` split across causal noise bundle cut ``cut_k``.

    State bundle ``U^{S_{t+k}}`` (``k in 1..H``) pairs ``env_key`` from local step ``k - 1``
    (which drives ``S_{t+k-1} -> S_{t+k}``) with ``agent_keys`` from local step ``k``
    (which drives ``A_{.,t+k}``). Conditioning on the first ``cut_k`` bundles therefore uses:

    * ``key_cond`` for ``env_key`` when ``local_step < cut_k``, else ``key_non``;
    * ``key_cond`` for ``agent_keys`` when ``local_step <= cut_k``, else ``key_non``.

    ``cut_k = 0`` leaves all post-intervention noise unconditioned (all ``key_non``);
    ``cut_k = H`` conditions on all noise (all ``key_cond``).
    """
    env_k_cond, pol_k_cond = R.step_keys(key_cond, abs_time)
    env_k_non, pol_k_non = R.step_keys(key_non, abs_time)
    env_key = jnp.where(local_step < cut_k, env_k_cond, env_k_non)
    agent_keys = jnp.where(local_step <= cut_k, pol_k_cond, pol_k_non)
    return env_key, agent_keys


def _step_outcome(
    next_state,
    reward: jax.Array,
    actions: jax.Array,
    busy: jax.Array,
    outcome_mode: str,
    cost_mode: str,
) -> jax.Array:
    if outcome_mode == "total":
        val = reward
        if cost_mode == "busy_corrected":
            is_restore = (actions >= BLUE_RESTORE_START) & (actions < BLUE_RESTORE_END)
            val = val + (is_restore & busy).sum().astype(reward.dtype)
        return val
    term_idx = TERMS.index(outcome_mode)
    return per_subnet_terms(next_state.state, next_state.const)[:, term_idx].sum()


def _get_batch_rollout_fn(env, policy: R.Policy, horizon: int, outcome_mode: str, cost_mode: str, batch_mode: str):
    """Cached jitted ``(state, keys_cond (B,2), keys_non (B,2), cut_k, first_actions (B,5)) -> (y (B,), act (B,H,5), busy (B,H,5))``."""
    cache_key = (id(env), id(policy), horizon, outcome_mode, cost_mode, batch_mode)
    if cache_key in _ROLLOUT_CACHE:
        return _ROLLOUT_CACHE[cache_key]

    def run_one(state, masks, key_cond, key_non, cut_k, first_actions):
        def body(st, local_step):
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = split_step_keys(key_cond, key_non, local_step, st.state.time, cut_k)
            pol_actions = policy(agent_keys, obs, masks)
            actions = jnp.where(local_step == 0, first_actions, pol_actions)
            busy = st.state.blue_pending_ticks > 0
            _, next_st, reward, _, _ = E.step(env, env_key, st, actions)
            step_val = _step_outcome(next_st, reward, actions, busy, outcome_mode, cost_mode)
            return next_st, (step_val, actions, busy)

        _, (vals, actions_seq, busy_seq) = jax.lax.scan(body, state, jnp.arange(horizon))
        return vals.sum(), actions_seq, busy_seq

    def batch_fn(state, keys_cond, keys_non, cut_k, first_actions_batch):
        masks = E.action_masks(env, state)
        if batch_mode == "vmap":
            return jax.vmap(lambda kc, kn, fa: run_one(state, masks, kc, kn, cut_k, fa))(
                keys_cond, keys_non, first_actions_batch
            )
        return jax.lax.map(
            lambda inp: run_one(state, masks, inp[0], inp[1], cut_k, inp[2]),
            (keys_cond, keys_non, first_actions_batch),
        )

    compiled = jax.jit(batch_fn)
    _ROLLOUT_CACHE[cache_key] = compiled
    return compiled


def _get_batch_replay_fn(
    env, horizon: int, outcome_mode: str, cost_mode: str, busy_action_mode: str, batch_mode: str
):
    """Cached jitted ``(state, keys_cond (B,2), keys_non (B,2), cut_k, actions (B,H,5), src_busy (B,H,5)) -> y (B,)``.

    When ``busy_action_mode == "sleep_when_busy"``, any action that was submitted while busy
    in its source rollout (``src_busy == True``) AND would now execute because the agent is
    idle in the replay (``busy_replay == False``) is replaced with ``BLUE_SLEEP``. This
    eliminates phantom executions from multi-tick action duration desync while preserving
    exact identity (zero effect) whenever the replay timers match the source rollout.
    """
    cache_key = (id(env), horizon, outcome_mode, cost_mode, busy_action_mode, batch_mode)
    if cache_key in _REPLAY_CACHE:
        return _REPLAY_CACHE[cache_key]

    def replay_one(state, key_cond, key_non, cut_k, actions_seq, src_busy_seq):
        def body(st, inp):
            local_step, actions, src_busy = inp
            env_key, _ = split_step_keys(key_cond, key_non, local_step, st.state.time, cut_k)
            busy_replay = st.state.blue_pending_ticks > 0
            if busy_action_mode == "sleep_when_busy":
                actions = jnp.where(src_busy & (~busy_replay), jnp.int32(BLUE_SLEEP), actions)
            _, next_st, reward, _, _ = E.step(env, env_key, st, actions)
            step_val = _step_outcome(next_st, reward, actions, busy_replay, outcome_mode, cost_mode)
            return next_st, step_val

        _, vals = jax.lax.scan(body, state, (jnp.arange(horizon), actions_seq, src_busy_seq))
        return vals.sum()

    def batch_fn(state, keys_cond, keys_non, cut_k, actions_batch, src_busy_batch):
        if batch_mode == "vmap":
            return jax.vmap(lambda kc, kn, a, b: replay_one(state, kc, kn, cut_k, a, b))(
                keys_cond, keys_non, actions_batch, src_busy_batch
            )
        return jax.lax.map(
            lambda inp: replay_one(state, inp[0], inp[1], cut_k, inp[2], inp[3]),
            (keys_cond, keys_non, actions_batch, src_busy_batch),
        )

    compiled = jax.jit(batch_fn)
    _REPLAY_CACHE[cache_key] = compiled
    return compiled


def make_tcfe_scan_fn(
    env,
    policy: R.Policy,
    horizon: int,
    *,
    outcome_mode: str = "total",
    cost_mode: str = "raw",
    batch_mode: str = "map",
):
    """Return ``(state, key, agent_id, candidates (M,), fac_actions_0) -> (y_fac, y_cf (M,), tcfe (M,))``.

    Fast screening function for Level-1 TCFE over many candidate alternative actions without
    running the 32 ASE coalitions.
    """
    _validate_modes(outcome_mode, cost_mode, "raw", batch_mode)
    rollout_batch = _get_batch_rollout_fn(env, policy, horizon, outcome_mode, cost_mode, batch_mode)
    full_cut = jnp.int32(horizon)

    def scan_fn(state, key, agent_id, candidates, fac_actions_0):
        candidates = jnp.asarray(candidates, dtype=jnp.int32)
        m = candidates.shape[0]
        # Stack factual first, followed by all M counterfactuals, into one batched rollout call.
        cf_first = jnp.broadcast_to(fac_actions_0[None, :], (m, E.N_BLUE)).at[:, agent_id].set(candidates)
        first_all = jnp.concatenate([fac_actions_0[None, :], cf_first], axis=0)
        keys_all = jnp.broadcast_to(key[None, :], (m + 1, 2))
        y_all, _, _ = rollout_batch(state, keys_all, keys_all, full_cut, first_all)
        y_fac = y_all[0]
        y_cf = y_all[1:]
        return y_fac, y_cf, y_cf - y_fac

    return scan_fn


def make_ced_fn(
    env,
    policy: R.Policy,
    horizon: int,
    *,
    outcome_mode: str = "total",
    cost_mode: str = "raw",
    busy_action_mode: str = "sleep_when_busy",
    batch_mode: str = "map",
):
    """Return ``(state, keys (K, 2), agent_id, alt_action, fac_actions_0) -> (y_fac, y_cf, y_sse, y_ase)``.

    Computes all Level-1 and Level-2a counterfactual outcomes across ``K`` exogenous keys:
    ``y_fac (K,)``, ``y_cf (K,)``, ``y_sse (K,)``, and ``y_ase (32, K)``.
    """
    _validate_modes(outcome_mode, cost_mode, busy_action_mode, batch_mode)
    rollout_batch = _get_batch_rollout_fn(env, policy, horizon, outcome_mode, cost_mode, batch_mode)
    replay_batch = _get_batch_replay_fn(env, horizon, outcome_mode, cost_mode, busy_action_mode, batch_mode)
    all_masks = jnp.asarray(coalition_masks(E.N_BLUE))  # (32, N_BLUE)
    n_c = all_masks.shape[0]
    full_cut = jnp.int32(horizon)

    def ced_fn(state, keys, agent_id, alt_action, fac_actions_0):
        keys = jnp.asarray(keys)
        k_n = keys.shape[0]
        cf_actions_0 = fac_actions_0.at[agent_id].set(alt_action)

        # 1. Run factual and counterfactual policy rollouts across all K keys in one batch (2*K).
        keys_2k = jnp.concatenate([keys, keys], axis=0)
        first_2k = jnp.concatenate(
            [
                jnp.broadcast_to(fac_actions_0[None, :], (k_n, E.N_BLUE)),
                jnp.broadcast_to(cf_actions_0[None, :], (k_n, E.N_BLUE)),
            ],
            axis=0,
        )
        y_2k, act_2k, busy_2k = rollout_batch(state, keys_2k, keys_2k, full_cut, first_2k)
        y_fac, y_cf = y_2k[:k_n], y_2k[k_n:]
        a_fac, a_cf = act_2k[:k_n], act_2k[k_n:]  # (K, H, 5)
        b_fac, b_cf = busy_2k[:k_n], busy_2k[k_n:]  # (K, H, 5)

        # 2. Build SSE sequences (K, H, 5) and all 32*K ASE sequences in one batched replay call.
        sse_act = a_fac.at[:, 0, :].set(cf_actions_0)
        sse_busy = b_fac.at[:, 0, :].set(False)

        # (32, K, H, 5): agent j in coalition c replays a_cf (carrying b_cf); outside replays a_fac (no desync).
        mask_b = all_masks[:, None, None, :]
        ase_act = jnp.where(mask_b, a_cf[None, ...], a_fac[None, ...]).at[:, :, 0, :].set(fac_actions_0)
        ase_busy = jnp.where(mask_b, b_cf[None, ...], False).at[:, :, 0, :].set(False)

        all_replay_act = jnp.concatenate([sse_act, ase_act.reshape(n_c * k_n, horizon, E.N_BLUE)], axis=0)
        all_replay_busy = jnp.concatenate([sse_busy, ase_busy.reshape(n_c * k_n, horizon, E.N_BLUE)], axis=0)
        all_replay_keys = jnp.tile(keys, (n_c + 1, 1))

        y_replays = replay_batch(state, all_replay_keys, all_replay_keys, full_cut, all_replay_act, all_replay_busy)
        y_sse = y_replays[:k_n]
        y_ase = y_replays[k_n:].reshape(n_c, k_n)
        return y_fac, y_cf, y_sse, y_ase

    return ced_fn


def summarize_ced(y_fac, y_cf, y_sse, y_ase) -> CEDResult:
    """Compute Level-1 and Level-2a decomposition metrics and theorem checks from raw outcomes."""
    y_fac_np = np.asarray(y_fac, dtype=np.float64)
    y_cf_np = np.asarray(y_cf, dtype=np.float64)
    y_sse_np = np.asarray(y_sse, dtype=np.float64)
    y_ase_np = np.asarray(y_ase, dtype=np.float64)  # (32, K)

    tcfe = y_cf_np - y_fac_np
    tot_ase = y_ase_np[-1] - y_fac_np
    sse = y_sse_np - y_fac_np
    r_sse = y_ase_np[-1] - y_cf_np

    ase_game = y_ase_np - y_fac_np[None, :]
    ase_sv = np.asarray(shapley_values(ase_game), dtype=np.float64)  # (N_BLUE, K)

    thm33_err = float(np.max(np.abs(tcfe - (tot_ase - r_sse))))
    thm53_err = float(np.max(np.abs(ase_sv.sum(axis=0) - tot_ase)))
    empty_err = float(np.max(np.abs(y_ase_np[0] - y_fac_np)))
    non_add = tcfe - (tot_ase + sse)

    return CEDResult(
        y_fac=y_fac_np,
        y_cf=y_cf_np,
        y_sse=y_sse_np,
        y_ase=y_ase_np,
        tcfe=tcfe,
        tot_ase=tot_ase,
        sse=sse,
        r_sse=r_sse,
        ase_sv=ase_sv,
        non_additivity=non_add,
        thm33_max_error=thm33_err,
        thm53_max_error=thm53_err,
        empty_replay_max_error=empty_err,
    )


def gini_coefficient(values: np.ndarray) -> float:
    """Gini concentration index in ``[0, 1]`` over non-negative magnitudes (Section 6.2)."""
    x = np.abs(np.asarray(values, dtype=np.float64)).ravel()
    if x.size <= 1 or np.all(x == 0):
        return 0.0
    x = np.sort(x)
    n = x.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * x) / (n * np.sum(x)))


def make_r_sse_delta_fn(
    env,
    policy: R.Policy,
    horizon: int,
    *,
    outcome_mode: str = "total",
    cost_mode: str = "raw",
    busy_action_mode: str = "sleep_when_busy",
    batch_mode: str = "map",
):
    """Return ``(state, keys_cond (H1, 2), keys_non (H1, H2, 2), cut_k, agent_id, alt_action, fac_actions_0) -> delta_y (H1, H2)``.

    Computes ``Delta Y = Y_{I_cf} - Y_{a_{i,t}}`` for each nested noise pair in Algorithm 1.
    """
    _validate_modes(outcome_mode, cost_mode, busy_action_mode, batch_mode)
    rollout_batch = _get_batch_rollout_fn(env, policy, horizon, outcome_mode, cost_mode, batch_mode)
    replay_batch = _get_batch_replay_fn(env, horizon, outcome_mode, cost_mode, busy_action_mode, batch_mode)

    def batch_fn(state, keys_cond, keys_non, cut_k, agent_id, alt_action, fac_actions_0):
        h1, h2 = keys_non.shape[0], keys_non.shape[1]
        n_tot = h1 * h2
        flat_cond = jnp.repeat(keys_cond, h2, axis=0)
        flat_non = keys_non.reshape(n_tot, 2)
        cf_actions_0 = fac_actions_0.at[agent_id].set(alt_action)
        cf_first = jnp.broadcast_to(cf_actions_0[None, :], (n_tot, E.N_BLUE))

        y_cf, a_cf, b_cf = rollout_batch(state, flat_cond, flat_non, cut_k, cf_first)
        i_cf_act = a_cf.at[:, 0, :].set(fac_actions_0)
        i_cf_busy = b_cf.at[:, 0, :].set(False)
        y_i = replay_batch(state, flat_cond, flat_non, cut_k, i_cf_act, i_cf_busy)
        return (y_i - y_cf).reshape(h1, h2)

    return batch_fn


def compute_r_sse_icc(
    delta_fn,
    state,
    agent_id: int,
    alt_action: int,
    fac_actions_0: jax.Array,
    horizon: int,
    *,
    block_size: int = 1,
    n_outer: int = 20,
    n_inner: int = 10,
    seed: int = 0,
    ddof: int = 1,
) -> ICCResult:
    """Estimate Level-2b ``r-SSE-ICC`` via Algorithm 1 (Section 4 & Appendix G/I.2)."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if n_outer < 1 or n_inner < (2 if ddof == 1 else 1):
        raise ValueError(f"need n_outer >= 1 and n_inner >= {2 if ddof == 1 else 1}, got ({n_outer}, {n_inner})")

    cuts = list(range(0, horizon, block_size))
    if cuts[-1] != horizon:
        cuts.append(horizon)
    n_blocks = len(cuts) - 1
    block_starts = [cuts[b] + 1 for b in range(n_blocks)]
    block_ends = [cuts[b + 1] for b in range(n_blocks)]

    root = jax.random.PRNGKey(seed)
    cut_keys = jax.random.split(root, n_blocks + 1)

    dummy_cond = jnp.zeros((n_outer, 2), dtype=jnp.uint32)
    uncond_non = jax.random.split(cut_keys[0], n_outer * n_inner).reshape(n_outer, n_inner, 2)
    delta_0 = np.asarray(
        delta_fn(state, dummy_cond, uncond_non, jnp.int32(0), jnp.int32(agent_id), jnp.int32(alt_action), fac_actions_0),
        dtype=np.float64,
    )
    r_sse = float(delta_0.mean())
    var_delta = float(delta_0.var(ddof=ddof))

    unc_curve = np.zeros(n_blocks + 1, dtype=np.float64)
    unc_curve[0] = var_delta
    unc_curve[-1] = 0.0

    if var_delta > 0.0:
        for b in range(1, n_blocks):
            k_outer, k_inner = jax.random.split(cut_keys[b])
            keys_cond = jax.random.split(k_outer, n_outer)
            keys_non = jax.random.split(k_inner, n_outer * n_inner).reshape(n_outer, n_inner, 2)
            delta_b = np.asarray(
                delta_fn(
                    state,
                    keys_cond,
                    keys_non,
                    jnp.int32(cuts[b]),
                    jnp.int32(agent_id),
                    jnp.int32(alt_action),
                    fac_actions_0,
                ),
                dtype=np.float64,
            )
            unc_curve[b] = float(delta_b.var(axis=1, ddof=ddof).mean())

    icc = unc_curve[:-1] - unc_curve[1:]
    if var_delta > 0.0:
        psi = (icc / var_delta) * r_sse
    else:
        psi = np.zeros(n_blocks, dtype=np.float64)

    thm42_err = float(abs(psi.sum() - r_sse)) if var_delta > 0.0 else 0.0
    return ICCResult(
        block_starts=block_starts,
        block_ends=block_ends,
        r_sse=r_sse,
        var_delta=var_delta,
        unc_curve=unc_curve,
        icc=icc,
        psi=psi,
        thm42_error=thm42_err,
        gini=gini_coefficient(psi),
    )
