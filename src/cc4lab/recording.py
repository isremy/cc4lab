"""Record one episode step by step: decoded actions, what each agent saw, rule flags, simulator state.

Used by ``cc4lab.judge``. ``cc4lab.rollout`` keeps only actions and rewards. Extra inputs:

* ``overrides``: ``(T, N_BLUE)`` actions to force (-1 = the policy chooses).
* ``banned``: ``(T, N_BLUE, MAX_BANNED)`` action ids the policy may not choose at that step
  (-1 = nothing banned).
* ``alt_key`` / ``switch``: from absolute step ``switch`` on, use ``alt_key`` instead of the
  episode key (same episode up to ``switch``, then another random future).

The key schedule is ``cc4lab.rollout.step_keys`` and the reset key is the episode key, so
``record(seed)`` is the episode ``eval_checkpoint.py`` scores as episode ``seed``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxborg.actions.encoding import decode_blue_action
from jaxborg.constants import BLUE_MAX_OBSERVED_SUBNETS, NUM_SUBNETS, OBS_VECTOR_HOSTS_PER_SUBNET, SUBNET_NAMES
from jaxborg.observations import SUBNET_BLOCK_SIZE

from cc4lab import env as E
from cc4lab import rollout as R
from cc4lab.policies.rulebook import firewall_candidates, host_flags
from cc4lab.rules import rule_violations, traffic_action_kind

BLUE_TYPES = ("sleep", "monitor", "analyse", "remove", "restore", "decoy", "block", "allow")  # BLUE_ACTION_TYPE_* order
FLAG_NAMES = (
    "firewall_mismatch",
    "firewall_unaddressed",
    "firewall_violating",
    "contain_justified",
    "incident_unaddressed",
    "restore_unjustified",
)
"""Order of the last axis of ``steps["flags"]`` (see ``cc4lab.rules.rule_violations``)."""

MAX_BANNED = 2
"""Actions that can be banned for one agent at one step (last axis of the ``banned`` table)."""

_SLOTS, _H = BLUE_MAX_OBSERVED_SUBNETS, OBS_VECTOR_HOSTS_PER_SUBNET


class Episode(NamedTuple):
    state0: object  # env state after reset (holds ``.const``, the topology)
    steps: dict  # name -> numpy array with leading axis T (step t is index t)
    first: dict  # snapshot of the reset state, each with a leading axis of 1


def activity_flags(obs: jax.Array) -> jax.Array:
    """``(slots * H,)`` bool: the observation's ``network_connections`` bit per host slot (same slots as ``host_flags``)."""
    blocks = obs[1 : 1 + _SLOTS * SUBNET_BLOCK_SIZE].reshape(_SLOTS, SUBNET_BLOCK_SIZE)
    return (blocks[:, 3 * NUM_SUBNETS + _H : 3 * NUM_SUBNETS + 2 * _H] > 0.5).reshape(-1)


def _snapshot(st):
    s = st.state
    bits = (1 << jnp.arange(s.red_sessions.shape[0]))[:, None]
    return {
        "compromised": s.host_compromised.astype(jnp.int8),
        "red_mask": (s.red_sessions * bits).sum(0).astype(jnp.int8),  # bit r = red agent r has a session
        "red_activity": s.red_activity_this_step.astype(jnp.int8),  # 0 none, 1 scan, 2 exploit
        "detected": s.host_activity_detected | s.host_exploit_detected,
        "decoys": s.host_decoys.any(-1),
        "impact": s.red_impact_attempted,
        "blocked": s.blocked_zones,
        "phase": s.mission_phase,
        "red_active": s.red_agent_active,
        "pending_ticks": s.blue_pending_ticks,
        "pending_action": s.blue_pending_action,
    }


def make_recorder(env, policy, n_steps: int = E.EPISODE_LENGTH):
    """Returns ``record(seed, overrides=None, alt_key=None, switch=0, banned=None) -> Episode`` for ``policy``.

    Compiled once and reused. ``seed`` is an int (key ``PRNGKey(seed)``) or a PRNG key.

    Per step (index t = absolute step t), ``steps`` holds: ``obs`` before acting; ``policy_action``
    (the policy's choice), ``action`` (submitted, after overrides), ``effective`` (what ran: a busy
    agent keeps executing its pending action); ``busy``; the decoded ``a_type``/``target``/``src``/``dst``
    of ``effective``; ``kind`` (``cc4lab.rules.TRAFFIC_KINDS`` index or -1); ``flags``
    ``(N_BLUE, len(FLAG_NAMES))`` for the submitted action; ``alerts`` and ``activity``
    ``(N_BLUE, slots * H)``; ``fw_needs_fix`` ``(N_BLUE, slots, NUM_SUBNETS)``; ``reward``; and the
    post-step simulator snapshot (``compromised``, ``blocked``, ``phase``, ...).
    """
    agent_ids = jnp.arange(E.N_BLUE)

    def run(state0, key, overrides, banned, alt_key, switch):
        masks = E.action_masks(env, state0)
        action_ids = jnp.arange(masks.shape[-1])

        def body(st, xs):
            forced, ban = xs
            t = st.state.time
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = R.step_keys(jnp.where(t >= switch, alt_key, key), t)
            allowed = masks & ~(action_ids[None, None, :] == ban[:, :, None]).any(1)
            chosen = policy(agent_keys, obs, allowed)
            actions = jnp.where(forced >= 0, forced, chosen).astype(jnp.int32)
            busy = st.state.blue_pending_ticks > 0
            effective = jnp.where(busy, st.state.blue_pending_action, actions)
            a_type, target, _, src, dst = jax.vmap(decode_blue_action, in_axes=(0, 0, None))(
                effective, agent_ids, st.const
            )
            _, _, kind = jax.vmap(traffic_action_kind)(obs, effective)
            flags = rule_violations(obs, actions, masks, busy)
            _, needs_fix = jax.vmap(firewall_candidates)(obs, masks)
            _, st, reward, _, _ = E.step(env, env_key, st, actions)
            out = {
                "obs": obs,
                "policy_action": chosen,
                "action": actions,
                "effective": effective,
                "busy": busy,
                "a_type": a_type,
                "target": target,
                "src": src,
                "dst": dst,
                "kind": kind,
                "flags": jnp.stack([flags[n] for n in FLAG_NAMES], axis=-1),
                "alerts": jax.vmap(host_flags)(obs),
                "activity": jax.vmap(activity_flags)(obs),
                "fw_needs_fix": needs_fix,
                "reward": reward,
            } | _snapshot(st)
            return st, out

        _, steps = jax.lax.scan(body, state0, (overrides, banned))
        return steps

    run = jax.jit(run)
    no_overrides = jnp.full((n_steps, E.N_BLUE), -1, dtype=jnp.int32)
    no_bans = jnp.full((n_steps, E.N_BLUE, MAX_BANNED), -1, dtype=jnp.int32)

    def record(seed, overrides=None, alt_key=None, switch: int = 0, banned=None) -> Episode:
        key = jax.random.PRNGKey(seed) if isinstance(seed, int) else seed
        _, state0 = E.reset(env, key)
        forced = no_overrides if overrides is None else jnp.asarray(overrides, dtype=jnp.int32)
        if forced.shape != no_overrides.shape:
            raise ValueError(f"overrides must be {no_overrides.shape}, got {forced.shape}")
        bans = no_bans if banned is None else jnp.asarray(banned, dtype=jnp.int32)
        if bans.shape != no_bans.shape:
            raise ValueError(f"banned must be {no_bans.shape}, got {bans.shape}")
        if alt_key is None:
            alt_key, switch = key, 0
        steps = run(state0, key, forced, bans, alt_key, jnp.int32(switch))
        first = jax.tree.map(lambda x: np.asarray(x)[None], _snapshot(state0))
        return Episode(state0, {k: np.asarray(v) for k, v in steps.items()}, first)

    return record


def record_episode(env, policy, seed: int) -> Episode:
    """One full episode from ``PRNGKey(seed)`` (compiles each call; use ``make_recorder`` for several)."""
    return make_recorder(env, policy)(seed)


def host_names(const, active_ids) -> tuple[list[str], list[str]]:
    """CybORG-style names and roles (``router``/``server``/``user``) for the given global host ids."""
    sub = np.asarray(const.host_subnet)
    router, server = np.asarray(const.host_is_router), np.asarray(const.host_is_server)
    names, roles, counters = [], [], {}
    for h in active_ids:
        role = "router" if router[h] else "server" if server[h] else "user"
        n = counters.setdefault((sub[h], role), 0)
        counters[(sub[h], role)] += 1
        base = SUBNET_NAMES[sub[h]].lower()
        names.append(f"{base}_router" if role == "router" else f"{base}_{role}_host_{n}")
        roles.append(role)
    return names, roles


def agent_slot_hosts(const) -> np.ndarray:
    """``(N_BLUE, slots * H)`` global host id behind each agent's host slot, or -1 if the slot is empty.

    Slot ``r * H + k`` is the host an agent's Remove/Restore/Analyse action ``START + r * H + k``
    targets, and the host its ``alerts``/``activity`` bit ``r * H + k`` is about.
    """
    obs_subnets = np.asarray(const.blue_obs_subnets)[:, :_SLOTS]
    host_map = np.asarray(const.obs_host_map)[:, :_H]
    n_hosts = np.asarray(const.host_active).shape[0]
    out = -np.ones((obs_subnets.shape[0], _SLOTS * _H), dtype=int)
    for a, row in enumerate(obs_subnets):
        for r, sid in enumerate(row):
            if sid >= 0:
                hosts = host_map[sid]
                out[a, r * _H : (r + 1) * _H] = np.where(hosts < n_hosts, hosts, -1)
    return out
