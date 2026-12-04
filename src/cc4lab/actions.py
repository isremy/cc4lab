"""Human-readable CC4 blue action decoding and counterfactual candidate selection."""

from __future__ import annotations

from typing import Callable

import jax
import numpy as np
from jaxborg.actions.encoding import (
    BLUE_ACTION_TYPE_ALLOW_TRAFFIC,
    BLUE_ACTION_TYPE_ANALYSE,
    BLUE_ACTION_TYPE_BLOCK_TRAFFIC,
    BLUE_ACTION_TYPE_DECOY,
    BLUE_ACTION_TYPE_MONITOR,
    BLUE_ACTION_TYPE_REMOVE,
    BLUE_ACTION_TYPE_RESTORE,
    BLUE_ACTION_TYPE_SLEEP,
    BLUE_MONITOR,
    BLUE_REMOVE_END,
    BLUE_REMOVE_START,
    BLUE_RESTORE_END,
    BLUE_RESTORE_START,
    BLUE_SLEEP,
    decode_blue_action,
)
from jaxborg.constants import SUBNET_NAMES

from cc4lab.policies.rulebook import firewall_rulebook

ACTION_TYPE_NAMES: dict[int, str] = {
    int(BLUE_ACTION_TYPE_SLEEP): "Sleep",
    int(BLUE_ACTION_TYPE_MONITOR): "Monitor",
    int(BLUE_ACTION_TYPE_ANALYSE): "Analyse",
    int(BLUE_ACTION_TYPE_REMOVE): "Remove",
    int(BLUE_ACTION_TYPE_RESTORE): "Restore",
    int(BLUE_ACTION_TYPE_DECOY): "Decoy",
    int(BLUE_ACTION_TYPE_BLOCK_TRAFFIC): "BlockTraffic",
    int(BLUE_ACTION_TYPE_ALLOW_TRAFFIC): "AllowTraffic",
}


def _subnet_name(idx: int) -> str:
    if 0 <= idx < len(SUBNET_NAMES):
        return SUBNET_NAMES[idx]
    return f"subnet_{idx}"


def describe_blue_action(action_idx: int, agent_id: int, const) -> str:
    """Return a concise human-readable label for a CC4 blue action index."""
    atype, host, _, src_sub, dst_sub = decode_blue_action(int(action_idx), int(agent_id), const)
    atype_i, host_i, src_i, dst_i = int(atype), int(host), int(src_sub), int(dst_sub)
    name = ACTION_TYPE_NAMES.get(atype_i, f"ActionType({atype_i})")
    if atype_i in (int(BLUE_ACTION_TYPE_SLEEP), int(BLUE_ACTION_TYPE_MONITOR)):
        return name
    if atype_i in (
        int(BLUE_ACTION_TYPE_ANALYSE),
        int(BLUE_ACTION_TYPE_REMOVE),
        int(BLUE_ACTION_TYPE_RESTORE),
        int(BLUE_ACTION_TYPE_DECOY),
    ):
        host_sub = int(const.host_subnet[host_i]) if 0 <= host_i < const.host_subnet.shape[0] else -1
        role = ""
        if 0 <= host_i < const.host_is_server.shape[0]:
            if bool(const.host_is_server[host_i]):
                role = ",srv"
            elif bool(const.host_is_router[host_i]):
                role = ",rtr"
        return f"{name}(h={host_i},{_subnet_name(host_sub)}{role})"
    if atype_i in (int(BLUE_ACTION_TYPE_BLOCK_TRAFFIC), int(BLUE_ACTION_TYPE_ALLOW_TRAFFIC)):
        return f"{name}({_subnet_name(src_i)}->{_subnet_name(dst_i)})"
    return f"{name}({action_idx})"


def action_type_name(action_idx: int, agent_id: int, const) -> str:
    """Return just the action family name (e.g., ``Restore``, ``Remove``, ``Sleep``)."""
    atype, *_ = decode_blue_action(int(action_idx), int(agent_id), const)
    return ACTION_TYPE_NAMES.get(int(atype), f"ActionType({int(atype)})")


def candidate_actions(
    obs: jax.Array,
    masks: jax.Array,
    state,
    agent_id: int,
    factual_action: int,
    *,
    logits_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
    top_k: int = 5,
    max_compromised_hosts: int = 3,
) -> list[int]:
    """Deduplicated list of valid alternative actions for ``agent_id`` (excluding ``factual_action``).

    Includes:
    1. Trivial baselines (``Sleep``, ``Monitor``).
    2. Firewall rulebook action (if it recommends a fix).
    3. Top-``k`` valid actions under ``logits_fn`` (if supplied).
    4. Targeted ``Remove`` and ``Restore`` actions on currently compromised hosts observed by ``agent_id``.
    """
    mask_i = np.asarray(masks[agent_id], dtype=bool)
    picked: list[int] = []
    seen = {int(factual_action)}

    def add(act: int) -> None:
        act = int(act)
        if 0 <= act < mask_i.size and mask_i[act] and act not in seen:
            seen.add(act)
            picked.append(act)

    add(int(BLUE_SLEEP))
    add(int(BLUE_MONITOR))

    rb_actions = np.asarray(firewall_rulebook(jax.random.PRNGKey(0), obs, masks))
    add(int(rb_actions[agent_id]))

    if logits_fn is not None and top_k > 0:
        logits_i = np.asarray(logits_fn(obs, masks)[agent_id], dtype=np.float64)
        logits_i = np.where(mask_i, logits_i, -np.inf)
        order = np.argsort(-logits_i)
        added_logits = 0
        for act in order:
            if not np.isfinite(logits_i[act]):
                break
            if int(act) not in seen:
                add(int(act))
                added_logits += 1
                if added_logits >= top_k:
                    break

    # Targeted Remove / Restore on hosts currently compromised or holding red sessions.
    comp = np.asarray(state.state.host_compromised, dtype=bool) | np.asarray(
        state.state.red_sessions, dtype=bool
    ).any(axis=0)
    if comp.any() and max_compromised_hosts > 0:
        const = state.const
        added_hosts: set[int] = set()
        for start, end in ((int(BLUE_REMOVE_START), int(BLUE_REMOVE_END)), (int(BLUE_RESTORE_START), int(BLUE_RESTORE_END))):
            for act in range(start, end):
                if not mask_i[act]:
                    continue
                _, host, *_ = decode_blue_action(act, int(agent_id), const)
                h = int(host)
                if 0 <= h < comp.size and comp[h]:
                    if h not in added_hosts and len(added_hosts) >= max_compromised_hosts:
                        continue
                    added_hosts.add(h)
                    add(act)

    return picked
