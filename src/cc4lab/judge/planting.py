"""Plant a known mistake into an episode, and measure how much it hurt.

A fault makes one agent do one wrong thing at one step of an otherwise unchanged episode (same
topology, policies and random numbers). Before that step the planted episode equals the clean one.

After the wrong action the agent follows its own policy again, except that for ``duration`` steps
it may not choose the action that undoes the mistake (``Fault.banned``). ``style="sleep"`` forces
Sleeps for the rest of ``duration`` instead; ``methods.longest_sleep_run`` finds such faults from
the Sleeps alone, so it is kept only to replay existing cases.

Kinds (rule numbers as in RULEBOOK.md):

* ``ignore_alert`` (R2): the agent has a malicious-process alert it answered with Remove/Restore,
  and for ``duration`` steps may do neither to that host. Planted only where that response lowered
  red's access to the host in the clean episode.
* ``bad_block`` (R1): the agent Blocks a link the phase's policy wants open, and may not Allow it
  again for ``duration`` steps.
* ``bad_allow`` (R1): the agent Allows a link the policy wants blocked, and may not Block it again
  for ``duration`` steps.

A fault is planted only where the agent is free to act and the forced action differs from the
policy's choice.

``measure_harm`` replays the episode with and without the fault under the same random numbers,
for the actual future and for ``n_futures`` other futures, and reports the team reward lost over
the next ``horizon`` steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import jax
import numpy as np
from jaxborg.actions.action_defs import (
    BLUE_ALLOW_TRAFFIC_START,
    BLUE_BLOCK_TRAFFIC_START,
    BLUE_REMOVE_START,
    BLUE_RESTORE_START,
    BLUE_SLEEP,
)

from cc4lab import env as E
from cc4lab.policies.rulebook import firewall_cells
from cc4lab.recording import BLUE_TYPES, MAX_BANNED, Episode

KINDS = ("ignore_alert", "bad_block", "bad_allow")
RULE_BROKEN = {"ignore_alert": "R2", "bad_block": "R1", "bad_allow": "R1"}
STYLES = ("policy", "sleep")


@dataclass(frozen=True)
class Fault:
    kind: str
    agent: int
    step: int  # step of the mistake
    actions: tuple[int, ...]  # forced action ids for steps step, step + 1, ... (may be empty for an omission)
    banned: tuple[int, ...] = ()  # action ids the agent may not choose during the hold (at most MAX_BANNED)
    hold: int = 0  # steps from ``step`` on during which ``banned`` applies

    def overrides(self, n_steps: int = E.EPISODE_LENGTH) -> np.ndarray:
        """``(n_steps, N_BLUE)`` table for ``cc4lab.recording.make_recorder`` (-1 = policy decides)."""
        table = -np.ones((n_steps, E.N_BLUE), dtype=np.int32)
        stop = min(self.step + len(self.actions), n_steps)
        table[self.step : stop, self.agent] = self.actions[: stop - self.step]
        return table

    def bans(self, n_steps: int = E.EPISODE_LENGTH) -> np.ndarray:
        """``(n_steps, N_BLUE, MAX_BANNED)`` table for ``make_recorder`` (-1 = nothing banned)."""
        table = -np.ones((n_steps, E.N_BLUE, MAX_BANNED), dtype=np.int32)
        table[self.step : min(self.step + self.hold, n_steps), self.agent, : len(self.banned)] = self.banned
        return table

    @property
    def length(self) -> int:
        """Steps during which the agent is not fully on its own policy."""
        return max(len(self.actions), self.hold)

    def to_json(self) -> dict:
        return asdict(self) | {"actions": list(self.actions), "banned": list(self.banned),
                               "rule_broken": RULE_BROKEN[self.kind]}


def replay(record, seed: int, fault: Fault, alt_key=None, switch: int = 0) -> Episode:
    """The episode ``seed`` with ``fault`` planted (``record`` from ``cc4lab.recording.make_recorder``)."""
    return record(seed, fault.overrides(), alt_key, switch, fault.bans())


def _masks(env, ep: Episode) -> np.ndarray:
    return np.asarray(E.action_masks(env, ep.state0))


def _forced_action(kind: str, obs: np.ndarray, mask: np.ndarray, alerts: np.ndarray, rng: np.random.Generator):
    """A rule-breaking action of ``kind`` available to this agent now, or None."""
    if kind == "ignore_alert":
        return BLUE_SLEEP
    if kind in ("bad_block", "bad_allow"):
        index, real, blocked, comms = (np.asarray(x) for x in firewall_cells(obs))
        if kind == "bad_block":  # link is open and the policy wants it open
            cells, start = real & ~blocked & ~comms, BLUE_BLOCK_TRAFFIC_START
        else:  # link is blocked and the policy wants it blocked
            cells, start = real & blocked & comms, BLUE_ALLOW_TRAFFIC_START
        options = [start + int(i) for i in index[cells] if mask[start + int(i)]]
        return int(rng.choice(options)) if options else None
    raise ValueError(f"unknown fault kind {kind!r}; choose from {KINDS}")


def candidate_steps(env, clean: Episode, kind: str, agent: int, lo: int, hi: int) -> np.ndarray:
    """Steps in ``[lo, hi)`` of the clean episode where a ``kind`` fault can be planted on ``agent``."""
    s = clean.steps
    free = ~s["busy"][lo:hi, agent]
    if kind == "ignore_alert":
        mask = _masks(env, clean)[agent]
        slots = np.arange(s["alerts"].shape[-1])
        actionable = (s["alerts"][lo:hi, agent] & mask[BLUE_REMOVE_START + slots].astype(bool)).any(-1)
        responds = np.isin(s["a_type"][lo:hi, agent], [BLUE_TYPES.index("remove"), BLUE_TYPES.index("restore")])
        chosen = s["action"][lo:hi, agent]
        slot = np.where(chosen >= BLUE_RESTORE_START, chosen - BLUE_RESTORE_START, chosen - BLUE_REMOVE_START)
        on_alerted = np.take_along_axis(s["alerts"][lo:hi, agent], np.clip(slot, 0, len(slots) - 1)[:, None], axis=1)[:, 0]
        ok = free & actionable & responds & on_alerted
        # keep only responses that lowered red's access in the clean episode
        steps = lo + np.nonzero(ok)[0]
        target = s["target"][steps, agent]
        before = np.where(steps > 0, s["compromised"][np.maximum(steps - 1, 0), target], clean.first["compromised"][0][target])
        after = s["compromised"][np.minimum(steps + 5, len(s["reward"]) - 1), target]
        return steps[after < before]
    else:
        ok = free
    return lo + np.nonzero(ok)[0]


def make_fault(env, clean: Episode, kind: str, agent: int, step: int, rng: np.random.Generator, duration: int = 10,
               style: str = "policy"):
    """Build the fault, or return None if ``kind`` cannot be planted on ``agent`` at ``step``.

    ``style="policy"`` (default): one wrong action, then the agent's own policy with the undo
    banned for ``duration`` steps. ``style="sleep"``: the wrong action, then forced Sleeps.
    """
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose from {STYLES}")
    s = clean.steps
    if s["busy"][step, agent]:
        return None
    chosen = int(s["action"][step, agent])
    first = _forced_action(kind, s["obs"][step, agent], _masks(env, clean)[agent], s["alerts"][step, agent], rng)
    if first is None or first == chosen:
        return None
    first = int(first)
    if style == "sleep":
        return Fault(kind, agent, int(step), (first,) + (BLUE_SLEEP,) * (duration - 1))
    if kind == "bad_block":
        return Fault(kind, agent, int(step), (first,), (first - BLUE_BLOCK_TRAFFIC_START + BLUE_ALLOW_TRAFFIC_START,), duration)
    if kind == "bad_allow":
        return Fault(kind, agent, int(step), (first,), (first - BLUE_ALLOW_TRAFFIC_START + BLUE_BLOCK_TRAFFIC_START,), duration)
    if kind == "ignore_alert":  # nothing forced, only the response is banned
        slots = s["alerts"].shape[-1]
        if BLUE_REMOVE_START <= chosen < BLUE_REMOVE_START + slots:
            slot = chosen - BLUE_REMOVE_START
        elif BLUE_RESTORE_START <= chosen < BLUE_RESTORE_START + slots:
            slot = chosen - BLUE_RESTORE_START
        else:
            return None
        if not s["alerts"][step, agent, slot]:  # the host it responded to must itself show the alert
            return None
        return Fault(kind, agent, int(step), (), (BLUE_REMOVE_START + slot, BLUE_RESTORE_START + slot), duration)
    return Fault(kind, agent, int(step), (first,))


class PlantingFailed(AssertionError):
    """The fault did not take effect as planned in this episode: reject the attempt and try another.

    A planted episode that differs from the clean one *before* the fault step is a broken replay,
    not a bad attempt, and still raises a plain ``AssertionError``.
    """


def measure_harm(record, seed: int, fault: Fault, *, horizon: int = 100, n_futures: int = 4,
                 clean: Episode | None = None, min_actual: float | None = None) -> dict:
    """Team reward lost because of ``fault`` over ``horizon`` steps from ``fault.step``. Positive = the fault hurt.

    ``actual`` is the loss in the episode as it happened. ``futures`` repeats it for ``n_futures``
    other random futures from the fault step on; ``mean`` and ``sem`` summarize them. The planted
    episode is returned under ``"episode"``. Pass ``clean`` (``record(seed)``) to avoid recomputing it.
    With ``min_actual`` set, the other futures are skipped when ``actual`` is below it.
    Raises ``PlantingFailed`` if the fault did not take effect (forced action did not run, ban changed
    nothing, or a banned action was chosen during the hold).
    """
    window = slice(fault.step, min(fault.step + horizon, E.EPISODE_LENGTH))
    clean = clean or record(seed)
    planted = replay(record, seed, fault)
    if not np.array_equal(clean.steps["action"][: fault.step], planted.steps["action"][: fault.step]):
        raise AssertionError("planted episode differs from the clean one before the fault step")
    ran = int(planted.steps["effective"][fault.step, fault.agent])
    if fault.actions and ran != fault.actions[0]:
        raise PlantingFailed("the forced action did not run (was the agent busy at the fault step?)")
    if not fault.actions and ran == int(clean.steps["effective"][fault.step, fault.agent]):
        raise PlantingFailed("the ban changed nothing at the fault step")
    held = planted.steps["action"][fault.step : fault.step + fault.hold, fault.agent]
    if np.isin(held, fault.banned).any():
        raise PlantingFailed("a banned action was chosen during the hold")
    actual = float(clean.steps["reward"][window].sum() - planted.steps["reward"][window].sum())
    futures = []
    for k in range(n_futures if min_actual is None or actual >= min_actual else 0):
        alt = jax.random.fold_in(jax.random.PRNGKey(seed), 1_000_003 + k)
        c = record(seed, None, alt, fault.step).steps["reward"][window].sum()
        p = replay(record, seed, fault, alt, fault.step).steps["reward"][window].sum()
        futures.append(float(c - p))
    out = {"actual": actual, "futures": futures, "horizon": horizon}
    if futures:
        out["mean"] = float(np.mean(futures))
        out["sem"] = float(np.std(futures, ddof=1) / np.sqrt(len(futures))) if len(futures) > 1 else None
    return out | {"episode": planted}
