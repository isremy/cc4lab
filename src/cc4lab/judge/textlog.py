"""Turn a recorded episode into the plain-text log an LLM judge reads.

The log has a ``preamble`` (network, who defends what, actions, optionally the team's rules) and
one entry per step: what each blue agent saw before acting (alerts on its hosts, firewall links
that disagree with the phase's policy) and what it did. Entries after the first of a window
abbreviate what has not changed since the previous step. Rule-checker labels from
``cc4lab.rules`` appear only with ``hints=True``.

``view="blue"`` shows what blue agents observed plus the team reward. ``view="full"`` adds a line
per step with the hosts red controls.
"""

from __future__ import annotations

import numpy as np
from jaxborg.constants import BLUE_MAX_OBSERVED_SUBNETS, SUBNET_NAMES
from jaxborg.observations import CYBORG_POS_TO_JAX_ID

from cc4lab import env as E
from cc4lab.recording import BLUE_TYPES, FLAG_NAMES, Episode, agent_slot_hosts, host_names
from cc4lab.rules import TRAFFIC_KINDS

VIEWS = ("blue", "full")
DURATIONS = {"sleep": 1, "monitor": 1, "analyse": 2, "remove": 3, "restore": 5, "decoy": 2, "block": 1, "allow": 1}
"""Steps each action takes (jaxborg ``actions/duration.py``)."""

# from RULEBOOK.md (sections 4, 5.2, 5.3, 7, 12)
RULES_TEXT = """Team rulebook (the project's reference policy, RULEBOOK.md; each agent applies it to its own zones, from what it can see):
R1 Firewall. Keep every link into your zones in line with the current mission phase's communication policy:
   Block a link the policy wants blocked, Allow a link the policy wants open. Creating a disagreement
   (Blocking a link the policy keeps open, or Allowing one it keeps blocked) is a violation.
R2 Remove. If one of your hosts shows a malicious-process alert, Remove it. Leaving a flagged host
   unanswered is a violation.
R4 Restore (optional escalation, off in the primary reference). A host that shows a malicious-process alert
   may be Restored instead, for example when Remove did not clear it. Restoring a host that shows no alert
   is a violation: Restore costs the team 1 point and takes the host out of service while it runs.
There is no containment rule (R3 Contain was dropped from the rulebook): a Block the policy does not ask
for is a deviation from the rulebook even when the destination zone shows alerts.
Priority: R1 comes before R2 and R4. When no rule applies, the agent idles (Sleep)."""

# older three-rule text, kept so existing cases can be read and converted (cases.with_view)
RULES_TEXT_V1 = """Team rules (what a careful defender is expected to do; each agent applies them to its own zones):
R1 Firewall. Keep every link into your zones in line with the current mission phase's policy: Block a link
   the policy wants blocked, Allow a link the policy wants open. Do not Block a link the policy wants open
   and do not Allow one it wants blocked.
R2 Respond. If one of your hosts shows a malicious-process alert, Remove it (or Restore it). Do not ignore it.
R3 Do not Restore a host that shows no malicious-process alert: Restore costs the team 1 point and takes the
   host out of service while it runs.
R1 comes before R2 when both apply. When neither applies, doing nothing (Sleep) is acceptable."""


def agent_name(i: int) -> str:
    return f"blue_{i}"


def _zone(sid: int) -> str:
    return SUBNET_NAMES[sid].lower()


class LogContext:
    """Names and static topology for one episode (hosts, zones, who defends what)."""

    def __init__(self, ep: Episode):
        const = ep.state0.const
        self.const = const
        n = np.asarray(const.host_active).shape[0]
        active = np.nonzero(np.asarray(const.host_active))[0]
        names, _ = host_names(const, active)
        self.host_name = {int(h): nm for h, nm in zip(active, names)}
        self.n_hosts = n
        self.slot_hosts = agent_slot_hosts(const)  # (N_BLUE, slots * H)
        self.obs_subnets = np.asarray(const.blue_obs_subnets)[:, :BLUE_MAX_OBSERVED_SUBNETS]
        self.host_subnet = np.asarray(const.host_subnet)
        self.comms = np.asarray(const.comms_policy)  # (phase, dst, src): link should be blocked
        self.phase_boundaries = np.asarray(const.phase_boundaries).tolist()
        self.col_subnet = np.asarray(CYBORG_POS_TO_JAX_ID)  # observation column -> subnet id

    def host(self, h: int) -> str:
        return self.host_name.get(int(h), f"host_{int(h)}")

    def zones_of(self, a: int) -> list[str]:
        return [_zone(s) for s in self.obs_subnets[a] if s >= 0]


def preamble(ctx: LogContext, *, include_rules: bool = True, view: str = "blue") -> str:
    """Static description shared by every step of the episode."""
    lines = [
        "Setting: a computer network split into zones is defended by five blue agents against automated red",
        "attackers. Each blue agent defends its own zone(s) and sees only alerts from hosts in them. The team",
        "shares one reward per step. It is zero or negative: points are lost when red damages hosts, when",
        "ordinary users cannot work (for example because a link they need is blocked, or their host is being",
        "restored), and 1 point per Restore. The episode has 500 steps in three mission phases.",
        "",
        "Blue agents and the hosts they defend:",
    ]
    for a in range(E.N_BLUE):
        hosts = [ctx.host(h) for h in ctx.slot_hosts[a] if h >= 0]
        lines.append(f"  {agent_name(a)}: zones {', '.join(ctx.zones_of(a))}; hosts {', '.join(hosts)}")
    lines += [
        "",
        "Actions (one per agent per step; an agent that is busy finishing an earlier action cannot start a new one):",
        "  Sleep (1 step): do nothing.   Monitor (1): collect alerts.   Analyse HOST (2): inspect a host.",
        "  Remove HOST (3): kill red's user-level processes on a host.",
        "  Restore HOST (5): wipe a host back to a clean state; costs 1 point and interrupts the host.",
        "  DeployDecoy HOST (2): put a fake service on a host.",
        "  Block SRC->DST (1): stop traffic from zone SRC into zone DST.   Allow SRC->DST (1): reopen it.",
        "",
        "What blue can see: a 'malicious process' alert means an exploit was detected on that host; a 'network",
        "activity' alert means suspicious connections were detected. Alerts are imperfect: red can be present",
        "on a host without any alert.",
        "",
        "Mission phases and firewall policy (links that must be blocked; every other link must be open):",
    ]
    b = ctx.phase_boundaries + [E.EPISODE_LENGTH]
    for p in range(ctx.comms.shape[0]):
        lines.append(f"  Phase {p} (steps {b[p]}-{b[p + 1] - 1}):")
        for dst in range(ctx.comms.shape[1]):
            srcs = [_zone(s) for s in np.nonzero(ctx.comms[p, dst])[0] if s != dst]
            if srcs:
                lines.append(f"    into {_zone(dst)}: block traffic from {', '.join(srcs)}")
    if include_rules:
        lines += ["", RULES_TEXT]
    if view == "full":
        lines += ["", "Lines starting with 'Ground truth' show what red really controls (in full at the first step, then only",
                  "the changes). Blue agents never saw them."]
    return "\n".join(lines)


def _action_text(ctx: LogContext, s: dict, t: int, a: int, hints: bool) -> str:
    ty = BLUE_TYPES[int(s["a_type"][t, a])]
    if ty in ("sleep", "monitor"):
        text = ty.capitalize()
    elif ty in ("block", "allow"):
        text = f"{ty.capitalize()} {_zone(int(s['src'][t, a]))}->{_zone(int(s['dst'][t, a]))}"
        k = int(s["kind"][t, a])
        if hints and k >= 0:
            text += f" [{TRAFFIC_KINDS[k]}]"
    else:
        verb = "DeployDecoy" if ty == "decoy" else ty.capitalize()
        text = f"{verb} {ctx.host(int(s['target'][t, a]))}"
    return text


def _firewall_state(ctx: LogContext, ep: Episode, t: int, a: int) -> tuple:
    """Links into agent ``a``'s zones that disagree with the policy before step ``t``: sorted ``(dst, now_blocked, src)``."""
    s = ep.steps
    blocked_before = ep.first["blocked"][0] if t == 0 else s["blocked"][t - 1]
    wrong = []
    for r, col in zip(*np.nonzero(s["fw_needs_fix"][t, a])):
        dst, src = int(ctx.obs_subnets[a, r]), int(ctx.col_subnet[col])
        wrong.append((dst, bool(blocked_before[dst, src]), src))
    return tuple(sorted(wrong))


def _firewall_text(state: tuple, previous: tuple | None) -> str:
    """Full list when it differs from the previous step's, otherwise a one-line reminder."""
    if not state:
        return ""
    n = f"{len(state)} link{'s' if len(state) != 1 else ''}"
    if previous is not None and state == previous:
        return f"firewall still off-policy on the same {n}"
    groups: dict = {}
    for dst, now_blocked, src in state:
        groups.setdefault((dst, now_blocked), []).append(_zone(src))
    parts = [
        f"into {_zone(dst)} from {', '.join(srcs)} ({'blocked, policy says open' if now_blocked else 'open, policy says blocked'})"
        for (dst, now_blocked), srcs in groups.items()
    ]
    return f"firewall off-policy on {n}: " + "; ".join(parts)


def _seen_text(ctx: LogContext, ep: Episode, t: int, a: int, previous_fw: tuple | None) -> str:
    s = ep.steps
    parts = []
    mal = [ctx.host(h) for h, on in zip(ctx.slot_hosts[a], s["alerts"][t, a]) if on and h >= 0]
    net = [ctx.host(h) for h, on in zip(ctx.slot_hosts[a], s["activity"][t, a]) if on and h >= 0]
    if mal:
        parts.append("malicious process on " + ", ".join(mal))
    if net:
        parts.append("network activity on " + ", ".join(net))
    fw = _firewall_text(_firewall_state(ctx, ep, t, a), previous_fw)
    if fw:
        parts.append(fw)
    return "; ".join(parts)


_LEVEL = ("no access", "user access", "full control")


def _truth_text(ctx: LogContext, ep: Episode, t: int, *, full: bool) -> str:
    """Red's real footprint after step ``t``: everything if ``full``, else only what changed during the step."""
    now = np.minimum(ep.steps["compromised"][t], 2)
    if full:
        user = [ctx.host(h) for h in np.nonzero(now == 1)[0]]
        root = [ctx.host(h) for h in np.nonzero(now == 2)[0]]
        return (f"Ground truth after this step: red has user access on {', '.join(user) or 'no host'}; "
                f"full control of {', '.join(root) or 'no host'}.")
    before = np.minimum(ep.first["compromised"][0] if t == 0 else ep.steps["compromised"][t - 1], 2)
    changes = [f"{ctx.host(h)} {_LEVEL[before[h]]} -> {_LEVEL[now[h]]}" for h in np.nonzero(now != before)[0]]
    return "Ground truth change: " + ("; ".join(changes) if changes else "none") + "."


def step_text(ctx: LogContext, ep: Episode, t: int, *, view: str = "blue", hints: bool = False, first: bool = True) -> str:
    """The log entry for absolute step ``t``.

    ``first=True`` writes a self-contained entry. Otherwise an unchanged off-policy firewall list
    becomes a one-line reminder, and with ``view="full"`` only changes in red's footprint are given.
    """
    s = ep.steps
    phase_before = int(ep.first["phase"][0] if t == 0 else s["phase"][t - 1])
    lines = [f"Step {t} | phase {phase_before} | team reward {float(s['reward'][t]):g}"]
    quiet = []
    for a in range(E.N_BLUE):
        seen = _seen_text(ctx, ep, t, a, None if first or t == 0 else _firewall_state(ctx, ep, t - 1, a))
        busy = bool(s["busy"][t, a])
        act = _action_text(ctx, s, t, a, hints)
        if busy:
            what = f"busy, still running {act}"
        else:
            what = f"does {act}"
            if hints:
                tags = [n for n, on in zip(FLAG_NAMES, s["flags"][t, a]) if on and n != "firewall_mismatch"]
                if tags:
                    what += f" [{', '.join(tags)}]"
        if not seen and not busy and act == "Sleep":
            quiet.append(agent_name(a))
            continue
        lines.append(f"  {agent_name(a)}: sees {seen or 'nothing'}. {what}.")
    if quiet:
        lines.append(f"  {', '.join(quiet)}: see nothing. Sleep.")
    if view == "full":
        lines.append("  " + _truth_text(ctx, ep, t, full=first))
    return "\n".join(lines)


def render(ep: Episode, start: int, stop: int, *, view: str = "blue", hints: bool = False, include_rules: bool = True):
    """``(preamble, [(t, text) for t in range(start, stop)])`` for one window of an episode."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    ctx = LogContext(ep)
    steps = [(t, step_text(ctx, ep, t, view=view, hints=hints, first=t == start)) for t in range(start, stop)]
    return preamble(ctx, include_rules=include_rules, view=view), steps
