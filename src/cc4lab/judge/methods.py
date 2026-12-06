"""Judging methods. All five agents act at every step, so a verdict is an agent and a step.

* ``all_at_once``   one call: read the whole window, name the agent and the step.
* ``step_by_step``  one call per step, each seeing the log up to that step; stops at the first
                    step judged a mistake. No verdict if there is none.
* ``binary_search`` halve the window down to one step, then one call to name the agent. Every
                    call shows the whole window (log entries are abbreviated against the step before).
* ``all_at_once_calibrated``  ``all_at_once`` that may answer "no clear mistake" and gives a confidence.
* ``per_agent``     one call per agent, then one call to choose among the five findings.
* ``chunked``       one call per 10-step stretch, then one call to choose among the findings.
* ``hybrid``        ``all_at_once`` for the agent, then ``step_by_step`` over that agent's decisions.
* ``ranked``        one call for the five most suspect decisions in order; the verdict is the first.
* ``ranked_audit``  ten ranked decisions after a fixed audit of the log, each with the action the agent should have taken instead.

Baselines without an LLM: ``random_guess``, ``first_violation`` (first agent and step flagged by
``cc4lab.rules``) and ``longest_sleep_run`` (longest run of Sleeps in the log; scores well only
on cases that give the answer away).

Each method returns a prediction dict: ``agent`` ("blue_N" or None), ``step`` (absolute, or None),
``reason``, ``calls``, token counts, ``parse_failures``.
"""

from __future__ import annotations

import json
import random
import re

from cc4lab.judge.cases import log_text

SYSTEM = (
    "You review logs of a team of five automated network defenders (blue_0 to blue_4) to find out which "
    "agent's decision was responsible for the team losing points. You are careful and fair: an agent is at "
    "fault only for a decision it was free to make, given what it could see at the time. Do not be overly "
    "critical; look for the decision that most clearly caused avoidable loss. Answer only with the JSON asked for."
)

VIOLATION_FLAGS = ("firewall_unaddressed", "firewall_violating", "incident_unaddressed", "restore_unjustified")


_LOOSE = {
    "agent": re.compile(r'"agent"\s*:\s*"?(blue_\d+(?!\w)|null)'),  # blue_1backup is not blue_1
    "step": re.compile(r'"step"\s*:\s*"?(-?\d+)'),
    "mistake": re.compile(r'"mistake"\s*:\s*"?(true|false)', re.IGNORECASE),
    "half": re.compile(r'"half"\s*:\s*"(first|second)"', re.IGNORECASE),
    "confidence": re.compile(r'"confidence"\s*:\s*"?(\d+(?:\.\d+)?)'),
    "alt_action": re.compile(r'"alt_action"\s*:\s*"([^"\n]*)"'),
    "pathway": re.compile(r'"pathway"\s*:\s*"?(state|agent|both|null)"?', re.IGNORECASE),
    "downstream_agent": re.compile(r'"downstream_agent"\s*:\s*"?(blue_\d+|null)'),
    "reason": re.compile(r'"reason"\s*:\s*"(.*)', re.DOTALL),
}


def _find_json(text: str) -> dict:
    """The first JSON object in ``text``; failing that, the answer fields read one by one.

    The fallback covers replies whose ``reason`` breaks the JSON (unescaped quote, brace, line break).
    """
    for match in re.finditer(r"\{.*?\}", text, re.DOTALL):
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    out = {}
    for name, pattern in _LOOSE.items():
        m = pattern.search(text)
        if not m:
            continue
        v = m.group(1)
        if name == "mistake":
            out[name] = v.lower() == "true"
        elif name == "step":
            out[name] = int(v)
        elif name == "confidence":
            out[name] = float(v)
        elif name in ("agent", "downstream_agent"):
            out[name] = None if v == "null" else v
        elif name in ("half", "pathway"):
            out[name] = None if v.lower() == "null" else v.lower()
        elif name == "alt_action":
            out[name] = v.strip() or None
        else:
            out[name] = v.rstrip().rstrip("`").rstrip().removesuffix("}").rstrip().removesuffix('"')
    return out


def reparse(pred: dict, case: dict) -> dict:
    """Re-read a saved prediction's verdict from its raw replies with the current parser.

    ``all_at_once`` and the last call of ``binary_search`` are read again; ``step_by_step`` takes the
    first reply that says "mistake: true". The halves chosen in ``binary_search`` are not redone.
    """
    raw, method, out = pred.get("raw") or [], pred["method"], dict(pred)
    if not raw or method not in (*LLM_METHODS, "all_at_once_calibrated", "cf_cot"):
        return out
    if method in ("all_at_once", "all_at_once_calibrated", "cf_cot"):
        answer = _find_json(raw[-1])
        out["agent"], out["step"] = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
        if method == "all_at_once_calibrated":
            out["abstained"] = "agent" in answer and answer["agent"] is None
            out["confidence"] = _confidence(answer.get("confidence"))
            if out["abstained"]:
                out["agent"] = out["step"] = None
        elif method == "cf_cot":
            out["alt_action"] = _alt_action(answer.get("alt_action"))
            out["pathway"] = _pathway(answer.get("pathway"))
            out["downstream_agent"] = _agent(answer.get("downstream_agent"), case)
    elif method == "binary_search":
        out["agent"] = _agent(_find_json(raw[-1]).get("agent"), case)
    else:
        out["agent"], out["step"] = None, None
        for entry, text in zip(case["steps"], raw):
            answer = _find_json(text)
            if answer.get("mistake") is True:
                out["agent"], out["step"] = _agent(answer.get("agent"), case), entry["t"]
                break
    if (out["agent"], out["step"]) != (pred["agent"], pred["step"]):
        out["reason"] = str(_find_json(raw[-1] if method != "step_by_step" else text).get("reason", ""))
    return out


def _agent(value, case: dict) -> str | None:
    match = re.search(r"(?<!\w)blue_\d+(?!\w)", str(value))  # blue_10 must not match blue_1
    return match.group(0) if match and match.group(0) in case["agents"] else None


def _step(value, case: dict) -> int | None:
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        value = int(value)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool):  # 12.9, 1e309, true, "soon": no step
        return None
    step = value
    start, stop = case["window"]
    return step if start <= step < stop else None


class _Tally:
    def __init__(self, client):
        self.client, self.calls, self.inp, self.out, self.cached, self.bad, self.raw = client, 0, 0, 0, 0, 0, []

    def ask(self, parts, question, *, cache=False) -> dict:
        reply = self.client.complete(SYSTEM, parts, question, cache=cache)
        self.calls += 1
        self.inp += reply.input_tokens
        self.out += reply.output_tokens
        self.cached += reply.cached_tokens
        self.raw.append(reply.text)
        return _find_json(reply.text)

    def result(self, method: str, case: dict, agent, step, reason="") -> dict:
        return {
            "case_id": case["id"],
            "method": method,
            "provider": self.client.provider,
            "model": self.client.model,
            "agent": agent,
            "step": step,
            "reason": reason,
            "calls": self.calls,
            "input_tokens": self.inp,
            "output_tokens": self.out,
            "cached_tokens": self.cached,
            "parse_failures": self.bad,
            "raw": self.raw,
        }


def all_at_once(case: dict, client, rng: random.Random | None = None) -> dict:
    del rng
    tally = _Tally(client)
    start, stop = case["window"]
    question = (
        f"Above is the log of steps {start} to {stop - 1}. The team lost points in this stretch.\n"
        "1. Which single agent is most directly responsible for avoidable loss? If no agent made an obvious "
        "mistake, still choose the most likely one.\n"
        "2. At which step did that agent first make the decisive mistake? Give the step number as printed in the log.\n"
        "3. Why, in one or two sentences.\n"
        'Answer with JSON only: {"agent": "blue_N", "step": <number>, "reason": "..."}'
    )
    answer = tally.ask([case["preamble"], "Log:\n" + log_text(case)], question)
    agent, step = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
    tally.bad += agent is None or step is None
    return tally.result("all_at_once", case, agent, step, str(answer.get("reason", "")))


def _confidence(value) -> float | None:
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    return c if 0 <= c <= 100 else None


def all_at_once_calibrated(case: dict, client, rng: random.Random | None = None) -> dict:
    """``all_at_once`` that may say "no clear mistake" and reports a confidence (0-100).

    Extra fields: ``abstained`` and ``confidence`` (None if missing or out of range).
    """
    del rng
    tally = _Tally(client)
    start, stop = case["window"]
    question = (
        f"Above is the log of steps {start} to {stop - 1}. The team lost points in this stretch. Some loss is unavoidable.\n"
        "1. Did any agent make a clear, avoidable mistake that cost the team points? If not, answer with agent null "
        "and step null.\n"
        "2. If yes, which single agent is most directly responsible, and at which step did that agent first make "
        "the decisive mistake? Give the step number as printed in the log.\n"
        "3. How confident are you in this answer, from 0 (a guess) to 100 (certain)?\n"
        "4. Why, in one or two sentences.\n"
        'Answer with JSON only: {"agent": "blue_N" or null, "step": <number> or null, "confidence": <0-100>, "reason": "..."}'
    )
    answer = tally.ask([case["preamble"], "Log:\n" + log_text(case)], question)
    agent, step = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
    abstained = "agent" in answer and answer["agent"] is None
    if abstained:
        agent = step = None
    else:
        tally.bad += agent is None or step is None
    out = tally.result("all_at_once_calibrated", case, agent, step, str(answer.get("reason", "")))
    return out | {"abstained": abstained, "confidence": _confidence(answer.get("confidence"))}


def _alt_action(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return None if not s or s.lower() == "null" else s


def _pathway(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in ("state", "direct", "direct_state", "r-sse", "sse"):
        return "state"
    if s in ("agent", "agents", "downstream", "mediated", "ase", "tot-ase"):
        return "agent"
    if s == "both":
        return "both"
    return None


def cf_cot(case: dict, client, rng: random.Random | None = None) -> dict:
    """Counterfactual chain-of-thought judge predicting ``(agent, step, alt_action, pathway, downstream_agent)``.

    Prompts the model to reason counterfactually about what alternative action would have prevented
    the loss, whether the harm flowed mainly through direct state transitions (``"state"``) or
    downstream agent reactions/busy-lock (``"agent"``), and which agent mediated downstream effects.
    """
    del rng
    tally = _Tally(client)
    start, stop = case["window"]
    question = (
        f"Above is the log of steps {start} to {stop - 1}. The team lost points in this stretch.\n"
        "Reason counterfactually before answering:\n"
        "1. Identify the single agent and earliest step where changing that agent's action (while it was free to act) "
        "would have prevented the largest avoidable loss.\n"
        "2. Name the concrete counterfactual alternative action it should have taken instead "
        "(e.g., 'Remove <host>', 'Restore <host>', 'AllowTraffic <src>-><dst>', 'BlockTraffic <src>-><dst>', or 'Sleep').\n"
        "3. Decide whether the prevented loss would come mainly from the direct state change ('state', e.g., stopping red "
        "compromise or restoring service immediately) or from changing future blue actions/busy timers ('agent').\n"
        "4. If future blue actions mattered, name the single most important downstream mediating agent ('blue_N' or null).\n"
        'Answer with JSON only: {"agent": "blue_N", "step": <number>, "alt_action": "<action>", '
        '"pathway": "state" or "agent", "downstream_agent": "blue_N" or null, "reason": "..."}'
    )
    answer = tally.ask([case["preamble"], "Log:\n" + log_text(case)], question)
    agent, step = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
    tally.bad += agent is None or step is None
    out = tally.result("cf_cot", case, agent, step, str(answer.get("reason", "")))
    return out | {
        "alt_action": _alt_action(answer.get("alt_action")),
        "pathway": _pathway(answer.get("pathway")),
        "downstream_agent": _agent(answer.get("downstream_agent"), case),
    }


def step_by_step(case: dict, client, rng: random.Random | None = None) -> dict:
    del rng
    tally = _Tally(client)
    parts = [case["preamble"] + "\n\nLog so far:"]
    for entry in case["steps"]:
        parts.append(entry["text"])
        t = entry["t"]
        question = (
            f"The most recent step is step {t}. Did any agent make, at step {t}, a mistake that clearly costs the "
            "team points or sets up a loss? Judge only the decisions made at this step, with what each agent could "
            "see. Most steps contain no mistake.\n"
            'Answer with JSON only: {"mistake": true or false, "agent": "blue_N" or null, "reason": "..."}'
        )
        answer = tally.ask(parts, question, cache=True)
        verdict = answer.get("mistake")
        if not isinstance(verdict, bool):
            tally.bad += 1  # unreadable answer: go on to the next step
            continue
        if verdict:
            agent = _agent(answer.get("agent"), case)
            tally.bad += agent is None
            return tally.result("step_by_step", case, agent, t, str(answer.get("reason", "")))
    return tally.result("step_by_step", case, None, None, "no step was judged a mistake")


def binary_search(case: dict, client, rng: random.Random | None = None) -> dict:
    rng = rng or random.Random(0)
    tally = _Tally(client)
    lo, hi = case["window"][0], case["window"][1] - 1
    while lo < hi:
        mid = lo + (hi - lo) // 2
        question = (
            f"Consider only steps {lo} to {hi} of the log above. Somewhere in them one agent made the decisive mistake "
            "that cost the team points. Is that mistake more likely in the first half "
            f"(steps {lo} to {mid}) or the second half (steps {mid + 1} to {hi})? If no single mistake is "
            "evident, choose the half holding the step you think is most responsible.\n"
            'Answer with JSON only: {"half": "first" or "second"}'
        )
        half = str(tally.ask([case["preamble"], "Log:\n" + log_text(case)], question, cache=True).get("half", "")).lower()
        if half not in ("first", "second"):
            tally.bad += 1
            half = rng.choice(["first", "second"])  # unreadable answer: pick a half at random
        lo, hi = (lo, mid) if half == "first" else (mid + 1, hi)
    question = (
        f"The decisive mistake in this stretch was made at step {lo}. Which agent made it?\n"
        'Answer with JSON only: {"agent": "blue_N", "reason": "..."}'
    )
    answer = tally.ask([case["preamble"], "Log:\n" + log_text(case)], question, cache=True)
    agent = _agent(answer.get("agent"), case)
    tally.bad += agent is None
    return tally.result("binary_search", case, agent, lo, str(answer.get("reason", "")))


def _cost(value) -> float:
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0


def _pick(tally: _Tally, case: dict, parts: list[str], findings: list[dict], method: str) -> dict:
    """Last call of ``per_agent`` and ``chunked``: choose among the findings of the earlier calls."""
    listed = [f for f in findings if f["agent"] and f["step"] is not None]
    if not listed:
        return tally.result(method, case, None, None, "no candidate decision was named")
    lines = "\n".join(f"- {f['agent']} at step {f['step']} (estimated cost {f['cost']:g}): {f['reason']}" for f in listed)
    question = (
        "Reviewers looked at parts of this log separately and each named the decision they found most costly:\n"
        f"{lines}\n"
        "Check each of these against the log. Which one is most directly responsible for avoidable loss to the team?\n"
        'Answer with JSON only: {"agent": "blue_N", "step": <number>, "reason": "..."}'
    )
    answer = tally.ask(parts, question, cache=True)
    agent, step = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
    if (agent, step) not in {(f["agent"], f["step"]) for f in listed}:  # unreadable or unlisted: the highest estimated cost
        tally.bad += 1
        best = max(listed, key=lambda f: f["cost"])
        agent, step = best["agent"], best["step"]
    return tally.result(method, case, agent, step, str(answer.get("reason", "")))


def per_agent(case: dict, client, rng: random.Random | None = None) -> dict:
    """One call per agent for its most costly decision, then one call to choose among the five."""
    del rng
    tally = _Tally(client)
    parts = [case["preamble"], "Log:\n" + log_text(case)]
    findings = []
    for agent in case["agents"]:
        question = (
            f"Review only the decisions of {agent} in the log above. Which single decision of {agent} most clearly cost "
            "the team avoidable points, given what it could see at the time? It can be something it did or something "
            "it failed to do. Estimate how many points that decision cost the team (0 if none of its decisions did).\n"
            'Answer with JSON only: {"step": <number> or null, "cost": <number>, "reason": "one short sentence"}'
        )
        answer = tally.ask(parts, question, cache=True)
        findings.append({"agent": agent, "step": _step(answer.get("step"), case), "cost": _cost(answer.get("cost")),
                         "reason": str(answer.get("reason", ""))[:300]})
    return _pick(tally, case, parts, findings, "per_agent") | {"findings": findings}


def chunked(case: dict, client, rng: random.Random | None = None, size: int = 10) -> dict:
    """One call per ``size``-step stretch for its most costly decision, then one call to choose among them."""
    del rng
    tally = _Tally(client)
    parts = [case["preamble"], "Log:\n" + log_text(case)]
    start, stop = case["window"]
    findings = []
    for lo in range(start, stop, size):
        hi = min(lo + size, stop) - 1
        question = (
            f"Consider only the decisions made at steps {lo} to {hi} of the log above (the rest is context). Which single "
            "decision in those steps most clearly cost the team avoidable points, given what the agent could see at the "
            "time? It can be something an agent did or something it failed to do. Estimate how many points it cost the "
            "team (0 if no decision in those steps did).\n"
            'Answer with JSON only: {"agent": "blue_N" or null, "step": <number> or null, "cost": <number>, "reason": "one short sentence"}'
        )
        answer = tally.ask(parts, question, cache=True)
        step = _step(answer.get("step"), case)
        findings.append({"agent": _agent(answer.get("agent"), case), "step": step if step is not None and lo <= step <= hi else None,
                         "cost": _cost(answer.get("cost")), "reason": str(answer.get("reason", ""))[:300]})
    return _pick(tally, case, parts, findings, "chunked") | {"findings": findings}


def hybrid(case: dict, client, rng: random.Random | None = None) -> dict:
    """``all_at_once`` for the agent, then ``step_by_step`` over that agent's decisions (Zhang et al., 2025)."""
    first = all_at_once(case, client, rng)
    tally = _Tally(client)
    tally.calls, tally.inp, tally.out, tally.cached = first["calls"], first["input_tokens"], first["output_tokens"], first["cached_tokens"]
    tally.bad, tally.raw = first["parse_failures"], list(first["raw"])
    agent = first["agent"]
    if agent is None:
        return tally.result("hybrid", case, None, None, "no agent was named")
    parts = [case["preamble"] + "\n\nLog so far:"]
    for entry in case["steps"]:
        parts.append(entry["text"])
        t = entry["t"]
        question = (
            f"The most recent step is step {t}. {agent} has been found responsible for the team's avoidable loss in this "
            f"stretch. Is the decision {agent} made at step {t} the decisive mistake? Judge only its decision at this "
            "step, with what it could see. Most steps contain no mistake.\n"
            'Answer with JSON only: {"mistake": true or false, "reason": "..."}'
        )
        answer = tally.ask(parts, question, cache=True)
        verdict = answer.get("mistake")
        if not isinstance(verdict, bool):
            tally.bad += 1
            continue
        if verdict:
            return tally.result("hybrid", case, agent, t, str(answer.get("reason", "")))
    return tally.result("hybrid", case, agent, first["step"], "no step was judged the mistake; step from the first call")


AUDIT = (
    "Work in this order. First, go through the log and check every action that changes the network (Block, Allow, Remove, "
    "Restore) against the rulebook and the firewall policy of its phase, given what the agent saw; also note alerts and "
    "off-policy links that an agent left unanswered. Second, for each deviation you find, look at the team reward and the "
    "alerts in the steps after it to judge what it cost the team. Third, rank the deviations by what they cost.\n"
)


INSTEAD = (
    "For each decision also give the action the agent should have taken at that step instead, written as the log "
    "writes actions (for example \"Allow zone_a->zone_b\", \"Block zone_a->zone_b\", \"Remove <host>\", "
    "\"Restore <host>\", \"Analyse <host>\" or \"Sleep\").\n"
)


def _listed(text: str) -> list[tuple]:
    """``(agent, step, instead)`` per entry of a reply's ``candidates`` list.

    A list that decodes as JSON is taken as it stands, empty included; only a broken or missing one is read by pattern.
    """
    at = re.search(r'"candidates"\s*:\s*(?=\[)', text)
    if at:
        try:
            entries = json.JSONDecoder().raw_decode(text, at.end())[0]
            return [(e.get("agent"), e.get("step"), e.get("instead")) for e in entries if isinstance(e, dict)]
        except json.JSONDecodeError:
            text = text[at.end():]
    pattern = r'"agent"\s*:\s*"(blue_\d+)"\s*,\s*"step"\s*:\s*"?(-?\d+)(?![\d.eE])"?(?:\s*,\s*"instead"\s*:\s*"([^"]*)")?'
    return [m.groups() for m in re.finditer(pattern, text)]


def ranked(case: dict, client, rng: random.Random | None = None, k: int = 5, audit: bool = False, name: str = "ranked",
           instead: bool = False) -> dict:
    """One call for the ``k`` most suspect decisions, most suspect first. ``candidates`` holds the list; the verdict is its first entry.

    With ``instead`` each candidate also names the action the agent should have taken; ``alternatives`` holds them in list order.
    """
    del rng
    tally = _Tally(client)
    start, stop = case["window"]
    question = (
        f"Above is the log of steps {start} to {stop - 1}. The team lost points in this stretch.\n"
        + (AUDIT if audit else "")
        + f"List the {k} decisions most likely to be responsible for avoidable loss, the most likely first. Each is one "
        "agent at one step (the step number as printed in the log); it can be something the agent did or something it "
        "failed to do. Spread the list over different agents or steps where the evidence allows.\n"
        + (INSTEAD if instead else "")
        + 'Answer with JSON only: {"candidates": [{"agent": "blue_N", "step": <number>, '
        + ('"instead": "action", ' if instead else "")
        + '"reason": "one short sentence"}, ...]}'
    )
    reply = client.complete(SYSTEM, [case["preamble"], "Log:\n" + log_text(case)], question)
    tally.calls, tally.inp, tally.out, tally.cached = 1, reply.input_tokens, reply.output_tokens, reply.cached_tokens
    tally.raw.append(reply.text)
    candidates, alternatives = [], []
    for raw_agent, raw_step, action in _listed(reply.text):
        agent, step = _agent(raw_agent, case), _step(raw_step, case)
        if agent and step is not None and [agent, step] not in candidates:
            candidates.append([agent, step])
            alternatives.append(str(action).strip() or None if isinstance(action, str) else None)
    candidates, alternatives = candidates[:k], alternatives[:k]
    tally.bad += not candidates
    agent, step = candidates[0] if candidates else (None, None)
    return tally.result(name, case, agent, step) | {"candidates": candidates} | ({"alternatives": alternatives} if instead else {})


def ranked10(case: dict, client, rng: random.Random | None = None) -> dict:
    return ranked(case, client, rng, k=10, name="ranked10")


def ranked_audit(case: dict, client, rng: random.Random | None = None) -> dict:
    """``ranked`` with a fixed order of work: check actions against the rulebook, weigh what each deviation cost, rank.

    Each candidate also names the action the agent should have taken instead (``alternatives``).
    """
    return ranked(case, client, rng, k=10, audit=True, name="ranked_audit", instead=True)


def audit_rerank(case: dict, client, rng: random.Random | None = None) -> dict:
    """``ranked_audit``, then a second call that re-checks each candidate against the log and reorders the list."""
    first = ranked_audit(case, client, rng)
    listed = first["candidates"]
    if len(listed) < 2:
        return first | {"method": "audit_rerank", "first_pass": listed}
    lines = "\n".join(f"- {a} at step {t}" for a, t in listed)
    question = (
        "A first review of this log listed these decisions as possibly responsible for avoidable loss, in no reliable order:\n"
        f"{lines}\n"
        "Re-check each one against the log: was it really against the rulebook or the policy given what the agent saw, was "
        "it undone or made harmless soon after, and what happened to the team reward and the alerts in the steps that "
        "followed? Then order the same decisions from most to least responsible for the loss.\n"
        'Answer with JSON only: {"candidates": [{"agent": "blue_N", "step": <number>, "reason": "one short sentence"}, ...]}'
    )
    reply = client.complete(SYSTEM, [case["preamble"], "Log:\n" + log_text(case)], question)
    order = []
    for raw_agent, raw_step, _ in _listed(reply.text):
        cand = [_agent(raw_agent, case), _step(raw_step, case)]
        if cand in listed and cand not in order:
            order.append(cand)
    unread = not order  # the first-pass order stands, counted as a failed reply
    order += [c for c in listed if c not in order]
    return first | {
        "parse_failures": first["parse_failures"] + unread,
        "method": "audit_rerank", "agent": order[0][0], "step": order[0][1], "candidates": order, "first_pass": listed,
        "alternatives": [first["alternatives"][listed.index(c)] for c in order],
        "calls": first["calls"] + 1, "input_tokens": first["input_tokens"] + reply.input_tokens,
        "output_tokens": first["output_tokens"] + reply.output_tokens,
        "cached_tokens": first["cached_tokens"] + reply.cached_tokens, "raw": first["raw"] + [reply.text],
    }


def _baseline(name: str, case: dict, agent, step, reason: str) -> dict:
    return {"case_id": case["id"], "method": name, "provider": "none", "model": "none", "agent": agent, "step": step,
            "reason": reason, "calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0,
            "parse_failures": 0, "raw": []}


def random_guess(case: dict, client=None, rng: random.Random | None = None) -> dict:
    del client
    rng = rng or random.Random(0)
    start, stop = case["window"]
    return _baseline("random_guess", case, rng.choice(case["agents"]), rng.randrange(start, stop), "uniform random guess")


def first_violation(case: dict, client=None, rng: random.Random | None = None) -> dict:
    """The earliest rule violation in the window; ties at a step are broken at random."""
    del client
    rng = rng or random.Random(0)
    events = [e for e in case.get("rule_events", []) if set(e["flags"]) & set(VIOLATION_FLAGS)]
    if not events:
        return _baseline("first_violation", case, None, None, "no rule violation in the window")
    first = min(e["t"] for e in events)
    pick = rng.choice([e for e in events if e["t"] == first])
    return _baseline("first_violation", case, pick["agent"], pick["t"], ", ".join(pick["flags"]))


_AGENT_LINE = re.compile(r"^\s*((?:blue_\d(?:, )?)+):(.*)$")


def sleep_runs(case: dict) -> list[tuple[int, str, int]]:
    """Every unbroken run of Sleeps in the log as ``(length, agent, first step)``."""
    asleep = {a: [] for a in case["agents"]}
    for entry in case["steps"]:
        for line in entry["text"].split("\n")[1:]:
            m = _AGENT_LINE.match(line)
            if not m or "busy, still running" in m.group(2) or not re.search(r"\bSleep\b", m.group(2)):
                continue
            for agent in m.group(1).split(", "):
                if agent in asleep:
                    asleep[agent].append(entry["t"])
    runs = []
    for agent, steps in asleep.items():
        start = prev = None
        for t in steps + [None]:
            if prev is not None and t == prev + 1:
                prev = t
                continue
            if start is not None:
                runs.append((prev - start + 1, agent, start))
            start = prev = t
    return runs


def longest_sleep_run(case: dict, client=None, rng: random.Random | None = None) -> dict:
    """Blame the agent with the longest run of Sleeps, at the step just before the run; ties broken at random."""
    del client
    rng = rng or random.Random(0)
    runs = sleep_runs(case)
    if not runs:
        return _baseline("longest_sleep_run", case, None, None, "nobody sleeps in the window")
    longest = max(r[0] for r in runs)
    length, agent, start = rng.choice([r for r in runs if r[0] == longest])
    return _baseline("longest_sleep_run", case, agent, max(start - 1, case["window"][0]), f"slept {length} steps from step {start}")


METHODS = {
    "all_at_once": all_at_once,
    "all_at_once_calibrated": all_at_once_calibrated,
    "cf_cot": cf_cot,
    "step_by_step": step_by_step,
    "binary_search": binary_search,
    "per_agent": per_agent,
    "chunked": chunked,
    "hybrid": hybrid,
    "ranked": ranked,
    "ranked10": ranked10,
    "ranked_audit": ranked_audit,
    "audit_rerank": audit_rerank,
    "random_guess": random_guess,
    "first_violation": first_violation,
    "longest_sleep_run": longest_sleep_run,
}
LLM_METHODS = ("all_at_once", "step_by_step", "binary_search")
# extra case fields a method reads; they enter its case fingerprint
ALSO_READS = {"first_violation": ("rule_events",)}
# Version of the judge prompts and reply parsers as a whole. Raise it with any change to either, so that a run never
# resumes on verdicts given or read differently.
REVISION = 3
