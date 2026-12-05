"""Judging methods. All five agents act at every step, so a verdict is an agent and a step.

* ``all_at_once``   one call: read the whole window, name the agent and the step.
* ``step_by_step``  one call per step, each seeing the log up to that step; stops at the first
                    step judged a mistake. No verdict if there is none.
* ``binary_search`` halve the window down to one step, then one call to name the agent. Every
                    call shows the whole window (log entries are abbreviated against the step before).
* ``all_at_once_calibrated``  ``all_at_once`` that may answer "no clear mistake" and gives a confidence.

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
        elif name == "agent":
            out[name] = None if v == "null" else v
        elif name == "half":
            out[name] = v.lower()
        else:
            out[name] = v.rstrip().rstrip("`").rstrip().removesuffix("}").rstrip().removesuffix('"')
    return out


def reparse(pred: dict, case: dict) -> dict:
    """Re-read a saved prediction's verdict from its raw replies with the current parser.

    ``all_at_once`` and the last call of ``binary_search`` are read again; ``step_by_step`` takes the
    first reply that says "mistake: true". The halves chosen in ``binary_search`` are not redone.
    """
    raw, method, out = pred.get("raw") or [], pred["method"], dict(pred)
    if not raw or method not in (*LLM_METHODS, "all_at_once_calibrated"):
        return out
    if method in ("all_at_once", "all_at_once_calibrated"):
        answer = _find_json(raw[-1])
        out["agent"], out["step"] = _agent(answer.get("agent"), case), _step(answer.get("step"), case)
        if method == "all_at_once_calibrated":
            out["abstained"] = "agent" in answer and answer["agent"] is None
            out["confidence"] = _confidence(answer.get("confidence"))
            if out["abstained"]:
                out["agent"] = out["step"] = None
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
    try:
        step = int(value)
    except (TypeError, ValueError):
        return None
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
    "step_by_step": step_by_step,
    "binary_search": binary_search,
    "random_guess": random_guess,
    "first_violation": first_violation,
    "longest_sleep_run": longest_sleep_run,
}
LLM_METHODS = ("all_at_once", "step_by_step", "binary_search")
# extra case fields a method reads; they enter its case fingerprint
ALSO_READS = {"first_violation": ("rule_events",)}
