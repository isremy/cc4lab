"""Score predictions against planted ground truth.

* agent accuracy: the predicted agent is the planted one.
* step accuracy within k: the predicted step is at most k steps from the planted one.
* both within k: agent right and step within k.

A missing prediction counts as wrong: every planted case is in the denominator, answered or not.
Chance levels are those of a uniform guess over the case's agents and window steps.
"""

from __future__ import annotations

import math

TOLERANCES = (0, 1, 2, 3, 4, 5)


def _chance_step(case: dict, k: int) -> float:
    start, stop = case["window"]
    t = case["truth"]["step"]
    return (min(t + k, stop - 1) - max(t - k, start) + 1) / (stop - start)


def score(cases: list[dict], predictions: list[dict], tolerances=TOLERANCES) -> dict:
    """Aggregate scores for one method. Cases without ground truth are skipped; a planted case with no
    prediction (``missing``) or with no agent and step (``unanswered``) counts as wrong."""
    by_id = {p["case_id"]: p for p in predictions}
    labelled = [c for c in cases if c.get("truth")]
    if not any(c["id"] in by_id for c in labelled):
        return {"n": 0}
    blank = {"agent": None, "step": None}
    missing = sum(c["id"] not in by_id for c in labelled)
    by_id = {c["id"]: by_id.get(c["id"], blank) for c in labelled}
    n = len(labelled)
    agent_hits, step_hits, both_hits = 0, dict.fromkeys(tolerances, 0), dict.fromkeys(tolerances, 0)
    for case in labelled:
        pred, truth = by_id[case["id"]], case["truth"]
        agent_ok = pred["agent"] == truth["agent"]
        agent_hits += agent_ok
        for k in tolerances:
            step_ok = pred["step"] is not None and abs(pred["step"] - truth["step"]) <= k
            step_hits[k] += step_ok
            both_hits[k] += agent_ok and step_ok

    def rate(hits):
        p = hits / n
        return {"rate": p, "se": math.sqrt(p * (1 - p) / n)}

    n_agents = len(labelled[0]["agents"])
    out = {
        "n": n,
        "missing": missing,
        "unanswered": sum(by_id[c["id"]] is not blank and by_id[c["id"]]["agent"] is None and by_id[c["id"]]["step"] is None
                          for c in labelled),
        "agent": rate(agent_hits) | {"chance": 1 / n_agents},
        "step": {}, "both": {},
    }
    for k in tolerances:
        chance = sum(_chance_step(c, k) for c in labelled) / n
        out["step"][k] = rate(step_hits[k]) | {"chance": chance}
        out["both"][k] = rate(both_hits[k]) | {"chance": chance / n_agents}
    for field in ("calls", "input_tokens", "output_tokens", "cached_tokens", "parse_failures"):
        out[field] = sum(by_id[c["id"]].get(field, 0) for c in labelled)
    return out


def no_agent_named(cases: list[dict], predictions: list[dict]) -> dict:
    """On cases with nothing planted (no ``truth``): how many verdicts named no agent.

    ``abstained`` counts the ``all_at_once_calibrated`` answers "no clear mistake"; ``no_agent`` also
    counts step_by_step finding no mistake and replies that could not be read.
    """
    by_id = {p["case_id"]: p for p in predictions}
    preds = [by_id[c["id"]] for c in cases if not c.get("truth") and c["id"] in by_id]
    return {"n": len(preds), "no_agent": sum(p["agent"] is None for p in preds),
            "abstained": sum(bool(p.get("abstained")) for p in preds)}


def format_table(name: str, s: dict) -> str:
    if not s.get("n"):
        return f"{name}: no labelled cases with predictions"
    pct = lambda r: f"{100 * r['rate']:5.1f}% +/- {100 * r['se']:4.1f} (chance {100 * r['chance']:4.1f}%)"  # noqa: E731
    lines = [f"{name}: {s['n']} cases, {s['missing']} without a prediction, {s['unanswered']} unanswered, {s['parse_failures']} unreadable replies",
             f"  agent accuracy          {pct(s['agent'])}"]
    for k in s["step"]:
        lines.append(f"  step within {k:<2}          {pct(s['step'][k])}")
    for k in s["both"]:
        lines.append(f"  agent and step within {k:<2}{pct(s['both'][k])}")
    lines.append(f"  {s['calls']} calls, {s['input_tokens']:,} input tokens ({s['cached_tokens']:,} from cache), {s['output_tokens']:,} output tokens")
    return "\n".join(lines)
