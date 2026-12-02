"""Cases: what a judge is given, and the answer it is scored against.

A case is a dict, saved as one JSON file:

    id, policy, seed, window [start, stop), view, hints, include_rules,
    preamble (str), steps [{"t": int, "text": str}, ...],
    agents ["blue_0", ...], window_reward,
    rule_events [{"t", "agent", "flags": [...]}]  (rule-checker flags; not shown to the judge),
    truth {"agent": "blue_3", "step": 212, "kind": ..., "rule_broken": ..., "actions": [...]} or None,
    harm {"actual", "mean", "sem", "futures", "horizon"} or None

Step numbers are absolute episode steps, as printed in the log.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

AGENTS = tuple(f"blue_{i}" for i in range(5))


def build_case(ep, *, case_id: str, policy: str, seed: int, start: int, stop: int, fault=None, harm=None,
               view: str = "blue", hints: bool = False, include_rules: bool = True) -> dict:
    """Render ``ep`` over ``[start, stop)`` into a case. ``fault`` (a ``planting.Fault``) sets the ground truth."""
    from cc4lab.judge import textlog  # imports JAX
    from cc4lab.recording import FLAG_NAMES

    if fault is not None and not start <= fault.step < stop:
        raise ValueError(f"fault step {fault.step} is outside the window [{start}, {stop})")
    pre, steps = textlog.render(ep, start, stop, view=view, hints=hints, include_rules=include_rules)
    flags = ep.steps["flags"][start:stop]
    events = [
        {"t": int(start + i), "agent": textlog.agent_name(a), "flags": [n for n, on in zip(FLAG_NAMES, flags[i, a]) if on]}
        for i, a in zip(*np.nonzero(flags.any(-1)))
    ]
    truth = None
    if fault is not None:
        truth = fault.to_json() | {"agent": textlog.agent_name(fault.agent)}
    return {
        "id": case_id,
        "policy": policy,
        "seed": int(seed),
        "window": [int(start), int(stop)],
        "view": view,
        "hints": hints,
        "include_rules": include_rules,
        "preamble": pre,
        "steps": [{"t": int(t), "text": text} for t, text in steps],
        "agents": list(AGENTS),
        "window_reward": float(ep.steps["reward"][start:stop].sum()),
        "rule_events": events,
        "truth": truth,
        "harm": harm,
    }


def choose_window(step: int, width: int, rng: np.random.Generator, n_steps: int, *, before: int = 5, after: int = 20):
    """A ``width``-step window around ``step``, with the step at a random place in it.

    Keeps at least ``before`` steps before the fault and ``after`` steps after it where the episode allows.
    """
    last = max(0, n_steps - width)
    lo = min(max(0, step - (width - after - 1)), last)
    hi = max(lo, min(step - before, last))
    start = int(rng.integers(lo, hi + 1))
    return start, min(start + width, n_steps)


def worst_window(rewards: np.ndarray, width: int) -> tuple[int, int]:
    """The ``width``-step window with the lowest total team reward."""
    totals = np.convolve(rewards, np.ones(width), mode="valid")
    start = int(np.argmin(totals))
    return start, start + width


def save_case(case: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{case['id']}.json"
    path.write_text(json.dumps(case, indent=1))
    return path


def load_cases(path: Path) -> list[dict]:
    """The cases of a directory, or the single case in a file.

    With a ``manifest.json`` that has a ``cases`` list, exactly those are loaded (a missing file is an
    error, other JSON files are ignored with a warning). Without one, every case file, sorted by name.
    """
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no case files (*.json) under {path}")
    return [json.loads(f.read_text()) for f in files]


def log_text(case: dict, start: int | None = None, stop: int | None = None) -> str:
    """The step entries of ``case`` with ``start <= t < stop`` joined into one string."""
    return "\n".join(s["text"] for s in case["steps"] if (start is None or s["t"] >= start) and (stop is None or s["t"] < stop))


def with_view(case: dict, *, view: str | None = None, include_rules: bool | None = None) -> dict:
    """A copy of ``case`` shown differently: ``view="blue"`` drops red's ground truth, ``include_rules=False`` the team rules.

    Start from a case built with ``view="full"`` and the rules. The text equals what ``build_case``
    renders with those options. A case that carries ``textlog.RULES_TEXT_V1`` comes out with ``RULES_TEXT``.
    """
    from cc4lab.judge.textlog import RULES_TEXT, RULES_TEXT_V1  # imports JAX

    out = dict(case)
    pre, steps = case["preamble"], case["steps"]
    if view is not None and view != case["view"]:
        if (case["view"], view) != ("full", "blue"):
            raise ValueError(f"cannot turn a {case['view']!r}-view case into {view!r}")
        pre = pre.split("\n\nLines starting with 'Ground truth'")[0]
        steps = [{"t": s["t"], "text": "\n".join(ln for ln in s["text"].split("\n") if not ln.startswith("  Ground truth"))}
                 for s in steps]
        out["view"] = view
    if include_rules is not None and include_rules != case["include_rules"]:
        if include_rules:
            raise ValueError("cannot add the rules to a case built without them")
        for text in (RULES_TEXT, RULES_TEXT_V1):
            if "\n\n" + text in pre:
                pre = pre.replace("\n\n" + text, "")
                break
        else:
            raise ValueError("rules text not found in the preamble")
        out["include_rules"] = False
    elif case["include_rules"] and RULES_TEXT_V1 in pre:  # older case: use the current rulebook text
        pre = pre.replace(RULES_TEXT_V1, RULES_TEXT)
    out["preamble"], out["steps"] = pre, steps
    return out
