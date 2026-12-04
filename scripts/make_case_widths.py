"""Rebuild a folder of planted cases with other window widths (same episode, fault and answer).

    uv run python scripts/make_case_widths.py results/judge/cases/trained_planted_w60_full --policy trained --model RUN --width 30 --width 120

A narrower window lies inside the original and keeps at least 5 steps before the planted step;
a wider one contains the original. Output goes to sibling folders with ``_w<width>_`` in the name.
Each case is first rebuilt at its original width and compared with the stored log; on a mismatch
nothing is written for it and the script exits with an error. Input cases must be ``--view full``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import env as E  # noqa: E402
from cc4lab.judge import cases as C  # noqa: E402
from cc4lab.judge import planting as P  # noqa: E402
from cc4lab.recording import make_recorder  # noqa: E402
from make_judge_cases import get_policy  # noqa: E402


def nested_window(start: int, stop: int, step: int, width: int, rng: np.random.Generator, n_steps: int) -> tuple[int, int]:
    """A ``width``-step window inside ``[start, stop)`` (narrower) or around it (wider) that holds ``step``."""
    old = stop - start
    if width <= old:
        lo = max(start, step - (width - 21), 0)  # keep 20 steps after the fault where possible
        hi = max(lo, min(step - 5, stop - width))
        lo = min(lo, hi)
    else:
        lo = max(0, stop - width)
        hi = max(lo, min(start, n_steps - width))
    s = int(rng.integers(lo, hi + 1))
    return s, s + width


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of planted cases (from make_judge_cases.py)")
    ap.add_argument("--policy", default="L2", help="the policy the cases were made with")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--width", type=int, action="append", required=True, help="new window width in steps (repeatable)")
    ap.add_argument("--rng", type=int, default=0, help="seed for where the new windows start (default 0)")
    args = ap.parse_args()

    planted = [c for c in C.load_cases(args.cases) if "steps" in c and c.get("truth")]
    record = make_recorder(E.make_env(), get_policy(args.policy, args.model))
    rng = np.random.default_rng(args.rng)
    T = E.EPISODE_LENGTH
    same, written = 0, {}
    for old in planted:
        t = old["truth"]
        fault = P.Fault(t["kind"], int(t["agent"][-1]), t["step"], tuple(t["actions"]), tuple(t.get("banned", ())), t.get("hold", 0))
        ep = P.replay(record, old["seed"], fault)
        render = {"view": old["view"], "hints": old["hints"], "include_rules": old["include_rules"]}
        start, stop = old["window"]
        again = C.build_case(ep, case_id=old["id"], policy=old["policy"], seed=old["seed"], start=start, stop=stop,
                             fault=fault, harm=old["harm"], **render)
        if again["steps"] != old["steps"]:  # replay differs from the stored case
            print(f"  {old['id']}: REPLAY MISMATCH with the stored case; skipped")
            continue
        same += 1
        for w in args.width:
            a, b = nested_window(start, stop, fault.step, w, rng, T)
            case = C.build_case(ep, case_id=old["id"], policy=old["policy"], seed=old["seed"], start=a, stop=b,
                                fault=fault, harm=old["harm"], **render)
            name = re.sub(r"_w\d+", f"_w{w}", args.cases.name) if re.search(r"_w\d+", args.cases.name) else f"{args.cases.name}_w{w}"
            C.save_case(case, args.cases.with_name(name))
            written.setdefault(name, []).append(case["id"])
    for name, ids in written.items():
        C.write_manifest(args.cases.with_name(name), ids, derived_from=str(args.cases))
    print(f"{same} of {len(planted)} cases replayed identically and were rebuilt at widths {args.width}")
    if same < len(planted):
        raise SystemExit(f"{len(planted) - same} case(s) failed the replay check and were not rebuilt")


if __name__ == "__main__":
    main()
