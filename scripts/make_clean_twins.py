"""For a folder of planted cases, write the same windows of the same episodes with nothing planted.

    uv run python scripts/make_clean_twins.py results/judge/cases/trained_planted_w60_full --policy trained --model RUN

A twin keeps the planted case's id, seed, window and presentation; ``truth`` is None and
``twin_truth`` holds the planted answer of its sibling (not shown to the judge). Twins go to
``<cases>_clean``. The two logs are identical before the planted step.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import env as E  # noqa: E402
from cc4lab.judge import cases as C  # noqa: E402
from cc4lab.recording import make_recorder  # noqa: E402
from make_judge_cases import get_policy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of planted cases (from make_judge_cases.py)")
    ap.add_argument("--policy", default="L2", help="the policy the cases were made with")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--out", type=Path, help="output folder (default: <cases>_clean)")
    args = ap.parse_args()
    planted = [c for c in C.load_cases(args.cases) if "steps" in c and c.get("truth")]
    out = args.out or args.cases.with_name(args.cases.name + "_clean")
    record = make_recorder(E.make_env(), get_policy(args.policy, args.model))
    clean = {}
    for p in planted:
        if p["policy"] != args.policy:
            raise SystemExit(f"{p['id']} was made with policy {p['policy']!r}, not {args.policy!r}")
        if p["seed"] not in clean:
            clean[p["seed"]] = record(p["seed"])
        start, stop = p["window"]
        twin = C.build_case(clean[p["seed"]], case_id=p["id"], policy=p["policy"], seed=p["seed"], start=start, stop=stop,
                            view=p["view"], hints=p["hints"], include_rules=p["include_rules"])
        if p.get("labels"):
            twin = C.with_labels(twin)
        # same preamble as the planted case, whatever rules text it was built with
        twin["preamble"] = p["preamble"]
        first = p["truth"]["step"] - start  # logs must agree up to the planted step
        if [s["text"] for s in twin["steps"][:first]] != [s["text"] for s in p["steps"][:first]]:
            raise SystemExit(f"{p['id']}: the clean episode differs from the planted one before the planted step")
        C.save_case(twin | {"twin_truth": p["truth"], "planted_window_reward": p["window_reward"]}, out)
    C.write_manifest(out, [p["id"] for p in planted], derived_from=str(args.cases), twins=True)
    print(f"{len(planted)} clean twins -> {out}")


if __name__ == "__main__":
    main()
