"""Summarise predictions files from ``run_judge.py`` / ``shapley_on_cases.py``.

    uv run python scripts/compare_judge_runs.py results/judge/runs/PLANTED_*.jsonl
    uv run python scripts/compare_judge_runs.py PLANTED.jsonl --twin TWIN.jsonl

Per file and method: agent accuracy, and agent right with the step within 0 and within 5.
``--twin`` takes the same judge's predictions on the clean twins (``make_clean_twins.py``) and
adds how often the planted agent is named when nothing was planted (chance is 20%).
"first 5 steps" counts answers that point at the first 5 steps of the window, where no fault is planted.
"no agent" counts verdicts that name no agent, on the planted cases and (with ``--twin``) on their
twins: all_at_once_calibrated saying "no clear mistake", step_by_step finding no mistake, or a reply
that could not be read. A judge that tells the two apart says it often on the twins and rarely on
the planted cases.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path) -> dict:
    rows = defaultdict(dict)
    for line in path.read_text().splitlines():
        p = json.loads(line)
        rows[p["method"]][p["case_id"]] = p
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+", help="predictions files on planted cases")
    ap.add_argument("--twin", type=Path, action="append", default=[], help="predictions on the clean twins, one per runs file, same order")
    args = ap.parse_args()
    if args.twin and len(args.twin) != len(args.runs):
        raise SystemExit("give one --twin file per runs file, in the same order")

    print(f"{'file / method':<64} {'n':>3} {'agent':>6} {'+step=0':>8} {'+step<=5':>9} {'twin same agent':>16} {'first 5 steps':>14} {'no agent':>9} {'twin no agent':>14}  picks")
    for i, path in enumerate(args.runs):
        twins = load(args.twin[i]) if args.twin else {}
        for method, preds in load(path).items():
            rows = [p for p in preds.values() if p.get("truth")]
            if not rows:
                continue
            n = len(rows)
            agent = [p["agent"] == p["truth"]["agent"] for p in rows]
            near = lambda p, k: p["step"] is not None and abs(p["step"] - p["truth"]["step"]) <= k  # noqa: E731
            both0 = sum(a and near(p, 0) for a, p in zip(agent, rows))
            both5 = sum(a and near(p, 5) for a, p in zip(agent, rows))
            paired = [(p, twins[method][p["case_id"]]) for p in rows if p["case_id"] in twins.get(method, {})]
            tw = [twin["agent"] == p["truth"]["agent"] for p, twin in paired]
            none = f"{sum(p['agent'] is None for p in rows)}/{n}"
            twin_none = f"{sum(twin['agent'] is None for _, twin in paired)}/{len(paired)}" if paired else "-"
            placed = [p["step"] - p["window"][0] < 5 for p in rows if p.get("window") and p["step"] is not None]
            early = f"{sum(placed)}/{len(placed)}" if placed else "-"
            picks = " ".join(f"{a or 'none'}:{c}" for a, c in sorted(Counter(p["agent"] for p in rows).items(), key=lambda x: str(x[0])))
            pct = lambda x: f"{100 * x / n:.0f}%"  # noqa: E731
            print(f"{(path.stem + ' / ' + method)[-64:]:<64} {n:>3} {pct(sum(agent)):>6} {pct(both0):>8} {pct(both5):>9} "
                  f"{(f'{sum(tw)}/{len(tw)}' if tw else '-'):>16} {early:>14} {none:>9} {twin_none:>14}  {picks}")


if __name__ == "__main__":
    main()
