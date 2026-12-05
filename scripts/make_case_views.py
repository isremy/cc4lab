"""Derive the other presentations of a folder of cases.

    uv run python scripts/make_case_views.py results/judge/cases/trained_planted_w60_full

From cases built with ``--view full`` and the team rules, writes four sibling folders
``<set>__<view>_<rules|norules>``. Case ids, windows and answers are the same in all four.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cc4lab.judge.cases import load_cases, save_case, with_labels, with_view, write_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of cases built with --view full and the rules")
    ap.add_argument("--labels", action="store_true",
                    help="also write <set>__blue_rules_labels: the blue view with the rule checker's flags printed")
    ap.add_argument("--out", type=Path, help="parent folder for the four variants (default: next to the input)")
    args = ap.parse_args()
    cases = [c for c in load_cases(args.cases) if "steps" in c]
    parent = args.out or args.cases.parent
    stem = args.cases.name.removesuffix("_full")
    for view in ("full", "blue"):
        for rules in (True, False):
            out = parent / f"{stem}__{view}_{'rules' if rules else 'norules'}"
            for case in cases:
                save_case(with_view(case, view=view, include_rules=rules), out)
            write_manifest(out, [c["id"] for c in cases], derived_from=str(args.cases), view=view, include_rules=rules)
            print(f"{len(cases)} cases -> {out}")
    if args.labels:
        out = parent / f"{stem}__blue_rules_labels"
        for case in cases:
            save_case(with_labels(with_view(case, view="blue")), out)
        write_manifest(out, [c["id"] for c in cases], derived_from=str(args.cases), view="blue", include_rules=True, labels=True)
        print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main()
