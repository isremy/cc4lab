"""Copy a folder of cases to a new folder with the current rulebook text in the prompt.

    uv run python scripts/update_case_rules.py results/judge/cases/trained_planted2_w60_full results/judge/cases/trained_planted3_w60_full

Replaces the older three-rule text (``textlog.RULES_TEXT_V1``) with ``textlog.RULES_TEXT``.
Episode, window, log and answer are not changed and nothing is replayed. ``needless_restore``
cases are left out and counted. The source folder is not modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cc4lab.judge.cases import load_cases, save_case, with_view
from cc4lab.judge.planting import KINDS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="folder of cases")
    ap.add_argument("dst", type=Path, help="new folder to write")
    args = ap.parse_args()
    kept, dropped = [], []
    for case in load_cases(args.src):
        if "steps" not in case:
            continue
        truth = case.get("truth") or case.get("twin_truth")
        if truth and truth["kind"] not in KINDS:
            dropped.append(case["id"])
            continue
        save_case(with_view(case), args.dst)
        kept.append(case["id"])
    manifest = {"derived_from": str(args.src), "rules_text": "RULEBOOK.md (textlog.RULES_TEXT)", "cases": kept,
                "dropped": dropped, "dropped_why": "fault kind no longer exists"}
    src_manifest = args.src / "manifest.json"
    if src_manifest.exists():
        manifest["source_options"] = json.loads(src_manifest.read_text()).get("options")
    (args.dst / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(kept)} cases -> {args.dst}" + (f"; dropped {dropped}" if dropped else ""))


if __name__ == "__main__":
    main()
