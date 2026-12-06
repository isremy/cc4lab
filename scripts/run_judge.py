"""Run judges on a folder of cases and score them against the planted answers.

    # dry run: no key, counts calls and estimates tokens
    uv run python scripts/run_judge.py results/judge/cases/L2_planted_w60_blue --method all --provider dry

    # real runs (the SDK is not in the lockfile; keys come from the environment)
    uv run --with openai    python scripts/run_judge.py CASES --method all_at_once --provider llmproxy --model MODEL
    uv run --with openai    python scripts/run_judge.py CASES --method binary_search --provider openai --model MODEL
    uv run --with anthropic python scripts/run_judge.py CASES --method all_at_once --provider anthropic --model MODEL
    uv run --with anthropic python scripts/run_judge.py CASES --method all_at_once --provider bedrock --model MODEL --region us-east-1

Methods: all_at_once, step_by_step, binary_search (LLM judges); all_at_once_calibrated (all_at_once
that may answer "no clear mistake" and gives a confidence); random_guess, first_violation,
longest_sleep_run (baselines, no LLM). ``--method all`` runs the three LLM judges, ``--method baselines``
the three baselines; all_at_once_calibrated runs only when named. step_by_step makes one call per log
step; try it with ``--max-cases`` first.

On cases with nothing planted (clean twins from ``make_clean_twins.py``, or ``--natural`` cases) there
is nothing to score; the summary gives instead how many verdicts named no agent. For
all_at_once_calibrated on the clean twins, that is how often it rightly said "no clear mistake".

To compare models, give all of them the same thinking setting (``--no-thinking``, ``--thinking`` or
the same ``--effort``). Without a flag the run is tagged ``model default``. A setting the server
rejects stops the run.

Predictions are appended to ``results/judge/runs/<cases>__<provider>__<model>.jsonl``, one line per
(case, method). A rerun skips lines already there if the case fingerprint and the settings match.
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cc4lab.judge import clients, scoring
from cc4lab.judge.cases import case_hash, load_cases
from cc4lab.judge.methods import ALSO_READS, LLM_METHODS, METHODS, REVISION

BASELINES = ("random_guess", "first_violation", "longest_sleep_run")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of case JSON files (from make_judge_cases.py), or one file")
    ap.add_argument("--method", action="append", required=True, choices=[*METHODS, "all", "baselines"],
                    help="repeatable; all = the three LLM judges, baselines = the three baselines "
                         "(all_at_once_calibrated must be named)")
    ap.add_argument("--provider", default="dry", choices=clients.PROVIDERS, help="dry (default) calls no model")
    ap.add_argument("--model", help="model id (required for every provider except dry)")
    ap.add_argument("--max-tokens", type=int, default=16000, help="output token limit per call (thinking included)")
    ap.add_argument("--effort", help="thinking effort passed to the model (low, medium, high, ...); default: the model's own")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--no-thinking", action="store_true",
                       help="openai/llmproxy: ask an open-weight reasoning model to answer without its thinking phase")
    think.add_argument("--thinking", action="store_true",
                       help="openai/llmproxy: ask an open-weight reasoning model explicitly for its thinking phase")
    ap.add_argument("--region", help="AWS region, for --provider bedrock")
    ap.add_argument("--max-cases", type=int, help="use only the first N cases")
    ap.add_argument("--workers", type=int, default=4, help="cases judged in parallel (default 4)")
    ap.add_argument("--out", type=Path, help="predictions file (default: derived from cases, provider and model)")
    args = ap.parse_args()

    methods = []
    for m in args.method:
        methods += list(LLM_METHODS) if m == "all" else list(BASELINES) if m == "baselines" else [m]
    methods = list(dict.fromkeys(methods))
    cases = [c for c in load_cases(args.cases) if "steps" in c][: args.max_cases]
    client = clients.make_client(args.provider, args.model, effort=args.effort, region=args.region, max_tokens=args.max_tokens,
                                 thinking=False if args.no_thinking else True if args.thinking else None)
    tag = f"{args.cases.stem if args.cases.is_file() else args.cases.name}__{client.provider}__{client.model.replace('/', '_')}"
    if args.effort:
        tag += f"__{args.effort}"
    if args.no_thinking:
        tag += "__nothink"
    if args.thinking:
        tag += "__think"
    thinking_setting = client.thinking_setting
    settings = {"provider": client.provider, "model": client.model, "thinking_setting": thinking_setting, "max_tokens": args.max_tokens}
    if args.provider != "dry":
        print(f"[judge] thinking: {thinking_setting}"
              + ("  (not matched across models: do not compare this run with other models)" if thinking_setting == "model default" else ""))
    out = args.out or Path("results/judge/runs") / f"{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    hashes = {(c["id"], m): case_hash(c, ALSO_READS.get(m, ())) for c in cases for m in methods}
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            p = json.loads(line)
            if p["method"] in methods and p["method"] not in BASELINES:
                # one file, one run: every saved verdict of a requested method, also for cases not in this batch
                if p.get("settings") != settings:
                    raise SystemExit(f"{out} was written with settings {p.get('settings')}, this run uses {settings} "
                                     "(a verdict saved before the output limit was recorded counts as different). "
                                     "Use another --out file.")
                if p.get("method_revision") != REVISION:
                    raise SystemExit(f"{out} holds {p['method']} verdicts from an earlier version of the judge prompts "
                                     "or parsers. Use another --out file.")
            # reuse only for the same case content
            if (p["case_id"], p["method"]) in hashes and p.get("case_hash") != hashes[(p["case_id"], p["method"])]:
                raise SystemExit(f"{out} holds a verdict for {p['case_id']} given on a different version of that case "
                                 "(or saved before verdicts recorded the case). Use another --out file.")
            done[(p["case_id"], p["method"])] = p
    todo = [(c, m) for c in cases for m in methods if (c["id"], m) not in done]
    print(f"[judge] {len(cases)} cases x {len(methods)} methods on {client.provider}:{client.model}; "
          f"{len(todo)} to run, {len(cases) * len(methods) - len(todo)} already in {out}")
    if args.provider == "dry":
        print("[judge] DRY RUN: no model is called. Accuracies below are chance by construction; "
              "token counts are estimates (4 characters per token, 200 output tokens per call).")

    def run(job):
        case, method = job
        pred = METHODS[method](case, client, random.Random(f"{case['id']}/{method}"))
        pred["thinking_setting"] = thinking_setting
        pred["settings"] = settings
        pred["method_revision"] = REVISION
        pred["case_hash"] = hashes[(case["id"], method)]
        pred["window"] = case["window"]
        return pred | {"truth": case.get("truth") and {k: case["truth"][k] for k in ("agent", "step", "kind")}}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool, out.open("a") as f:
        for pred in pool.map(run, todo):
            f.write(json.dumps(pred) + "\n")
            f.flush()
            done[(pred["case_id"], pred["method"])] = pred
            t = pred["truth"]
            print(f"  {pred['method']:<15} {pred['case_id']:<40} -> {pred['agent']} @ {pred['step']}"
                  + (f"   (truth {t['agent']} @ {t['step']})" if t else ""))

    print()
    for method in methods:
        preds = [p for (cid, m), p in done.items() if m == method]
        s = scoring.score(cases, preds)
        print(scoring.format_table(method, s))
        u = scoring.no_agent_named(cases, preds)
        if u["n"]:
            print(f"  {u['n']} cases with nothing planted: {u['no_agent']} verdicts named no agent"
                  + (f", {u['abstained']} of them \"no clear mistake\"" if method == "all_at_once_calibrated" else ""))
        if s.get("n") and s["calls"]:
            cost = clients.cost_usd(args.model or "", s["input_tokens"], s["output_tokens"]) if args.provider != "dry" else None
            if cost is not None:
                print(f"  about ${cost:.2f} at list price, before cache discounts")
            elif args.provider == "dry":
                est = ", ".join(f"{m} ${clients.cost_usd(m, s['input_tokens'], s['output_tokens']):.2f}" for m in clients.PRICES)
                print(f"  estimated cost at list price, before cache discounts: {est}")
        print()


if __name__ == "__main__":
    main()
