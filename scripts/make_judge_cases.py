"""Build cases for the LLM judges: episodes with one planted mistake, rendered as text logs.

    uv run python scripts/make_judge_cases.py --policy L2 --seed 0 --seed 1 --per-seed 4
    uv run python scripts/make_judge_cases.py --policy trained --model ~/cc4lab-exp/s43 --seed 0 --per-seed 4
    uv run python scripts/make_judge_cases.py --policy trained --model ~/cc4lab-exp/s43 --seed 0 --natural

Per seed: record the clean episode, then pick a fault kind, an agent and a step, replay with the
fault and measure the team reward it cost (``cc4lab.judge.planting.measure_harm``). A fault is
kept if it cost at least ``--min-harm`` points in the episode itself and on average over other
random futures. Rejected attempts are counted in ``manifest.json``.

``--natural`` writes one unlabelled case per seed instead: the window with the worst team reward.

Cases go to ``results/judge/cases/<name>/`` (gitignored), one JSON file each.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import env as E  # noqa: E402
from cc4lab.judge import cases as C  # noqa: E402
from cc4lab.judge import planting as P  # noqa: E402
from cc4lab.policies import trivial  # noqa: E402
from cc4lab.policies.loaders import load_policy  # noqa: E402
from cc4lab.policies.rulebook import RUNGS, make_rulebook  # noqa: E402
from cc4lab.recording import make_recorder  # noqa: E402


def resolve_model(run: Path) -> Path:
    """A ``model_*.safetensors`` file, or the single one inside a run directory."""
    run = run.expanduser().resolve()
    if run.is_file():
        return run
    found = sorted(run.rglob("model_*.safetensors"))
    if len(found) != 1:
        listing = "\n  ".join(map(str, found)) or "(none)"
        raise SystemExit(f"expected exactly one model_*.safetensors under {run}, found:\n  {listing}")
    return found[0]


def get_policy(name: str, model: Path | None):
    if name == "trained":
        if model is None:
            raise SystemExit("--policy trained needs --model (a run directory or model_<tag>.safetensors)")
        return load_policy(resolve_model(model))
    if name in RUNGS:
        return make_rulebook(RUNGS[name])
    if name == "random":
        return trivial.random_valid
    raise SystemExit(f"unknown policy {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="L2", help=f"who plays blue: trained, random, or a rulebook rung {sorted(RUNGS)} (default L2)")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--seed", type=int, action="append", help="episode seed (repeatable; default 0)")
    ap.add_argument("--per-seed", type=int, default=4, help="planted cases to keep per seed (default 4)")
    ap.add_argument("--kind", action="append", choices=P.KINDS, help="fault kinds to plant (repeatable; default all)")
    ap.add_argument("--window", type=int, default=60, help="steps of log given to the judge (default 60)")
    ap.add_argument("--duration", type=int, default=10, help="steps during which the faulty agent cannot undo its mistake (default 10)")
    ap.add_argument("--duration-max", type=int, help="draw each fault's duration uniformly from --duration to this value (default: fixed)")
    ap.add_argument("--style", default="policy", choices=P.STYLES,
                    help="after the mistake: policy = the agent's own policy with the undo banned (default); "
                         "sleep = forced Sleeps (older cases; leaks the answer, see cc4lab.judge.planting)")
    ap.add_argument("--horizon", type=int, default=100, help="steps after the fault over which harm is measured (default 100)")
    ap.add_argument("--futures", type=int, default=4, help="other random futures used to average the harm (default 4)")
    ap.add_argument("--min-harm", type=float, default=5.0, help="keep a fault only if it cost at least this many points (default 5)")
    ap.add_argument("--max-attempts", type=int, default=40, help="attempts per seed before giving up (default 40)")
    ap.add_argument("--view", default="blue", choices=["blue", "full"], help="blue: what blue saw; full: adds red's ground truth")
    ap.add_argument("--hints", action="store_true", help="print the rule checker's labels in the log (makes the task easy)")
    ap.add_argument("--no-rules", action="store_true", help="leave the team rules out of the preamble")
    ap.add_argument("--natural", action="store_true", help="no planting: one unlabelled worst-window case per seed")
    ap.add_argument("--name", help="output folder name under results/judge/cases (default: derived from the options)")
    ap.add_argument("--rng", type=int, default=0, help="seed for the choice of faults and windows (default 0)")
    args = ap.parse_args()

    seeds = args.seed or [0]
    kinds = args.kind or list(P.KINDS)
    E.describe_backend()
    env = E.make_env()
    record = make_recorder(env, get_policy(args.policy, args.model))
    name = args.name or f"{args.policy}_{'natural' if args.natural else 'planted'}_w{args.window}_{args.view}"
    out_dir = Path("results/judge/cases") / name
    render = {"view": args.view, "hints": args.hints, "include_rules": not args.no_rules}
    T = E.EPISODE_LENGTH
    manifest = {"options": vars(args) | {"model": str(args.model) if args.model else None}, "jaxborg_commit": E.jaxborg_commit(),
                "cases": [], "rejected": []}

    for seed in seeds:
        clean = record(seed)
        print(f"[cases] seed {seed}: clean return {clean.steps['reward'].sum():.0f}")
        if args.natural:
            start, stop = C.worst_window(clean.steps["reward"], args.window)
            case = C.build_case(clean, case_id=f"{args.policy}_s{seed}_natural", policy=args.policy, seed=seed,
                                start=start, stop=stop, **render)
            C.save_case(case, out_dir)
            manifest["cases"].append(case["id"])
            print(f"  natural window {start}-{stop - 1}, reward {case['window_reward']:.0f}")
            continue
        rng = np.random.default_rng([args.rng, seed])
        kept = 0
        for attempt in range(args.max_attempts):
            if kept >= args.per_seed:
                break
            kind = kinds[(kept + attempt) % len(kinds)]
            agent = int(rng.integers(E.N_BLUE))
            steps = P.candidate_steps(env, clean, kind, agent, 20, T - 40)
            duration = int(rng.integers(args.duration, max(args.duration, args.duration_max or 0) + 1))
            fault = P.make_fault(env, clean, kind, agent, int(rng.choice(steps)), rng, duration, args.style) if len(steps) else None
            if fault is None:
                manifest["rejected"].append({"seed": seed, "kind": kind, "agent": agent, "step": None, "why": "cannot be planted"})
                continue
            try:
                harm = P.measure_harm(record, seed, fault, horizon=args.horizon, n_futures=args.futures, clean=clean,
                                      min_actual=args.min_harm)
            except P.PlantingFailed as e:
                manifest["rejected"].append(fault.to_json() | {"seed": seed, "why": f"did not take effect: {e}"})
                print(f"  rejected  {kind} by blue_{agent} at step {fault.step}: {e}")
                continue
            planted = harm.pop("episode")
            summary = f"{kind} by blue_{agent} at step {fault.step}: cost {harm['actual']:.0f} (other futures {harm.get('mean', float('nan')):.1f})"
            if harm["actual"] < args.min_harm or harm.get("mean", args.min_harm) < args.min_harm:
                manifest["rejected"].append(fault.to_json() | {"seed": seed, "harm": harm, "why": "harm below --min-harm"})
                print(f"  rejected  {summary}")
                continue
            start, stop = C.choose_window(fault.step, args.window, rng, T)
            case = C.build_case(planted, case_id=f"{args.policy}_s{seed}_{kind}_a{agent}_t{fault.step}", policy=args.policy,
                                seed=seed, start=start, stop=stop, fault=fault, harm=harm, **render)
            C.save_case(case, out_dir)
            manifest["cases"].append(case["id"])
            kept += 1
            print(f"  kept      {summary}; window {start}-{stop - 1}")
        if kept < args.per_seed:
            print(f"  only {kept} of {args.per_seed} cases found in {args.max_attempts} attempts")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"[cases] {len(manifest['cases'])} cases, {len(manifest['rejected'])} rejected attempts -> {out_dir}")


if __name__ == "__main__":
    main()
