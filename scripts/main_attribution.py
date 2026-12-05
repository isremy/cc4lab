"""Main attribution run: Shapley over the 5 blue agents on the worst failure windows of trained policies.

    # the planned run: 4 checkpoints x episodes 0-1 x worst window, references L1 L2 L5, K = 130
    uv run python scripts/main_attribution.py
    # list the branches (window, branch step, horizon) without running coalitions
    uv run python scripts/main_attribution.py --plan-only
    # time one branch with a small K before the full run
    uv run python scripts/main_attribution.py --max-branches 1 --keys 8 --out-dir results/main_run_smoke
    # rebuild summary.csv from the saved branch files
    uv run python scripts/main_attribution.py --summarize-only

Per checkpoint and episode seed N (episode N is the one ``eval_checkpoint.py``, ``violation_rates.py``,
``visualize_run.py`` and the judge recorder call episode N: reset and step keys from ``PRNGKey(N)``):

1. Record the observed episode with ``cc4lab.recording`` (actions, rewards, rule-violation flags).
2. Find the ``--n-windows`` worst non-overlapping windows of ``--window`` steps (``cc4lab.failures``),
   branch ``--lookback`` steps before each and evaluate through it plus ``--tail`` steps (the "span").
3. From the branch state, run all 32 coalitions for every ``--reference`` over the same K keys
   (common random numbers across coalitions *and* references). Key 0 is the episode's own key, so the
   all-actual coalition replays the observed span exactly (checked); keys 1..K-1 are
   ``jax.random.split(PRNGKey(20000 + N), K - 1)``.
4. Exact Shapley and leave-one-out per key, for both cost modes (one rollout gives both).

Outputs under ``--out-dir`` (default ``results/main_run/``, gitignored):

- ``branches/<branch_id>__<reference>.json``: one self-contained record per branch and reference
  (schema ``cc4lab.main_attribution/1``): provenance (cc4lab and jaxborg commits, checkpoint path
  and sha256, backend), the episode, window, branch step and horizon, the K keys as raw uint32 data,
  the full coalition values ``values.raw`` and ``values.ignored_restores`` (32 x K; row ``c`` holds
  agent ``i`` iff bit ``i`` of ``c`` is set, row 31 = all actual), Shapley and LOO per key and summarized
  for both cost modes, the replay check, and the observed rule-violation counts per agent over the
  span and the whole episode. Another attribution method can work from ``values`` alone; a method
  that needs to re-simulate has everything to replay the branch (same checkpoint, jaxborg pin, CPU).
- ``cases/<checkpoint>/``: the span of every branch as a natural (unplanted) judge case with
  ``manifest.json``, in the format of ``make_judge_cases.py --natural --view full``. Judge it with
  ``run_judge.py``, derive other views with ``make_case_views.py``, or rerun Shapley on it with
  ``shapley_on_cases.py --policy trained --model <checkpoint>``. With no planted answer, compare the
  judge with Shapley by agreement, not accuracy.
- ``summary.csv``: one row per branch, reference, cost mode and agent.

A rerun skips (branch, reference) files that already exist with the same settings and checkpoint;
different settings stop the run (use another ``--out-dir``). A branch whose replay check fails gets
no file and the script exits with an error at the end. The primary cost mode is ``raw``, or
``busy_corrected`` for a reference that can Restore (L5, RULEBOOK.md §6.3); both are saved.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxborg.constants import SUBNET_NAMES

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import env as E  # noqa: E402
from cc4lab import rollout as R  # noqa: E402
from cc4lab.attribution import coalition_masks  # noqa: E402
from cc4lab.attribution.loo import loo_values  # noqa: E402
from cc4lab.attribution.shapley import shapley_values  # noqa: E402
from cc4lab.failures import TERMS, find_windows, observed_profile, plan  # noqa: E402
from cc4lab.judge import cases as C  # noqa: E402
from cc4lab.policies.loaders import checkpoint_info, load_policy  # noqa: E402
from cc4lab.policies.rulebook import RUNGS, make_rulebook  # noqa: E402
from cc4lab.policies.trivial import always_sleep  # noqa: E402
from cc4lab.recording import FLAG_NAMES, make_recorder  # noqa: E402
from make_judge_cases import resolve_model  # noqa: E402

SCHEMA = "cc4lab.main_attribution/1"
REPO = Path(__file__).resolve().parents[1]
EXP = Path.home() / "cc4lab-exp"
DEFAULT_RUNS = [EXP / "ippo_jax/default_seed42", EXP / "s43", EXP / "s44", EXP / "s45"]
REFERENCES = {"sleep": always_sleep} | {name: make_rulebook(cfg) for name, cfg in RUNGS.items()}
COST_MODES = ("raw", "busy_corrected")
FRESH_KEY_BASE = 20_000  # keys 1..K-1 of episode N: split(PRNGKey(FRESH_KEY_BASE + N), K - 1), as attribute_branch.py
REPLAY_TOL = 1e-3


def primary_cost_mode(reference: str) -> str:
    return "busy_corrected" if reference in RUNGS and RUNGS[reference].needs_busy_corrected else "raw"


def branch_keys(seed: int, k: int) -> jax.Array:
    """``(K, 2)``: key 0 is the episode's own key ``PRNGKey(seed)``, the rest fresh randomness."""
    fresh = jax.random.split(jax.random.PRNGKey(FRESH_KEY_BASE + seed), max(k - 1, 0))
    return jnp.concatenate([jax.random.PRNGKey(seed)[None], fresh])[:k]


def summarize_attribution(v: np.ndarray) -> dict:
    """Shapley and LOO per key and summarized, from ``(32, K)`` coalition values."""
    phi, loo = np.asarray(shapley_values(jnp.asarray(v))), np.asarray(loo_values(jnp.asarray(v)))
    k = v.shape[1]

    def se(x):
        return (x.std(axis=1, ddof=1) / np.sqrt(k)).tolist() if k > 1 else [None] * x.shape[0]

    return {
        "shapley": _r(phi), "loo": _r(loo),
        "shapley_realized": _r(phi[:, 0]), "shapley_mean": _r(phi.mean(1)), "shapley_se": _r(se(phi)),
        "loo_realized": _r(loo[:, 0]), "loo_mean": _r(loo.mean(1)), "loo_se": _r(se(loo)),
        "v_all_mean": float(v[-1].mean()), "v_none_mean": float(v[0].mean()),
        "efficiency_max_error": float(np.abs(phi.sum(0) - (v[-1] - v[0])).max()),
    }


def _r(x, nd: int = 4):
    """Round nested floats for JSON (None passes through)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_r(y, nd) for y in x]
    return None if x is None else round(float(x), nd)


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def make_advance(env, policy):
    """Jitted ``(state, key, t) -> state`` after running ``policy`` to step ``t`` (``rollout``'s key schedule)."""

    def advance(state, key, t):
        masks = E.action_masks(env, state)

        def body(st):
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = R.step_keys(key, st.state.time)
            return E.step(env, env_key, st, policy(agent_keys, obs, masks))[1]

        return jax.lax.while_loop(lambda st: st.state.time < t, body, state)

    return jax.jit(advance)


def settings_of(args, reference: str) -> dict:
    """What a saved file must match to be reused."""
    return {"reference": reference, "keys": args.keys, "window": args.window, "lookback": args.lookback,
            "tail": args.tail, "term": args.term, "fresh_key_base": FRESH_KEY_BASE}


def write_cases(folder: Path, cases: dict, ckpt: Path, args) -> None:
    """Save the judge cases of one checkpoint and a manifest listing every case file in the folder."""
    for case in cases.values():
        C.save_case(case, folder)
    ids = sorted(f.stem for f in folder.glob("*.json") if f.name != "manifest.json")
    manifest = {"options": {"policy": "trained", "model": str(ckpt), "natural": True, "view": "full",
                            "source": "main_attribution.py", "window": args.window, "lookback": args.lookback,
                            "tail": args.tail, "term": args.term},
                "jaxborg_commit": E.jaxborg_commit(), "cases": ids, "rejected": []}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


def summary_rows(branch_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(branch_dir.glob("*.json")):
        rec = json.loads(path.read_text())
        span_flags = np.asarray(rec["observed_rule_flags"]["span_counts"])
        for mode, att in rec["attribution"].items():
            for i in range(E.N_BLUE):
                rows.append({
                    "checkpoint": rec["episode"]["checkpoint_tag"], "seed": rec["episode"]["seed"],
                    "branch_id": rec["branch_id"], "reference": rec["reference"], "cost_mode": mode,
                    "primary": mode == rec["primary_cost_mode"], "agent": f"blue_{i}",
                    "span_start": rec["branch"]["span"][0], "span_stop": rec["branch"]["span"][1],
                    "window_reward": rec["window"]["reward"], "keys": rec["settings"]["keys"],
                    "shapley_realized": att["shapley_realized"][i], "shapley_mean": att["shapley_mean"][i],
                    "shapley_se": att["shapley_se"][i], "loo_mean": att["loo_mean"][i], "loo_se": att["loo_se"][i],
                    **{f"span_{name}": int(span_flags[i, j]) for j, name in enumerate(rec["observed_rule_flags"]["flag_names"])},
                })
    return rows


def write_summary(out_dir: Path) -> None:
    rows = summary_rows(out_dir / "branches")
    if not rows:
        print(f"[main] no branch files under {out_dir / 'branches'}")
        return
    with (out_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[main] summary of {len({r['branch_id'] + r['reference'] for r in rows})} branch files -> {out_dir / 'summary.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", default=DEFAULT_RUNS,
                    help="run directories or model_*.safetensors files (default: the four trained seeds 42-45)")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1], help="episode seeds per checkpoint (default 0 1)")
    ap.add_argument("--references", nargs="+", choices=REFERENCES, default=["L1", "L2", "L5"])
    ap.add_argument("--window", type=int, default=20, help="failure window length W (default 20)")
    ap.add_argument("--n-windows", type=int, default=1, help="worst non-overlapping windows per episode (default 1)")
    ap.add_argument("--term", choices=("total", *TERMS), default="total", help="penalty term windows are ranked by")
    ap.add_argument("--lookback", type=int, default=20, help="branch this many steps before the window (default 20)")
    ap.add_argument("--tail", type=int, default=50, help="evaluate this many steps after the window (default 50)")
    ap.add_argument("--keys", type=int, default=130, help="K random futures including the observed one (default 130)")
    ap.add_argument("--batch-mode", choices=("map", "vmap"), default="map", help="map on CPU, vmap on GPU")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "main_run")
    ap.add_argument("--max-branches", type=int, help="stop after this many branches (for timing)")
    ap.add_argument("--plan-only", action="store_true", help="print the branches and exit")
    ap.add_argument("--summarize-only", action="store_true", help="rebuild summary.csv from saved files and exit")
    args = ap.parse_args()
    if args.summarize_only:
        write_summary(args.out_dir)
        return
    if args.keys < 2:
        ap.error("--keys must be at least 2 (key 0 is the observed episode)")

    backend = E.describe_backend()
    git = git_state()
    if git["dirty"] and not args.plan_only:
        print("[main] warning: the cc4lab checkout has uncommitted changes; results record commit "
              f"{git['commit'][:7]} + dirty")
    env = E.make_env()
    masks = jnp.asarray(coalition_masks(E.N_BLUE))
    branch_dir = args.out_dir / "branches"
    branch_dir.mkdir(parents=True, exist_ok=True)
    n_branches = done = skipped = failed = 0
    started = time.time()

    for run in args.runs:
        ckpt = resolve_model(run)
        tag = ckpt.stem.removeprefix("model_")
        ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        actual = load_policy(ckpt)
        record = make_recorder(env, actual)
        profile_fn = jax.jit(lambda s, k: observed_profile(env, actual, s, k, E.EPISODE_LENGTH))
        advance = make_advance(env, actual)
        parts_fns: dict = {}
        cases: dict = {}
        print(f"\n[main] checkpoint {tag} ({ckpt})")

        for seed in args.episodes:
            if args.max_branches is not None and n_branches >= args.max_branches:
                break
            key = jax.random.PRNGKey(seed)
            ep = record(seed)
            profile = np.asarray(profile_fn(ep.state0, key))
            windows = find_windows(profile, args.window, n=args.n_windows, term=args.term)
            for win in windows:
                if args.max_branches is not None and n_branches >= args.max_branches:
                    break
                n_branches += 1
                branch_t, horizon = plan(win, args.lookback, args.tail, E.EPISODE_LENGTH)
                span = (branch_t, branch_t + horizon)
                branch_id = f"{tag}_ep{seed}_w{win.rank}"
                print(f"  {branch_id}: window {win.start}-{win.end - 1} ({args.term} reward {win.reward:.0f}, mostly "
                      f"{SUBNET_NAMES[win.subnet]} / {win.term}); branch at {branch_t}, span {span[0]}-{span[1] - 1}")
                case_id = f"main_{branch_id}"
                cases[case_id] = C.build_case(ep, case_id=case_id, policy="trained", seed=seed, start=span[0],
                                              stop=span[1], view="full") | {
                    "source": {"script": "main_attribution.py", "branch_id": branch_id, "checkpoint": tag,
                               "failure_window": [win.start, win.end]}}
                if args.plan_only:
                    continue

                observed_span = float(ep.steps["reward"][span[0] : span[1]].sum())
                flags = ep.steps["flags"].astype(int)
                rule_flags = {"flag_names": list(FLAG_NAMES), "agents": list(C.AGENTS),
                              "span_counts": flags[span[0] : span[1]].sum(0).tolist(),
                              "episode_counts": flags.sum(0).tolist(), "episode_steps": E.EPISODE_LENGTH}
                state = None
                keys = branch_keys(seed, args.keys)
                for reference in args.references:
                    out = branch_dir / f"{branch_id}__{reference}.json"
                    settings = settings_of(args, reference)
                    if out.exists():
                        old = json.loads(out.read_text())
                        if old.get("settings") != settings or old["provenance"]["checkpoint_sha256"] != ckpt_sha:
                            raise SystemExit(f"{out} was made with other settings or another checkpoint "
                                             f"({old.get('settings')}); use another --out-dir")
                        skipped += 1
                        print(f"    {reference}: already done")
                        continue
                    if state is None:
                        state = advance(ep.state0, key, jnp.int32(branch_t))
                    t0 = time.time()
                    fn = parts_fns.get((reference, horizon))
                    if fn is None:
                        fn = parts_fns[(reference, horizon)] = R.make_coalition_return_parts_fn(
                            env, actual, REFERENCES[reference], horizon, batch_mode=args.batch_mode)
                    raw, ignored = (np.asarray(x) for x in fn(state, keys, masks))
                    replay_ok = abs(float(raw[-1, 0]) - observed_span) < REPLAY_TOL
                    if not replay_ok:
                        failed += 1
                        print(f"    {reference}: REPLAY MISMATCH: all-actual key 0 returns {raw[-1, 0]:.2f}, observed span "
                              f"{observed_span:.2f}; nothing written")
                        continue
                    attribution = {mode: summarize_attribution(raw if mode == "raw" else raw + ignored) for mode in COST_MODES}
                    primary = primary_cost_mode(reference)
                    record_ = {
                        "schema": SCHEMA, "branch_id": branch_id, "reference": reference, "primary_cost_mode": primary,
                        "settings": settings,
                        "provenance": {
                            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "cc4lab_commit": git["commit"], "cc4lab_dirty": git["dirty"],
                            "jaxborg_commit": E.jaxborg_commit(), "backend": backend,
                            "checkpoint": str(ckpt), "checkpoint_sha256": ckpt_sha, "checkpoint_info": checkpoint_info(ckpt),
                            "batch_mode": args.batch_mode, "argv": sys.argv,
                        },
                        "episode": {"checkpoint_tag": tag, "seed": seed, "reset_key": f"PRNGKey({seed})",
                                    "episode_key": f"PRNGKey({seed})", "length": E.EPISODE_LENGTH,
                                    "observed_return": float(ep.steps["reward"].sum())},
                        "window": win._asdict() | {"subnet_name": SUBNET_NAMES[win.subnet]},
                        "branch": {"t": branch_t, "horizon": horizon, "span": list(span)},
                        "keys": {"how": f"key 0 = PRNGKey({seed}) (the episode's key); keys 1..K-1 = "
                                        f"jax.random.split(PRNGKey({FRESH_KEY_BASE + seed}), K - 1)",
                                 "data": np.asarray(keys).tolist()},
                        "coalitions": {"how": "row c holds agent i iff bit i of c is set; row 0 = all reference, "
                                              "row 31 = all actual; agents outside follow the reference"},
                        "values": {"raw": _r(raw), "ignored_restores": np.asarray(ignored).astype(int).tolist(),
                                   "how": "raw = team reward over the span as jaxborg reports it; "
                                          "busy_corrected = raw + ignored_restores"},
                        "attribution": attribution,
                        "replay": {"observed_span_return": observed_span, "all_actual_key0_raw": float(raw[-1, 0]),
                                   "matches": replay_ok},
                        "observed_rule_flags": rule_flags,
                        "judge_case": {"folder": str(Path("cases") / tag), "id": case_id},
                    }
                    out.write_text(json.dumps(record_))
                    done += 1
                    att = attribution[primary]
                    print(f"    {reference} ({primary}): Shapley mean {[round(x, 1) for x in att['shapley_mean']]}, "
                          f"realized {[round(x, 1) for x in att['shapley_realized']]}; "
                          f"efficiency err {att['efficiency_max_error']:.1e}; {time.time() - t0:.0f} s")
        if cases:
            write_cases(args.out_dir / "cases" / tag, cases, ckpt, args)

    if args.plan_only:
        print(f"\n[main] {n_branches} branches x {len(args.references)} references planned; judge cases written "
              f"under {args.out_dir / 'cases'}")
        return
    print(f"\n[main] {done} written, {skipped} already done, {failed} replay failures; {time.time() - started:.0f} s")
    write_summary(args.out_dir)
    if failed:
        raise SystemExit(f"{failed} (branch, reference) runs failed the replay check and have no file")


if __name__ == "__main__":
    main()
