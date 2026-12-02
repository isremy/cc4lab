"""Exact Shapley values on the windows the LLM judges read, in the judges' predictions format.

    uv run python scripts/shapley_on_cases.py results/judge/cases/trained_planted_w60_full --policy trained --model RUN
    uv run python scripts/shapley_on_cases.py CASES --policy trained --model RUN --reference L2 --keys 4 --max-cases 2

Per case: replay the episode to the start of the window (with the planted fault if there is one),
then run all 32 coalitions to the end of the window. Agents in the coalition act as in the case,
the others follow ``--reference``. Key 0 is the episode's own randomness, so the all-actual
coalition must return the case's ``window_reward``; if it does not, the case gets no result and
the script exits with an error. ``--keys K`` adds K-1 other random futures from the window start.

The blamed agent is the one with the lowest mean Shapley value. Only agent accuracy is scored
(``step`` is null). Output: ``results/judge/runs/<cases>__shapley_<reference>.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import env as E  # noqa: E402
from cc4lab import rollout as R  # noqa: E402
from cc4lab.attribution import coalition_masks  # noqa: E402
from cc4lab.attribution.shapley import shapley_values  # noqa: E402
from cc4lab.judge import planting as P  # noqa: E402
from cc4lab.judge.cases import case_hash, load_cases  # noqa: E402
from cc4lab.policies.rulebook import RUNGS, make_rulebook  # noqa: E402
from cc4lab.policies.trivial import always_sleep  # noqa: E402
from cc4lab.recording import MAX_BANNED  # noqa: E402
from make_judge_cases import get_policy, resolve_model  # noqa: E402

REFERENCES = {"sleep": always_sleep} | {name: make_rulebook(cfg) for name, cfg in RUNGS.items()}


def make_fns(env, actual, reference, horizon: int):
    """Jitted ``prefix(state0, key, overrides, banned, start) -> state`` and
    ``values(state, keys (K, 2), overrides, banned, masks (C, N_BLUE)) -> (C, K)`` window returns."""
    last = E.EPISODE_LENGTH - 1

    def step(st, key, overrides, banned, member, masks):
        t = st.state.time
        row = jnp.minimum(t, last)
        obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
        env_key, agent_keys = R.step_keys(key, t)
        action_ids = jnp.arange(masks.shape[-1])
        allowed = masks & ~(action_ids[None, None, :] == banned[row][:, :, None]).any(1)
        own = actual(agent_keys, obs, allowed)
        own = jnp.where(overrides[row] >= 0, overrides[row], own)
        actions = jnp.where(member, own, reference(agent_keys, obs, masks)).astype(jnp.int32)
        _, st, reward, _, _ = E.step(env, env_key, st, actions)
        return st, jnp.where(t <= last, reward, 0.0)

    everyone = jnp.ones(E.N_BLUE, dtype=bool)

    def prefix(state0, key, overrides, banned, start):
        masks = E.action_masks(env, state0)
        return jax.lax.while_loop(lambda st: st.state.time < start,
                                  lambda st: step(st, key, overrides, banned, everyone, masks)[0], state0)

    def values(state, keys, overrides, banned, coalitions):
        masks = E.action_masks(env, state)
        n_c, n_k = coalitions.shape[0], keys.shape[0]

        def value(ck):
            _, rewards = jax.lax.scan(lambda st, _: step(st, keys[ck[1]], overrides, banned, coalitions[ck[0]], masks),
                                      state, None, length=horizon)
            return rewards.sum()

        pairs = (jnp.repeat(jnp.arange(n_c), n_k), jnp.tile(jnp.arange(n_k), n_c))
        return jax.lax.map(value, pairs).reshape(n_c, n_k)

    return jax.jit(prefix), jax.jit(values)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of cases (from make_judge_cases.py or make_clean_twins.py)")
    ap.add_argument("--policy", default="L2", help="the policy the cases were made with")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--reference", default="L2", choices=REFERENCES, help="what an agent outside the coalition does (default L2)")
    ap.add_argument("--keys", type=int, default=4, help="K random futures, including the observed one (default 4)")
    ap.add_argument("--max-cases", type=int, help="use only the first N cases")
    ap.add_argument("--out", type=Path, help="predictions file (default: derived from cases and reference)")
    args = ap.parse_args()

    cases = [c for c in load_cases(args.cases) if "steps" in c][: args.max_cases]
    widths = {c["window"][1] - c["window"][0] for c in cases}
    if len(widths) != 1:
        raise SystemExit(f"cases must share one window width, found {sorted(widths)}")
    env = E.make_env()
    prefix, values = make_fns(env, get_policy(args.policy, args.model), REFERENCES[args.reference], widths.pop())
    coalitions = jnp.asarray(coalition_masks(E.N_BLUE))
    T = E.EPISODE_LENGTH
    out = args.out or Path("results/judge/runs") / f"{args.cases.name}__shapley_{args.reference}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    method = f"shapley_{args.reference}"
    settings = {"reference": args.reference, "keys": args.keys, "policy": args.policy}
    if args.policy == "trained":  # saved rows are tied to the checkpoint
        settings["checkpoint"] = hashlib.sha256(resolve_model(args.model).read_bytes()).hexdigest()[:16]
    hashes = {c["id"]: case_hash(c) for c in cases}
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            p = json.loads(line)
            if p["case_id"] in hashes and (p.get("case_hash") != hashes[p["case_id"]] or p.get("settings") != settings):
                raise SystemExit(f"{out} holds a result for {p['case_id']} from another version of the case or other "
                                 f"settings ({p.get('settings')}, now {settings}). Use another --out file.")
            done.add(p["case_id"])
    hits = n = failed = 0

    with out.open("a") as f:
        for case in cases:
            if case["id"] in done:
                continue
            if case["policy"] != args.policy:
                raise SystemExit(f"{case['id']} was made with policy {case['policy']!r}, not {args.policy!r}")
            t = case.get("truth")
            overrides = -np.ones((T, E.N_BLUE), dtype=np.int32)
            banned = -np.ones((T, E.N_BLUE, MAX_BANNED), dtype=np.int32)
            if t:
                fault = P.Fault(t["kind"], int(t["agent"][-1]), t["step"], tuple(t["actions"]), tuple(t.get("banned", ())), t.get("hold", 0))
                overrides, banned = fault.overrides(), fault.bans()
            key = jax.random.PRNGKey(case["seed"])
            _, state0 = E.reset(env, key)
            start = case["window"][0]
            state = prefix(state0, key, overrides, banned, jnp.int32(start))
            fresh = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(20_000 + case["seed"]), start), max(args.keys - 1, 0))
            keys = jnp.concatenate([key[None], fresh])[: args.keys]
            v = np.asarray(values(state, keys, overrides, banned, coalitions))  # (32, K)
            phi = np.asarray(shapley_values(v))  # (N_BLUE, K)
            mean = phi.mean(1)
            agent = f"blue_{int(mean.argmin())}"
            replay_ok = bool(abs(float(v[-1, 0]) - case["window_reward"]) < 1e-3)
            if not replay_ok:  # replay differs from the stored case
                failed += 1
                print(f"  {case['id']:<40} REPLAY MISMATCH: window return {float(v[-1, 0]):.1f}, case says "
                      f"{case['window_reward']:.1f}; nothing written")
                continue
            pred = {
                "case_id": case["id"], "method": method, "agent": agent, "step": None,
                "reason": f"lowest Shapley value ({mean.min():.1f}) against reference {args.reference}",
                "shapley_mean": mean.tolist(), "shapley_realized": phi[:, 0].tolist(), "keys": int(keys.shape[0]),
                "window_return": float(v[-1, 0]), "replay_matches_case": replay_ok,
                "calls": 0, "input_tokens": 0, "output_tokens": 0,
                "settings": settings, "case_hash": hashes[case["id"]], "window": case["window"],
                "truth": t and {k: t[k] for k in ("agent", "step", "kind")},
            }
            f.write(json.dumps(pred) + "\n")
            f.flush()
            if t:
                n += 1
                hits += agent == t["agent"]
            print(f"  {case['id']:<40} -> {agent}  phi {[round(float(x), 1) for x in mean]}"
                  + (f"   (truth {t['agent']})" if t else ""))
    if n:
        print(f"\n{method}: right agent {hits} of {n} ({100 * hits / n:.0f}%, chance 20%)")
    print(f"wrote {out}")
    if failed:
        raise SystemExit(f"{failed} case(s) failed the replay check and have no result")


if __name__ == "__main__":
    main()
