"""Run candidate-screened SCM/CED (and flat TCFE baseline) on judge case windows.

    uv run python scripts/ced_on_cases.py results/judge/cases/smoke_L2_w30_full --policy L2 --keys 4
    uv run python scripts/ced_on_cases.py CASES --policy trained --model RUN --keys 4 --stride 1

Per case: replays the episode through ``[0, stop)`` (with any planted fault's overrides/bans,
verifying exact ``window_reward`` parity), screens candidate single-action interventions at idle
agent-steps across the window using a single fixed-length jitted rollout, and runs full Level-1
(TCFE, tot-ASE, SSE, r-SSE) and Level-2a (ASE-SV) Counterfactual Effect Decomposition on the top
intervention over ``--keys`` shared random futures.

Writes two methods per case (``tcfe_flat`` and ``ced``) in the judge predictions JSONL format so
``scripts/compare_judge_runs.py`` can tabulate Shapley, flat TCFE, SCM/CED, and LLM judges side
by side. Output: ``results/judge/runs/<cases>__ced.jsonl``.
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
from jaxborg.actions.encoding import BLUE_SLEEP

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import actions as A  # noqa: E402
from cc4lab import ced as C  # noqa: E402
from cc4lab import env as E  # noqa: E402
from cc4lab import rollout as R  # noqa: E402
from cc4lab.attribution import coalition_masks  # noqa: E402
from cc4lab.judge import planting as P  # noqa: E402
from cc4lab.judge.cases import case_hash, load_cases  # noqa: E402
from cc4lab.policies.loaders import load_policy_logits  # noqa: E402
from cc4lab.recording import MAX_BANNED  # noqa: E402
from make_judge_cases import get_policy, resolve_model  # noqa: E402


def fault_tables(case: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(overrides (T, 5), banned (T, 5, MAX_BANNED))`` reproducing ``case``."""
    t_len = E.EPISODE_LENGTH
    t = case.get("truth")
    if not t:
        return (
            -np.ones((t_len, E.N_BLUE), dtype=np.int32),
            -np.ones((t_len, E.N_BLUE, MAX_BANNED), dtype=np.int32),
        )
    fault = P.Fault(
        t["kind"],
        int(t["agent"][-1]),
        int(t["step"]),
        tuple(int(x) for x in t["actions"]),
        tuple(int(x) for x in t.get("banned", ())),
        int(t.get("hold", 0)),
    )
    return fault.overrides(), fault.bans()


def _case_policy_step(policy, agent_keys, obs, masks, t_abs, overrides, banned):
    last = E.EPISODE_LENGTH - 1
    row = jnp.minimum(t_abs, last)
    action_ids = jnp.arange(masks.shape[-1])
    allowed = masks & ~(action_ids[None, None, :] == banned[row][:, :, None]).any(1)
    own = policy(agent_keys, obs, allowed)
    return jnp.where(overrides[row] >= 0, overrides[row], own).astype(jnp.int32)


def make_case_ced_fns(
    env,
    policy,
    window_width: int,
    *,
    busy_action_mode: str = "sleep_when_busy",
    batch_mode: str = "map",
):
    """Build reusable single-compile jitted primitives for CED over any case of width ``window_width``.

    Returns ``(trace_window_fn, scan_step_fn, ced_step_fn)``:
    - ``trace_window_fn(state0, key, overrides, banned, start) -> (states_w, obs_w, fac_act_w, busy_w, rew_w)``
      replays ``[0, start + window_width)`` and returns the stacked per-step states/obs/actions/busy/rewards
      for ``[start, start + window_width)``.
    - ``scan_step_fn(state_t, key, overrides, banned, stop_t, agent_id, cands (M,), fac_0) -> (y_fac, y_cf (M,), tcfe (M,))``
      screens ``M`` candidate actions at a single state ``state_t`` through ``stop_t`` using a single
      fixed-length ``window_width`` scan (zero XLA recompiles across steps).
    - ``ced_step_fn(state_t, keys (K, 2), overrides, banned, stop_t, agent_id, alt_action, fac_0) -> (y_fac, y_cf, y_sse, y_ase)``
      computes full Level-1 and Level-2a counterfactual outcomes over ``K`` CRN keys through ``stop_t``.
    """
    all_masks = jnp.asarray(coalition_masks(E.N_BLUE))  # (32, 5)
    n_c = all_masks.shape[0]
    last = E.EPISODE_LENGTH - 1

    def _rollout_one(state, masks, key, overrides, banned, stop_t, first_actions):
        def body(st, local_step):
            t = st.state.time
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = R.step_keys(key, t)
            pol_actions = _case_policy_step(policy, agent_keys, obs, masks, t, overrides, banned)
            actions = jnp.where(local_step == 0, first_actions, pol_actions)
            busy = st.state.blue_pending_ticks > 0
            _, next_st, reward, _, _ = E.step(env, env_key, st, actions)
            step_rew = jnp.where((t < stop_t) & (t <= last), reward, 0.0)
            return next_st, (step_rew, actions, busy)

        _, (rews, actions_seq, busy_seq) = jax.lax.scan(body, state, jnp.arange(window_width))
        return rews.sum(), actions_seq, busy_seq

    def _replay_one(state, key, stop_t, actions_seq, src_busy_seq):
        def body(st, inp):
            actions, src_busy = inp
            t = st.state.time
            env_key, _ = R.step_keys(key, t)
            busy_replay = st.state.blue_pending_ticks > 0
            if busy_action_mode == "sleep_when_busy":
                actions = jnp.where(src_busy & (~busy_replay), jnp.int32(BLUE_SLEEP), actions)
            _, next_st, reward, _, _ = E.step(env, env_key, st, actions)
            step_rew = jnp.where((t < stop_t) & (t <= last), reward, 0.0)
            return next_st, step_rew

        _, rews = jax.lax.scan(body, state, (actions_seq, src_busy_seq))
        return rews.sum()

    @jax.jit
    def advance_fn(state0, key, overrides, banned, target_t):
        masks = E.action_masks(env, state0)

        def advance_step(st):
            t = st.state.time
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = R.step_keys(key, t)
            actions = _case_policy_step(policy, agent_keys, obs, masks, t, overrides, banned)
            _, next_st, _, _, _ = E.step(env, env_key, st, actions)
            return next_st

        return jax.lax.while_loop(lambda st: st.state.time < target_t, advance_step, state0)

    @jax.jit
    def step_one_fn(st, masks, key, overrides, banned):
        t = st.state.time
        obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
        env_key, agent_keys = R.step_keys(key, t)
        actions = _case_policy_step(policy, agent_keys, obs, masks, t, overrides, banned)
        busy = st.state.blue_pending_ticks > 0
        _, next_st, reward, _, _ = E.step(env, env_key, st, actions)
        step_rew = jnp.where(t <= last, reward, 0.0)
        return next_st, obs, actions, busy, step_rew

    def trace_window_fn(state0, key, overrides, banned, start):
        masks = E.action_masks(env, state0)
        st = advance_fn(state0, key, overrides, banned, start)
        states_w, obs_w, act_w, busy_w, rew_w = [], [], [], [], []
        for _ in range(window_width):
            states_w.append(st)
            st, obs, act, busy, rew = step_one_fn(st, masks, key, overrides, banned)
            obs_w.append(obs)
            act_w.append(act)
            busy_w.append(busy)
            rew_w.append(float(rew))
        return states_w, obs_w, act_w, busy_w, np.asarray(rew_w, dtype=np.float64)

    @jax.jit
    def rollout_batch(state, keys, overrides, banned, stop_t, first_actions_batch):
        masks = E.action_masks(env, state)
        if batch_mode == "vmap":
            return jax.vmap(lambda k, fa: _rollout_one(state, masks, k, overrides, banned, stop_t, fa))(
                keys, first_actions_batch
            )
        return jax.lax.map(
            lambda inp: _rollout_one(state, masks, inp[0], overrides, banned, stop_t, inp[1]),
            (keys, first_actions_batch),
        )

    @jax.jit
    def replay_batch(state, keys, stop_t, actions_batch, src_busy_batch):
        if batch_mode == "vmap":
            return jax.vmap(lambda k, a, b: _replay_one(state, k, stop_t, a, b))(keys, actions_batch, src_busy_batch)
        return jax.lax.map(
            lambda inp: _replay_one(state, inp[0], stop_t, inp[1], inp[2]),
            (keys, actions_batch, src_busy_batch),
        )

    def scan_step_fn(state_t, key, overrides, banned, stop_t, agent_id, candidates, fac_0):
        candidates = jnp.asarray(candidates, dtype=jnp.int32)
        m = candidates.shape[0]
        cf_first = jnp.broadcast_to(fac_0[None, :], (m, E.N_BLUE)).at[:, agent_id].set(candidates)
        first_all = jnp.concatenate([fac_0[None, :], cf_first], axis=0)
        keys_all = jnp.broadcast_to(key[None, :], (m + 1, 2))
        y_all, _, _ = rollout_batch(state_t, keys_all, overrides, banned, stop_t, first_all)
        y_fac = y_all[0]
        y_cf = y_all[1:]
        return y_fac, y_cf, y_cf - y_fac

    def ced_step_fn(state_t, keys, overrides, banned, stop_t, agent_id, alt_action, fac_0):
        keys = jnp.asarray(keys)
        k_n = keys.shape[0]
        cf_0 = fac_0.at[agent_id].set(alt_action)
        keys_2k = jnp.concatenate([keys, keys], axis=0)
        first_2k = jnp.concatenate(
            [jnp.broadcast_to(fac_0[None, :], (k_n, E.N_BLUE)), jnp.broadcast_to(cf_0[None, :], (k_n, E.N_BLUE))],
            axis=0,
        )
        y_2k, act_2k, busy_2k = rollout_batch(state_t, keys_2k, overrides, banned, stop_t, first_2k)
        y_fac, y_cf = y_2k[:k_n], y_2k[k_n:]
        a_fac, a_cf = act_2k[:k_n], act_2k[k_n:]
        b_fac, b_cf = busy_2k[:k_n], busy_2k[k_n:]

        sse_act = a_fac.at[:, 0, :].set(cf_0)
        sse_busy = b_fac.at[:, 0, :].set(False)
        mask_b = all_masks[:, None, None, :]
        ase_act = jnp.where(mask_b, a_cf[None, ...], a_fac[None, ...]).at[:, :, 0, :].set(fac_0)
        ase_busy = jnp.where(mask_b, b_cf[None, ...], False).at[:, :, 0, :].set(False)

        all_act = jnp.concatenate([sse_act, ase_act.reshape(n_c * k_n, window_width, E.N_BLUE)], axis=0)
        all_busy = jnp.concatenate([sse_busy, ase_busy.reshape(n_c * k_n, window_width, E.N_BLUE)], axis=0)
        all_keys = jnp.tile(keys, (n_c + 1, 1))
        y_rep = replay_batch(state_t, all_keys, stop_t, all_act, all_busy)
        return y_fac, y_cf, y_rep[:k_n], y_rep[k_n:].reshape(n_c, k_n)

    return trace_window_fn, scan_step_fn, ced_step_fn


def slice_pytree(tree, idx: int):
    """Extract step ``idx`` from a list of per-step states or a stacked JAX PyTree."""
    if isinstance(tree, list):
        return tree[idx]
    return jax.tree_util.tree_map(lambda x: x[idx], tree)


def screen_window_candidates(
    states_w,
    obs_w,
    act_w,
    busy_w,
    masks,
    key,
    overrides,
    banned,
    start: int,
    stop: int,
    scan_step_fn,
    *,
    logits_fn=None,
    top_k: int = 3,
    max_cands: int = 8,
    stride: int = 1,
) -> tuple[list[dict], int]:
    """Screen idle ``(agent, step, alt_action)`` candidates across ``[start, stop)`` on key 0."""
    records: list[dict] = []
    sim_steps = 0
    width = stop - start
    busy_np = np.asarray(busy_w, dtype=bool)
    act_np = np.asarray(act_w, dtype=np.int32)
    stop_arr = jnp.int32(stop)

    for offset in range(0, width, max(1, stride)):
        t_abs = start + offset
        st_t = slice_pytree(states_w, offset)
        obs_t = obs_w[offset]
        fac_0 = act_w[offset]
        rem = stop - t_abs

        for agent_id in range(E.N_BLUE):
            if busy_np[offset, agent_id]:
                continue
            fac_act = int(act_np[offset, agent_id])
            cands = A.candidate_actions(
                obs_t,
                masks,
                st_t,
                agent_id,
                fac_act,
                logits_fn=logits_fn,
                top_k=top_k,
                max_compromised_hosts=2,
            )[:max_cands]
            if not cands:
                continue
            n_real = len(cands)
            padded = cands + [fac_act] * (max_cands - n_real)
            y_fac, _, tcfes = scan_step_fn(
                st_t, key, overrides, banned, stop_arr, jnp.int32(agent_id), jnp.asarray(padded, dtype=jnp.int32), fac_0
            )
            sim_steps += (max_cands + 1) * rem
            y_fac_f = float(y_fac)
            tcfes_np = np.asarray(tcfes[:n_real], dtype=np.float64)
            fac_label = A.describe_blue_action(fac_act, agent_id, st_t.const)
            for alt_act, tcfe_val in zip(cands, tcfes_np):
                records.append(
                    {
                        "offset": offset,
                        "step": int(t_abs),
                        "agent_id": int(agent_id),
                        "agent": f"blue_{agent_id}",
                        "fac_action": fac_act,
                        "fac_label": fac_label,
                        "alt_action": int(alt_act),
                        "alt_label": A.describe_blue_action(alt_act, agent_id, st_t.const),
                        "alt_type": A.action_type_name(alt_act, agent_id, st_t.const),
                        "y_fac": y_fac_f,
                        "tcfe_realized": float(tcfe_val),
                    }
                )
    return records, sim_steps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of cases (from make_judge_cases.py or make_clean_twins.py)")
    ap.add_argument("--policy", default="L2", help="the policy the cases were made with (default L2)")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--keys", type=int, default=4, help="K CRN futures for final CED decomposition (default 4)")
    ap.add_argument("--stride", type=int, default=1, help="screen every Nth step in the window (default 1)")
    ap.add_argument("--top-k", type=int, default=3, help="top-k policy logits per candidate set (default 3)")
    ap.add_argument("--max-cands", type=int, default=8, help="max candidate actions per idle agent-step (default 8)")
    ap.add_argument("--min-tcfe", type=float, default=0.0, help="abstain if max realized TCFE <= this threshold (default 0)")
    ap.add_argument("--busy-action-mode", default="sleep_when_busy", choices=C.BUSY_ACTION_MODES)
    ap.add_argument("--batch-mode", default="map", choices=C.BATCH_MODES)
    ap.add_argument("--max-cases", type=int, help="use only the first N cases")
    ap.add_argument("--out", type=Path, help="output JSONL path (default: results/judge/runs/<cases>__ced.jsonl)")
    args = ap.parse_args()

    cases = [c for c in load_cases(args.cases) if "steps" in c][: args.max_cases]
    widths = {c["window"][1] - c["window"][0] for c in cases}
    if len(widths) != 1:
        raise SystemExit(f"cases must share one window width, found {sorted(widths)}")
    width = widths.pop()

    E.describe_backend()
    env = E.make_env()
    policy = get_policy(args.policy, args.model)
    logits_fn = load_policy_logits(resolve_model(args.model)) if args.policy == "trained" else None
    trace_fn, scan_fn, ced_fn = make_case_ced_fns(
        env, policy, width, busy_action_mode=args.busy_action_mode, batch_mode=args.batch_mode
    )

    out = args.out or Path("results/judge/runs") / f"{args.cases.name}__ced.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        "policy": args.policy,
        "keys": args.keys,
        "stride": args.stride,
        "top_k": args.top_k,
        "max_cands": args.max_cands,
        "min_tcfe": args.min_tcfe,
        "busy_action_mode": args.busy_action_mode,
    }
    if args.policy == "trained":
        settings["checkpoint"] = hashlib.sha256(resolve_model(args.model).read_bytes()).hexdigest()[:16]

    hashes = {c["id"]: case_hash(c) for c in cases}
    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            p = json.loads(line)
            if p["case_id"] in hashes and (p.get("case_hash") != hashes[p["case_id"]] or p.get("settings") != settings):
                raise SystemExit(
                    f"{out} holds a result for {p['case_id']} from another case version or settings. Use another --out."
                )
            done.add((p["case_id"], p["method"]))

    failed = 0
    with out.open("a") as f:
        for case in cases:
            if (case["id"], "tcfe_flat") in done and (case["id"], "ced") in done:
                continue
            if case["policy"] != args.policy:
                raise SystemExit(f"{case['id']} was made with policy {case['policy']!r}, not {args.policy!r}")

            overrides, banned = fault_tables(case)
            key = jax.random.PRNGKey(case["seed"])
            _, state0 = E.reset(env, key)
            start, stop = case["window"]
            states_w, obs_w, act_w, busy_w, rew_w = trace_fn(state0, key, overrides, banned, jnp.int32(start))
            win_return = float(np.asarray(rew_w).sum())
            if abs(win_return - case["window_reward"]) >= 1e-3:
                failed += 1
                print(
                    f"  {case['id']:<40} REPLAY MISMATCH: window return {win_return:.1f}, "
                    f"case says {case['window_reward']:.1f}; nothing written"
                )
                continue

            masks = E.action_masks(env, state0)
            records, sim_screen = screen_window_candidates(
                states_w,
                obs_w,
                act_w,
                busy_w,
                masks,
                key,
                overrides,
                banned,
                start,
                stop,
                scan_fn,
                logits_fn=logits_fn,
                top_k=args.top_k,
                max_cands=args.max_cands,
                stride=args.stride,
            )

            best = max(records, key=lambda r: r["tcfe_realized"]) if records else None
            abstained = best is None or best["tcfe_realized"] <= args.min_tcfe
            t = case.get("truth")
            truth_meta = t and {k: t[k] for k in ("agent", "step", "kind")}

            if abstained:
                base = {
                    "case_id": case["id"],
                    "agent": None,
                    "step": None,
                    "alt_action": None,
                    "reason": f"max realized TCFE <= {args.min_tcfe}",
                    "n_candidates_screened": len(records),
                    "sim_steps_screen": sim_screen,
                    "window_return": win_return,
                    "replay_matches_case": True,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "settings": settings,
                    "case_hash": hashes[case["id"]],
                    "window": case["window"],
                    "truth": truth_meta,
                }
                for method_name in ("tcfe_flat", "ced"):
                    if (case["id"], method_name) not in done:
                        f.write(json.dumps(base | {"method": method_name}) + "\n")
                f.flush()
                print(f"  {case['id']:<40} -> abstain (max TCFE <= {args.min_tcfe})")
                continue

            # Run full Level-1 + Level-2a CED over K CRN keys on the top intervention.
            st_best = slice_pytree(states_w, best["offset"])
            fac_0 = act_w[best["offset"]]
            fresh = jax.random.split(
                jax.random.fold_in(jax.random.PRNGKey(30_000 + case["seed"]), best["step"]),
                max(args.keys - 1, 0),
            )
            keys = jnp.concatenate([key[None], fresh])[: args.keys]
            y_fac, y_cf, y_sse, y_ase = ced_fn(
                st_best,
                keys,
                overrides,
                banned,
                jnp.int32(stop),
                jnp.int32(best["agent_id"]),
                jnp.int32(best["alt_action"]),
                fac_0,
            )
            res = C.summarize_ced(y_fac, y_cf, y_sse, y_ase)
            sim_ced = 35 * int(keys.shape[0]) * (stop - best["step"])
            tot_ase_m = float(res.tot_ase.mean())
            r_sse_m = float(res.r_sse.mean())
            pathway = "state" if abs(r_sse_m) >= abs(tot_ase_m) else "agent"
            ase_sv_m = res.ase_sv.mean(axis=1)
            top_down_idx = int(np.argmax(np.abs(ase_sv_m)))
            top_down = f"blue_{top_down_idx}" if float(np.abs(ase_sv_m[top_down_idx])) > 1e-6 else None

            common = {
                "case_id": case["id"],
                "agent": best["agent"],
                "step": best["step"],
                "fac_action": best["fac_label"],
                "alt_action": best["alt_label"],
                "alt_type": best["alt_type"],
                "tcfe_realized": best["tcfe_realized"],
                "n_candidates_screened": len(records),
                "sim_steps_screen": sim_screen,
                "window_return": win_return,
                "replay_matches_case": True,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "settings": settings,
                "case_hash": hashes[case["id"]],
                "window": case["window"],
                "truth": truth_meta,
            }
            if (case["id"], "tcfe_flat") not in done:
                flat_pred = common | {
                    "method": "tcfe_flat",
                    "reason": (
                        f"max TCFE={best['tcfe_realized']:+.1f} via {best['fac_label']} -> {best['alt_label']}"
                    ),
                }
                f.write(json.dumps(flat_pred) + "\n")

            if (case["id"], "ced") not in done:
                ced_pred = common | {
                    "method": "ced",
                    "keys": int(keys.shape[0]),
                    "tcfe_mean": float(res.tcfe.mean()),
                    "tot_ase_mean": tot_ase_m,
                    "sse_mean": float(res.sse.mean()),
                    "r_sse_mean": r_sse_m,
                    "ase_sv_mean": ase_sv_m.tolist(),
                    "dominant_pathway": pathway,
                    "top_downstream_agent": top_down,
                    "thm33_max_error": res.thm33_max_error,
                    "thm53_max_error": res.thm53_max_error,
                    "sim_steps_total": sim_screen + sim_ced,
                    "reason": (
                        f"TCFE={float(res.tcfe.mean()):+.1f} (tot-ASE={tot_ase_m:+.1f}, r-SSE={r_sse_m:+.1f}, "
                        f"pathway={pathway}) via {best['fac_label']} -> {best['alt_label']}"
                    ),
                }
                f.write(json.dumps(ced_pred) + "\n")
            f.flush()
            print(
                f"  {case['id']:<40} -> {best['agent']} @ {best['step']} "
                f"TCFE={best['tcfe_realized']:+.1f} (exp {float(res.tcfe.mean()):+.1f}, {pathway})"
                + (f"   (truth {t['agent']} @ {t['step']})" if t else "")
            )

    print(f"wrote {out}")
    if failed:
        raise SystemExit(f"{failed} case(s) failed the replay check and have no result")


if __name__ == "__main__":
    main()
