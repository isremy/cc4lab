"""Empirically evaluate Triantafyllou et al. (ICML 2025) Counterfactual Effect Decomposition in CC4.

Runs four experiments on the trained IPPO checkpoint in jaxborg:
  1. scan      -- Screen single-agent action interventions around worst failure windows (total & ria).
  2. decompose -- Full Level-1 (TCFE, tot-ASE, SSE, r-SSE) & Level-2a (ASE-SV) decomposition
                  on top high-|TCFE| interventions, comparing realized vs. expected keys and
                  busy_action_mode ('sleep_when_busy' vs. 'raw').
  3. icc       -- Level-2b temporal r-SSE-ICC (Algorithm 1) over time blocks on top |r-SSE| cases,
                  comparing peak ICC blocks against the actual failure window and reporting Gini.
  4. compare   -- Side-by-side comparison of action-level CED vs. cc4lab's existing policy-level
                  coalition Shapley (attribute_branch) on the same failure windows.

Usage:
    MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/eval_ced.py --exp all
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxborg.actions.encoding import BLUE_RESTORE_END, BLUE_RESTORE_START, BLUE_SLEEP
from jaxborg.constants import SUBNET_NAMES

from cc4lab import actions as A
from cc4lab import ced as C
from cc4lab import env as E
from cc4lab import rollout as R
from cc4lab.attribution import coalition_masks
from cc4lab.attribution.shapley import shapley_values
from cc4lab.failures import find_windows, observed_profile, plan
from cc4lab.policies.loaders import checkpoint_info, load_policy, load_policy_logits
from cc4lab.policies.rulebook import firewall_rulebook
from cc4lab.policies.trivial import always_sleep

DEFAULT_MODEL = Path.home() / "cc4lab-exp/ippo_jax/default_seed42/model_default_seed42.safetensors"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "ced"


def _se(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = x.shape[axis]
    if n <= 1:
        return np.full(x.shape[:axis] + x.shape[axis + 1 :], np.nan)
    return x.std(axis=axis, ddof=1) / np.sqrt(n)


def _make_advance_fn(env, policy):
    """Single jitted advance function using ``fori_loop`` so any ``branch_t`` shares one compile."""

    @jax.jit
    def advance(s0, obs_key, branch_t):
        masks = E.action_masks(env, s0)

        def body(_, st):
            obs = jnp.stack([env.get_obs(st)[a] for a in E.BLUE_AGENTS])
            env_key, agent_keys = R.step_keys(obs_key, st.state.time)
            actions = policy(agent_keys, obs, masks)
            _, next_st, _, _, _ = E.step(env, env_key, st, actions)
            return next_st

        return jax.lax.fori_loop(0, branch_t, body, s0)

    return advance


def _advance_to(env, policy, advance_fn, s0, obs_key, branch_t: int):
    """Advance observed episode to ``branch_t`` and return ``(state_t, obs_t, masks, fac_0)``."""
    s_t = advance_fn(s0, obs_key, jnp.int32(branch_t))
    obs_t = jnp.stack([env.get_obs(s_t)[a] for a in E.BLUE_AGENTS])
    masks = E.action_masks(env, s_t)
    _, agent_keys = R.step_keys(obs_key, s_t.state.time)
    fac_0 = policy(agent_keys, obs_t, masks)
    return s_t, obs_t, masks, fac_0


def run_scan(env, policy, logits_fn, advance_fn, args, horizon: int) -> dict:
    """Experiment 1: Scan single-action interventions around worst failure windows."""
    print(f"\n=== Experiment 1: Action-Intervention Scan (seeds={args.seeds}, H={horizon}) ===")
    t0 = time.perf_counter()
    profile_fn = jax.jit(lambda s, k: observed_profile(env, policy, s, k, E.EPISODE_LENGTH))
    scan_fn = C.make_tcfe_scan_fn(env, policy, horizon, outcome_mode=args.outcome, cost_mode=args.cost_mode)
    max_cands = 12  # Pad candidate batches to a single static shape to avoid XLA recompiles.

    all_records: list[dict] = []
    window_summaries: list[dict] = []
    busy_count = 0
    idle_count = 0

    for seed in args.seeds:
        _, s0 = E.reset(env, jax.random.PRNGKey(seed))
        obs_key = jax.random.PRNGKey(10_000 + seed)
        profile = np.asarray(profile_fn(s0, obs_key))

        seen_branch_steps: set[int] = set()
        for term in ("total", "ria"):
            win = find_windows(profile, args.window, n=1, term=term)[0]
            b_start, _ = plan(win, args.lookback, args.tail, E.EPISODE_LENGTH)
            b_start = min(b_start, E.EPISODE_LENGTH - horizon)
            win_info = {
                "seed": seed,
                "term": term,
                "win_start": win.start,
                "win_end": win.end,
                "win_reward": win.reward,
                "dominant_subnet": SUBNET_NAMES[win.subnet],
                "dominant_term": win.term,
                "branch_t": b_start,
            }
            window_summaries.append(win_info)

            offsets = [b_start, min(win.start, E.EPISODE_LENGTH - horizon)]
            for bt in offsets:
                if bt in seen_branch_steps:
                    continue
                seen_branch_steps.add(bt)
                s_t, obs_t, masks, fac_0 = _advance_to(env, policy, advance_fn, s0, obs_key, bt)
                pending = np.asarray(s_t.state.blue_pending_ticks)

                for agent_id in range(E.N_BLUE):
                    if pending[agent_id] > 0:
                        busy_count += 1
                        continue
                    idle_count += 1
                    fac_act = int(fac_0[agent_id])
                    cands = A.candidate_actions(
                        obs_t,
                        masks,
                        s_t,
                        agent_id,
                        fac_act,
                        logits_fn=logits_fn,
                        top_k=args.top_k,
                        max_compromised_hosts=2,
                    )[:max_cands]
                    if not cands:
                        continue
                    n_real = len(cands)
                    padded = cands + [fac_act] * (max_cands - n_real)
                    y_fac, y_cf, tcfes = scan_fn(
                        s_t, obs_key, jnp.int32(agent_id), jnp.asarray(padded, dtype=jnp.int32), fac_0
                    )
                    y_fac_f = float(y_fac)
                    tcfes_np = np.asarray(tcfes[:n_real], dtype=np.float64)
                    fac_label = A.describe_blue_action(fac_act, agent_id, s_t.const)
                    fac_type = A.action_type_name(fac_act, agent_id, s_t.const)

                    for alt_act, tcfe_val in zip(cands, tcfes_np):
                        alt_label = A.describe_blue_action(alt_act, agent_id, s_t.const)
                        alt_type = A.action_type_name(alt_act, agent_id, s_t.const)
                        all_records.append(
                            {
                                "seed": seed,
                                "window_term": term,
                                "win_start": win.start,
                                "win_end": win.end,
                                "dominant_subnet": SUBNET_NAMES[win.subnet],
                                "branch_t": bt,
                                "agent_id": agent_id,
                                "fac_action": fac_act,
                                "fac_label": fac_label,
                                "fac_type": fac_type,
                                "alt_action": int(alt_act),
                                "alt_label": alt_label,
                                "alt_type": alt_type,
                                "y_fac": y_fac_f,
                                "tcfe_realized": float(tcfe_val),
                                "abs_tcfe": float(abs(tcfe_val)),
                            }
                        )

    abs_vals = np.array([r["abs_tcfe"] for r in all_records], dtype=np.float64)
    signed_vals = np.array([r["tcfe_realized"] for r in all_records], dtype=np.float64)
    summary = {
        "n_interventions": len(all_records),
        "idle_agent_steps": idle_count,
        "busy_agent_steps": busy_count,
        "busy_fraction": busy_count / max(busy_count + idle_count, 1),
        "frac_nonzero": float((abs_vals > 1e-6).mean()) if abs_vals.size else 0.0,
        "frac_abs_ge_10": float((abs_vals >= 10.0).mean()) if abs_vals.size else 0.0,
        "frac_abs_ge_50": float((abs_vals >= 50.0).mean()) if abs_vals.size else 0.0,
        "frac_abs_ge_100": float((abs_vals >= 100.0).mean()) if abs_vals.size else 0.0,
        "frac_positive_ge_50": float((signed_vals >= 50.0).mean()) if signed_vals.size else 0.0,
        "frac_negative_le_m50": float((signed_vals <= -50.0).mean()) if signed_vals.size else 0.0,
        "median_abs_tcfe": float(np.median(abs_vals)) if abs_vals.size else 0.0,
        "p75_abs_tcfe": float(np.percentile(abs_vals, 75)) if abs_vals.size else 0.0,
        "p90_abs_tcfe": float(np.percentile(abs_vals, 90)) if abs_vals.size else 0.0,
        "max_abs_tcfe": float(abs_vals.max()) if abs_vals.size else 0.0,
        "elapsed_s": time.perf_counter() - t0,
    }

    # Breakdown by agent and by alternative action type.
    by_agent = {}
    for i in range(E.N_BLUE):
        vals_i = np.array([r["abs_tcfe"] for r in all_records if r["agent_id"] == i], dtype=np.float64)
        by_agent[f"blue_{i}"] = {
            "count": int(vals_i.size),
            "median_abs_tcfe": float(np.median(vals_i)) if vals_i.size else 0.0,
            "p90_abs_tcfe": float(np.percentile(vals_i, 90)) if vals_i.size else 0.0,
            "max_abs_tcfe": float(vals_i.max()) if vals_i.size else 0.0,
        }

    by_alt_type = {}
    for atype in sorted({r["alt_type"] for r in all_records}):
        vals_t = np.array([r["tcfe_realized"] for r in all_records if r["alt_type"] == atype], dtype=np.float64)
        by_alt_type[atype] = {
            "count": int(vals_t.size),
            "mean_tcfe": float(vals_t.mean()),
            "median_abs_tcfe": float(np.median(np.abs(vals_t))),
            "max_abs_tcfe": float(np.max(np.abs(vals_t))),
        }

    top_all = sorted(all_records, key=lambda r: r["abs_tcfe"], reverse=True)
    print(
        f"Scanned {summary['n_interventions']} interventions across {idle_count} idle / {busy_count} busy agent-steps "
        f"({summary['busy_fraction']*100:.1f}% busy) in {summary['elapsed_s']:.1f}s"
    )
    print(
        f"|TCFE| quantiles: median={summary['median_abs_tcfe']:.1f}, p75={summary['p75_abs_tcfe']:.1f}, "
        f"p90={summary['p90_abs_tcfe']:.1f}, max={summary['max_abs_tcfe']:.1f}; "
        f"|TCFE|>=50: {summary['frac_abs_ge_50']*100:.1f}%, TCFE>=+50: {summary['frac_positive_ge_50']*100:.1f}%"
    )
    print("\nTop 10 single-action interventions by |TCFE| (realized key 0):")
    for r in top_all[:10]:
        print(
            f"  seed={r['seed']} t={r['branch_t']:3d} blue_{r['agent_id']} "
            f"{r['fac_label']} -> {r['alt_label']} | TCFE={r['tcfe_realized']:+7.1f} (y_fac={r['y_fac']:.1f})"
        )

    return {
        "horizon": horizon,
        "summary": summary,
        "windows": window_summaries,
        "by_agent": by_agent,
        "by_alt_type": by_alt_type,
        "top_records": top_all[:30],
        "all_records": all_records,
    }


def _select_cases_for_decomposition(scan_data: dict, max_cases: int = 6) -> list[dict]:
    """Select diverse high-|TCFE| cases (positive, negative, Restore->Sleep, distinct seeds/agents)."""
    records = scan_data["all_records"]
    chosen: list[dict] = []
    used_keys: set[tuple[int, int, int]] = set()

    def try_add(rec: dict, tag: str) -> bool:
        key = (rec["seed"], rec["branch_t"], rec["agent_id"])
        if key in used_keys:
            return False
        used_keys.add(key)
        chosen.append({**rec, "selection_tag": tag})
        return True

    # 1. Top positive (failure-improving) interventions
    for rec in sorted(records, key=lambda r: r["tcfe_realized"], reverse=True):
        if rec["tcfe_realized"] <= 0:
            break
        if try_add(rec, "top_positive") and sum(c["selection_tag"] == "top_positive" for c in chosen) >= 2:
            break

    # 2. Top negative (failure-worsening / planted-negligence-like) interventions
    for rec in sorted(records, key=lambda r: r["tcfe_realized"]):
        if rec["tcfe_realized"] >= 0:
            break
        if try_add(rec, "top_negative") and sum(c["selection_tag"] == "top_negative" for c in chosen) >= 2:
            break

    # 3. Restore -> Sleep (or Sleep -> Restore) case on agent 0 or 4 (or any agent) to audit multi-tick durations
    for rec in sorted(records, key=lambda r: r["abs_tcfe"], reverse=True):
        is_restore_pair = (rec["fac_type"] == "Restore" and rec["alt_type"] == "Sleep") or (
            rec["fac_type"] == "Sleep" and rec["alt_type"] == "Restore"
        )
        if is_restore_pair and try_add(rec, "restore_duration_audit"):
            break

    # 4. Fill remaining slots with highest |TCFE| distinct (seed, t, agent)
    for rec in sorted(records, key=lambda r: r["abs_tcfe"], reverse=True):
        if len(chosen) >= max_cases:
            break
        try_add(rec, "top_abs")

    return chosen


def run_decompose(env, policy, advance_fn, scan_data: dict, args, horizon: int) -> dict:
    """Experiment 2: Full Level-1 and Level-2a decomposition + busy-tick audit."""
    print(f"\n=== Experiment 2: Bi-Level Decomposition (K={args.keys}, H={horizon}) ===")
    t0 = time.perf_counter()
    cases = _select_cases_for_decomposition(scan_data, max_cases=args.n_cases)
    ced_san = C.make_ced_fn(
        env, policy, horizon, outcome_mode=args.outcome, cost_mode=args.cost_mode, busy_action_mode="sleep_when_busy"
    )
    ced_raw = C.make_ced_fn(
        env, policy, horizon, outcome_mode=args.outcome, cost_mode=args.cost_mode, busy_action_mode="raw"
    )

    decomposed: list[dict] = []
    for idx, case in enumerate(cases):
        seed, bt, aid, alt = case["seed"], case["branch_t"], case["agent_id"], case["alt_action"]
        _, s0 = E.reset(env, jax.random.PRNGKey(seed))
        obs_key = jax.random.PRNGKey(10_000 + seed)
        s_t, _, _, fac_0 = _advance_to(env, policy, advance_fn, s0, obs_key, bt)

        fresh = jax.random.split(jax.random.PRNGKey(30_000 + seed * 100 + idx), max(args.keys - 1, 0))
        keys = jnp.concatenate([obs_key[None], fresh])[: args.keys]

        res_san = C.summarize_ced(*ced_san(s_t, keys, jnp.int32(aid), jnp.int32(alt), fac_0))
        res_raw = C.summarize_ced(*ced_raw(s_t, keys, jnp.int32(aid), jnp.int32(alt), fac_0))

        def pack(res: C.CEDResult) -> dict:
            ase_sv_mean = res.ase_sv.mean(axis=1)
            ase_sv_se = _se(res.ase_sv, axis=1)
            self_real = float(res.ase_sv[aid, 0])
            other_real = float(res.ase_sv[:, 0].sum() - self_real)
            self_exp = float(ase_sv_mean[aid])
            other_exp = float(ase_sv_mean.sum() - self_exp)
            return {
                "realized": {
                    "y_fac": float(res.y_fac[0]),
                    "y_cf": float(res.y_cf[0]),
                    "tcfe": float(res.tcfe[0]),
                    "tot_ase": float(res.tot_ase[0]),
                    "sse": float(res.sse[0]),
                    "r_sse": float(res.r_sse[0]),
                    "neg_r_sse": float(-res.r_sse[0]),
                    "non_additivity": float(res.non_additivity[0]),
                    "ase_sv": res.ase_sv[:, 0].tolist(),
                    "self_ase_sv": self_real,
                    "other_agents_ase_sv": other_real,
                },
                "expected": {
                    "tcfe_mean": float(res.tcfe.mean()),
                    "tcfe_se": float(_se(res.tcfe)),
                    "tot_ase_mean": float(res.tot_ase.mean()),
                    "tot_ase_se": float(_se(res.tot_ase)),
                    "sse_mean": float(res.sse.mean()),
                    "sse_se": float(_se(res.sse)),
                    "r_sse_mean": float(res.r_sse.mean()),
                    "r_sse_se": float(_se(res.r_sse)),
                    "neg_r_sse_mean": float(-res.r_sse.mean()),
                    "non_additivity_mean": float(res.non_additivity.mean()),
                    "ase_sv_mean": ase_sv_mean.tolist(),
                    "ase_sv_se": ase_sv_se.tolist(),
                    "self_ase_sv_mean": self_exp,
                    "other_agents_ase_sv_mean": other_exp,
                },
                "checks": {
                    "thm33_max_error": res.thm33_max_error,
                    "thm53_max_error": res.thm53_max_error,
                    "empty_replay_max_error": res.empty_replay_max_error,
                },
            }

        san_p = pack(res_san)
        raw_p = pack(res_raw)
        busy_diff = {
            "tot_ase_realized_diff": raw_p["realized"]["tot_ase"] - san_p["realized"]["tot_ase"],
            "tot_ase_expected_diff": raw_p["expected"]["tot_ase_mean"] - san_p["expected"]["tot_ase_mean"],
            "self_sv_expected_diff": raw_p["expected"]["self_ase_sv_mean"] - san_p["expected"]["self_ase_sv_mean"],
        }
        entry = {
            "case": case,
            "sleep_when_busy": san_p,
            "raw_busy": raw_p,
            "busy_mode_diff": busy_diff,
        }
        decomposed.append(entry)

        r = san_p["realized"]
        e = san_p["expected"]
        print(
            f"\n[{idx}] ({case['selection_tag']}) seed={seed} t={bt} blue_{aid}: "
            f"{case['fac_label']} -> {case['alt_label']}"
        )
        print(
            f"  Realized (key 0): TCFE={r['tcfe']:+7.1f} = tot-ASE({r['tot_ase']:+7.1f}) + (-r-SSE)({r['neg_r_sse']:+7.1f}) "
            f"| SSE={r['sse']:+7.1f}, non_add={r['non_additivity']:+6.1f}"
        )
        print(
            f"    ASE-SV realized: {[round(v, 1) for v in r['ase_sv']]} "
            f"(self={r['self_ase_sv']:+.1f}, others={r['other_agents_ase_sv']:+.1f})"
        )
        print(
            f"  Expected (K={args.keys}): TCFE={e['tcfe_mean']:+7.1f}+/-{e['tcfe_se']:.1f} = "
            f"tot-ASE({e['tot_ase_mean']:+7.1f}+/-{e['tot_ase_se']:.1f}) + "
            f"(-r-SSE)({e['neg_r_sse_mean']:+7.1f}+/-{e['r_sse_se']:.1f})"
        )
        print(
            f"    ASE-SV expected: {[round(v, 1) for v in e['ase_sv_mean']]} "
            f"(self={e['self_ase_sv_mean']:+.1f}, others={e['other_agents_ase_sv_mean']:+.1f})"
        )
        print(
            f"    Busy-mode delta (raw - sleep_when_busy): d(tot-ASE real)={busy_diff['tot_ase_realized_diff']:+.1f}, "
            f"d(tot-ASE exp)={busy_diff['tot_ase_expected_diff']:+.1f} | "
            f"checks: thm33={san_p['checks']['thm33_max_error']:.1e}, thm53={san_p['checks']['thm53_max_error']:.1e}"
        )

    return {"horizon": horizon, "keys": args.keys, "elapsed_s": time.perf_counter() - t0, "cases": decomposed}


def run_icc(env, policy, advance_fn, decomp_data: dict, args, horizon: int) -> dict:
    """Experiment 3: Level-2b temporal r-SSE-ICC localization on top |r-SSE| cases."""
    print(
        f"\n=== Experiment 3: Temporal r-SSE-ICC (block={args.icc_block}, H1={args.icc_outer}, H2={args.icc_inner}) ==="
    )
    t0 = time.perf_counter()
    delta_fn = C.make_r_sse_delta_fn(
        env, policy, horizon, outcome_mode=args.outcome, cost_mode=args.cost_mode, busy_action_mode="sleep_when_busy"
    )
    ranked = sorted(
        decomp_data["cases"],
        key=lambda d: abs(d["sleep_when_busy"]["expected"]["r_sse_mean"]),
        reverse=True,
    )[: args.n_icc]

    results: list[dict] = []
    for idx, entry in enumerate(ranked):
        case = entry["case"]
        seed, bt, aid, alt = case["seed"], case["branch_t"], case["agent_id"], case["alt_action"]
        _, s0 = E.reset(env, jax.random.PRNGKey(seed))
        obs_key = jax.random.PRNGKey(10_000 + seed)
        s_t, _, _, fac_0 = _advance_to(env, policy, advance_fn, s0, obs_key, bt)

        icc = C.compute_r_sse_icc(
            delta_fn,
            s_t,
            agent_id=aid,
            alt_action=alt,
            fac_actions_0=fac_0,
            horizon=horizon,
            block_size=args.icc_block,
            n_outer=args.icc_outer,
            n_inner=args.icc_inner,
            seed=40_000 + idx,
        )
        abs_ranges = [(bt + s, bt + e) for s, e in zip(icc.block_starts, icc.block_ends)]
        rel_shares = (icc.psi / icc.r_sse).tolist() if abs(icc.r_sse) > 1e-9 else [0.0] * len(icc.psi)
        rec = {
            "case": case,
            "abs_block_ranges": abs_ranges,
            "r_sse": icc.r_sse,
            "var_delta": icc.var_delta,
            "unc_curve": icc.unc_curve.tolist(),
            "icc": icc.icc.tolist(),
            "psi": icc.psi.tolist(),
            "rel_shares": rel_shares,
            "thm42_error": icc.thm42_error,
            "gini": icc.gini,
        }
        results.append(rec)

        print(
            f"\n[{idx}] seed={seed} t={bt} (window {case['win_start']}-{case['win_end']-1}) "
            f"blue_{aid}: {case['fac_label']} -> {case['alt_label']}"
        )
        print(
            f"  r-SSE={icc.r_sse:+.2f}, Var(DeltaY)={icc.var_delta:.1f}, Gini={icc.gini:.3f}, "
            f"Thm4.2 err={icc.thm42_error:.2e}"
        )
        for (a_s, a_e), p, share, v_drop in zip(abs_ranges, icc.psi, rel_shares, icc.icc):
            in_win = "*" if not (a_e < case["win_start"] or a_s >= case["win_end"]) else " "
            print(f"   {in_win} steps [{a_s:3d}..{a_e:3d}]: psi={p:+7.2f} ({share*100:+5.1f}%), dVar={v_drop:+9.1f}")

    return {"horizon": horizon, "elapsed_s": time.perf_counter() - t0, "cases": results}


def run_compare(env, policy, advance_fn, scan_data: dict, decomp_data: dict, args, horizon: int) -> dict:
    """Experiment 4: Compare action-level CED with cc4lab's policy-level coalition Shapley."""
    print(f"\n=== Experiment 4: Action-Level CED vs. Policy-Level Coalition Shapley (K={args.keys}, H={horizon}) ===")
    t0 = time.perf_counter()
    pol_sleep_fn = R.make_coalition_returns_fn(env, policy, always_sleep, horizon, cost_mode=args.cost_mode)
    pol_rb_fn = R.make_coalition_returns_fn(env, policy, firewall_rulebook, horizon, cost_mode=args.cost_mode)
    masks_32 = jnp.asarray(coalition_masks(E.N_BLUE))

    # Compare on up to 2 unique (seed, branch_t) failure points from the decomposed cases.
    seen_pts: list[tuple[int, int]] = []
    for entry in decomp_data["cases"]:
        pt = (entry["case"]["seed"], entry["case"]["branch_t"])
        if pt not in seen_pts:
            seen_pts.append(pt)
        if len(seen_pts) >= 2:
            break

    comparisons: list[dict] = []
    for idx, (seed, bt) in enumerate(seen_pts):
        _, s0 = E.reset(env, jax.random.PRNGKey(seed))
        obs_key = jax.random.PRNGKey(10_000 + seed)
        s_t, _, _, _ = _advance_to(env, policy, advance_fn, s0, obs_key, bt)
        fresh = jax.random.split(jax.random.PRNGKey(50_000 + seed * 10 + idx), max(args.keys - 1, 0))
        keys = jnp.concatenate([obs_key[None], fresh])[: args.keys]

        v_sleep = np.asarray(pol_sleep_fn(s_t, keys, masks_32), dtype=np.float64)
        phi_sleep = np.asarray(shapley_values(v_sleep), dtype=np.float64)
        v_rb = np.asarray(pol_rb_fn(s_t, keys, masks_32), dtype=np.float64)
        phi_rb = np.asarray(shapley_values(v_rb), dtype=np.float64)

        # Best single-action interventions at this exact (seed, bt) from scan_data.
        local_actions = sorted(
            [r for r in scan_data["all_records"] if r["seed"] == seed and r["branch_t"] == bt],
            key=lambda r: r["abs_tcfe"],
            reverse=True,
        )[:5]
        # Matching decomposed entries at this (seed, bt).
        local_decomp = [d for d in decomp_data["cases"] if d["case"]["seed"] == seed and d["case"]["branch_t"] == bt]

        comp = {
            "seed": seed,
            "branch_t": bt,
            "policy_shapley_sleep": {
                "realized": phi_sleep[:, 0].tolist(),
                "expected_mean": phi_sleep.mean(axis=1).tolist(),
                "expected_se": _se(phi_sleep, axis=1).tolist(),
                "total_gap_expected": float((v_sleep[-1] - v_sleep[0]).mean()),
            },
            "policy_shapley_rulebook": {
                "realized": phi_rb[:, 0].tolist(),
                "expected_mean": phi_rb.mean(axis=1).tolist(),
                "expected_se": _se(phi_rb, axis=1).tolist(),
                "total_gap_expected": float((v_rb[-1] - v_rb[0]).mean()),
            },
            "top_single_actions_here": local_actions,
            "decomposed_here": [
                {
                    "agent_id": d["case"]["agent_id"],
                    "intervention": f"{d['case']['fac_label']} -> {d['case']['alt_label']}",
                    "realized": d["sleep_when_busy"]["realized"],
                    "expected": d["sleep_when_busy"]["expected"],
                }
                for d in local_decomp
            ],
        }
        comparisons.append(comp)

        print(f"\nFailure branch seed={seed}, t={bt}, H={horizon}:")
        print(
            f"  Policy Shapley (ref=sleep)    realized: {[round(x, 1) for x in comp['policy_shapley_sleep']['realized']]} | "
            f"expected: {[round(x, 1) for x in comp['policy_shapley_sleep']['expected_mean']]} "
            f"(gap={comp['policy_shapley_sleep']['total_gap_expected']:+.1f})"
        )
        print(
            f"  Policy Shapley (ref=rulebook) realized: {[round(x, 1) for x in comp['policy_shapley_rulebook']['realized']]} | "
            f"expected: {[round(x, 1) for x in comp['policy_shapley_rulebook']['expected_mean']]}"
        )
        for d in comp["decomposed_here"]:
            print(
                f"  Action CED blue_{d['agent_id']} ({d['intervention']}): "
                f"TCFE_real={d['realized']['tcfe']:+.1f} (tot-ASE={d['realized']['tot_ase']:+.1f}, "
                f"-r-SSE={d['realized']['neg_r_sse']:+.1f}) | "
                f"ASE-SV_exp={[round(x, 1) for x in d['expected']['ase_sv_mean']]}"
            )

    return {"horizon": horizon, "elapsed_s": time.perf_counter() - t0, "comparisons": comparisons}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    p.add_argument("--exp", choices=("scan", "decompose", "icc", "compare", "all"), default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--lookback", type=int, default=10)
    p.add_argument("--tail", type=int, default=20)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--n-cases", type=int, default=6)
    p.add_argument("--n-icc", type=int, default=3)
    p.add_argument("--keys", type=int, default=16)
    p.add_argument("--icc-block", type=int, default=10)
    p.add_argument("--icc-outer", type=int, default=16)
    p.add_argument("--icc-inner", type=int, default=8)
    p.add_argument("--outcome", choices=C.OUTCOME_MODES, default="total")
    p.add_argument("--cost-mode", choices=C.COST_MODES, default="raw")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args()

    horizon = args.lookback + args.window + args.tail
    backend = E.describe_backend()
    info = checkpoint_info(args.model)
    env = E.make_env()
    policy = load_policy(args.model)
    logits_fn = load_policy_logits(args.model)
    advance_fn = _make_advance_fn(env, policy)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "backend": backend,
        "checkpoint": args.model,
        "checkpoint_info": info,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "horizon": horizon,
    }

    scan_path = args.out_dir / "scan.json"
    decomp_path = args.out_dir / "decompose.json"
    icc_path = args.out_dir / "icc.json"
    compare_path = args.out_dir / "compare.json"

    if args.exp in ("scan", "all"):
        scan_data = run_scan(env, policy, logits_fn, advance_fn, args, horizon)
        scan_path.write_text(json.dumps({**meta, **scan_data}, indent=2))
        print(f"wrote {scan_path}")
    else:
        scan_data = json.loads(scan_path.read_text())

    if args.exp in ("decompose", "all"):
        decomp_data = run_decompose(env, policy, advance_fn, scan_data, args, horizon)
        decomp_path.write_text(json.dumps({**meta, **decomp_data}, indent=2))
        print(f"wrote {decomp_path}")
    elif decomp_path.exists():
        decomp_data = json.loads(decomp_path.read_text())
    else:
        decomp_data = None

    if args.exp in ("icc", "all"):
        assert decomp_data is not None, "run --exp decompose first"
        icc_data = run_icc(env, policy, advance_fn, decomp_data, args, horizon)
        icc_path.write_text(json.dumps({**meta, **icc_data}, indent=2))
        print(f"wrote {icc_path}")

    if args.exp in ("compare", "all"):
        assert decomp_data is not None, "run --exp decompose first"
        compare_data = run_compare(env, policy, advance_fn, scan_data, decomp_data, args, horizon)
        compare_path.write_text(json.dumps({**meta, **compare_data}, indent=2))
        print(f"wrote {compare_path}")


if __name__ == "__main__":
    main()
