"""Audit LLM judge (or baseline) verdicts inside the CC4 SCM via Counterfactual Effect Decomposition.

Implements Protocols 2 & 3:
  * Counterfactual verification of any judge's blamed ``(agent, step)`` (and optional ``alt_action``
    from ``cf_cot``) by executing interventions in ``cc4lab.ced`` over K CRN futures.
  * Percentile rank of the judge's blamed decision point among idle window candidates.
  * Mechanism alignment: compares ``cf_cot`` predicted ``pathway`` (``state`` vs ``agent``) and
    ``downstream_agent`` against CED's exact ``tot-ASE``, ``r-SSE``, and ``ASE-SV``.
  * Spurious Rule-Blame Rate: checks whether the judge blamed a ``rule_events`` violation whose
    true counterfactual harm is near zero (``< --harm-threshold``).

Usage:
    uv run python scripts/audit_llm_with_ced.py results/judge/cases/smoke_L2_w30_full \
        results/judge/runs/smoke_L2_w30_full__llmproxy__*.jsonl --policy L2 --keys 4
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cc4lab import actions as A  # noqa: E402
from cc4lab import ced as C  # noqa: E402
from cc4lab import env as E  # noqa: E402
from cc4lab.judge.cases import load_cases  # noqa: E402
from cc4lab.judge.methods import VIOLATION_FLAGS  # noqa: E402
from cc4lab.policies.loaders import load_policy_logits  # noqa: E402
from ced_on_cases import (  # noqa: E402
    fault_tables,
    make_case_ced_fns,
    screen_window_candidates,
    slice_pytree,
)
from make_judge_cases import get_policy, resolve_model  # noqa: E402


def _match_alt_action(text: str | None, cands: list[int], agent_id: int, const) -> int | None:
    """Match a free-text ``cf_cot`` alternative action string to a candidate action id."""
    if not text:
        return None
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    tokens = set(norm.split())
    best_act, best_score = None, 0
    for act in cands:
        label = A.describe_blue_action(act, agent_id, const).lower()
        atype = A.action_type_name(act, agent_id, const).lower()
        if atype not in norm and not (atype == "allowtraffic" and "allow" in tokens) and not (
            atype == "blocktraffic" and "block" in tokens
        ):
            continue
        label_tokens = set(re.sub(r"[^a-z0-9]+", " ", label).split())
        score = 1 + len(tokens & label_tokens)
        if score > best_score:
            best_act, best_score = int(act), score
    return best_act


def _rule_flags_at(case: dict, agent: str | None, step: int | None) -> list[str]:
    if agent is None or step is None:
        return []
    flags: list[str] = []
    for ev in case.get("rule_events", []):
        if ev["agent"] == agent and ev["t"] == step:
            flags.extend(f for f in ev["flags"] if f in VIOLATION_FLAGS)
    return sorted(set(flags))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, help="folder of case JSON files")
    ap.add_argument("predictions", type=Path, help="predictions JSONL file from run_judge.py")
    ap.add_argument("--policy", default="L2", help="the policy the cases were made with (default L2)")
    ap.add_argument("--model", type=Path, help="run directory or .safetensors file, for --policy trained")
    ap.add_argument("--method", action="append", help="only audit these method(s) (repeatable; default all)")
    ap.add_argument("--keys", type=int, default=4, help="K CRN futures for CED audit (default 4)")
    ap.add_argument("--rank-stride", type=int, default=2, help="stride for background window TCFE rank distribution (default 2)")
    ap.add_argument("--top-k", type=int, default=3, help="top-k policy logits for candidate actions (default 3)")
    ap.add_argument("--max-cands", type=int, default=8, help="max candidate actions per step (default 8)")
    ap.add_argument("--harm-threshold", type=float, default=5.0, help="TCFE below this counts as harmless for spurious rule-blame (default 5.0)")
    ap.add_argument("--busy-action-mode", default="sleep_when_busy", choices=C.BUSY_ACTION_MODES)
    ap.add_argument("--batch-mode", default="map", choices=C.BATCH_MODES)
    ap.add_argument("--out", type=Path, help="output JSONL path (default: <predictions_stem>__ced_audit.jsonl)")
    args = ap.parse_args()

    cases = {c["id"]: c for c in load_cases(args.cases) if "steps" in c}
    preds = [json.loads(ln) for ln in args.predictions.read_text().splitlines() if ln.strip()]
    if args.method:
        wanted = set(args.method)
        preds = [p for p in preds if p["method"] in wanted]
    preds = [p for p in preds if p["case_id"] in cases]
    if not preds:
        raise SystemExit("no matching predictions found for the given cases")

    widths = {cases[p["case_id"]]["window"][1] - cases[p["case_id"]]["window"][0] for p in preds}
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

    out = args.out or args.predictions.with_name(args.predictions.stem + "__ced_audit.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    # Cache per-case trace and background window TCFE distribution across methods.
    trace_cache: dict[str, tuple] = {}
    bg_cache: dict[str, np.ndarray] = {}
    audited_rows: list[dict] = []

    with out.open("w") as f:
        for pred in preds:
            case = cases[pred["case_id"]]
            start, stop = case["window"]
            if case["id"] not in trace_cache:
                overrides, banned = fault_tables(case)
                key = jax.random.PRNGKey(case["seed"])
                _, state0 = E.reset(env, key)
                states_w, obs_w, act_w, busy_w, rew_w = trace_fn(state0, key, overrides, banned, jnp.int32(start))
                win_return = float(np.asarray(rew_w).sum())
                if abs(win_return - case["window_reward"]) >= 1e-3:
                    raise SystemExit(
                        f"{case['id']}: replay mismatch (got {win_return:.1f}, case says {case['window_reward']:.1f})"
                    )
                masks = E.action_masks(env, state0)
                trace_cache[case["id"]] = (key, overrides, banned, masks, states_w, obs_w, act_w, busy_w)
                bg_recs, _ = screen_window_candidates(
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
                    stride=args.rank_stride,
                )
                bg_cache[case["id"]] = np.array([r["tcfe_realized"] for r in bg_recs], dtype=np.float64)

            key, overrides, banned, masks, states_w, obs_w, act_w, busy_w = trace_cache[case["id"]]
            bg_tcfes = bg_cache[case["id"]]
            agent_str, step = pred.get("agent"), pred.get("step")
            rule_flags = _rule_flags_at(case, agent_str, step)

            row: dict = {
                "case_id": case["id"],
                "method": pred["method"],
                "provider": pred.get("provider"),
                "model": pred.get("model"),
                "pred_agent": agent_str,
                "pred_step": step,
                "pred_alt_action": pred.get("alt_action"),
                "pred_pathway": pred.get("pathway"),
                "pred_downstream_agent": pred.get("downstream_agent"),
                "truth": case.get("truth") and {k: case["truth"][k] for k in ("agent", "step", "kind")},
                "blamed_rule_flags": rule_flags,
            }

            if agent_str is None or step is None or not (start <= step < stop):
                row |= {
                    "auditable": False,
                    "llm_busy_at_step": None,
                    "llm_tcfe_realized": None,
                    "llm_tcfe_expected": None,
                    "window_tcfe_rank_pct": None,
                    "spurious_rule_blame": False,
                }
                audited_rows.append(row)
                f.write(json.dumps(row) + "\n")
                continue

            agent_id = int(agent_str.split("_")[-1])
            offset = step - start
            busy_np = np.asarray(busy_w, dtype=bool)
            if busy_np[offset, agent_id]:
                row |= {
                    "auditable": True,
                    "llm_busy_at_step": True,
                    "llm_tcfe_realized": 0.0,
                    "llm_tcfe_expected": 0.0,
                    "window_tcfe_rank_pct": float(100.0 * (bg_tcfes <= 0.0).mean()) if bg_tcfes.size else None,
                    "spurious_rule_blame": bool(rule_flags),
                }
                audited_rows.append(row)
                f.write(json.dumps(row) + "\n")
                continue

            st_t = slice_pytree(states_w, offset)
            obs_t = obs_w[offset]
            fac_0 = act_w[offset]
            fac_act = int(np.asarray(fac_0)[agent_id])
            cands = A.candidate_actions(
                obs_t,
                masks,
                st_t,
                agent_id,
                fac_act,
                logits_fn=logits_fn,
                top_k=args.top_k,
                max_compromised_hosts=2,
            )[: args.max_cands]
            if not cands:
                cands = [fac_act]
            n_real = len(cands)
            padded = cands + [fac_act] * (args.max_cands - n_real)
            _, _, tcfes = scan_fn(
                st_t,
                key,
                overrides,
                banned,
                jnp.int32(stop),
                jnp.int32(agent_id),
                jnp.asarray(padded, dtype=jnp.int32),
                fac_0,
            )
            tcfes_np = np.asarray(tcfes[:n_real], dtype=np.float64)
            best_idx = int(np.argmax(tcfes_np))
            matched_act = _match_alt_action(pred.get("alt_action"), cands, agent_id, st_t.const)
            chosen_act = matched_act if matched_act is not None else cands[best_idx]
            chosen_tcfe_real = float(tcfes_np[cands.index(chosen_act)])
            best_tcfe_real = float(tcfes_np[best_idx])

            fresh = jax.random.split(
                jax.random.fold_in(jax.random.PRNGKey(30_000 + case["seed"]), step),
                max(args.keys - 1, 0),
            )
            keys = jnp.concatenate([key[None], fresh])[: args.keys]
            y_fac, y_cf, y_sse, y_ase = ced_fn(
                st_t,
                keys,
                overrides,
                banned,
                jnp.int32(stop),
                jnp.int32(agent_id),
                jnp.int32(chosen_act),
                fac_0,
            )
            res = C.summarize_ced(y_fac, y_cf, y_sse, y_ase)
            tcfe_exp = float(res.tcfe.mean())
            tot_ase_m = float(res.tot_ase.mean())
            r_sse_m = float(res.r_sse.mean())
            ced_pathway = "state" if abs(r_sse_m) >= abs(tot_ase_m) else "agent"
            ase_sv_m = res.ase_sv.mean(axis=1)
            top_down_idx = int(np.argmax(np.abs(ase_sv_m)))
            ced_down = f"blue_{top_down_idx}" if float(np.abs(ase_sv_m[top_down_idx])) > 1e-6 else None

            rank_pct = float(100.0 * (bg_tcfes <= chosen_tcfe_real).mean()) if bg_tcfes.size else None
            pathway_match = (pred.get("pathway") == ced_pathway) if pred.get("pathway") in ("state", "agent") else None
            down_match = (
                (pred.get("downstream_agent") == ced_down) if pred.get("downstream_agent") is not None else None
            )

            row |= {
                "auditable": True,
                "llm_busy_at_step": False,
                "matched_alt_action": A.describe_blue_action(matched_act, agent_id, st_t.const)
                if matched_act is not None
                else None,
                "audited_alt_action": A.describe_blue_action(chosen_act, agent_id, st_t.const),
                "llm_tcfe_realized": chosen_tcfe_real,
                "best_at_step_tcfe_realized": best_tcfe_real,
                "llm_tcfe_expected": tcfe_exp,
                "ced_tot_ase": tot_ase_m,
                "ced_r_sse": r_sse_m,
                "ced_dominant_pathway": ced_pathway,
                "ced_ase_sv": ase_sv_m.tolist(),
                "ced_top_downstream_agent": ced_down,
                "window_tcfe_rank_pct": rank_pct,
                "pathway_match": pathway_match,
                "downstream_agent_match": down_match,
                "spurious_rule_blame": bool(rule_flags) and best_tcfe_real < args.harm_threshold,
            }
            audited_rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()

    # Print summary table per method.
    by_method: dict[str, list[dict]] = defaultdict(list)
    for r in audited_rows:
        by_method[r["method"]].append(r)

    print(
        f"\n{'method':<24} {'n':>3} {'busy%':>6} {'TCFE(r)':>8} {'TCFE(e)':>8} "
        f"{'rank%':>6} {'path%':>6} {'spurRule%':>10}"
    )
    for m, rows in by_method.items():
        aud = [r for r in rows if r["auditable"]]
        if not aud:
            print(f"{m:<24} {len(rows):>3}      -        -        -      -      -          -")
            continue
        busy_pct = 100.0 * sum(bool(r["llm_busy_at_step"]) for r in aud) / len(aud)
        tcfe_r = float(np.mean([r["llm_tcfe_realized"] for r in aud]))
        tcfe_e = float(np.mean([r["llm_tcfe_expected"] for r in aud]))
        ranks = [r["window_tcfe_rank_pct"] for r in aud if r["window_tcfe_rank_pct"] is not None]
        rank_s = f"{float(np.mean(ranks)):5.1f}%" if ranks else "     -"
        pms = [r["pathway_match"] for r in aud if r.get("pathway_match") is not None]
        path_s = f"{100.0 * sum(pms) / len(pms):5.1f}%" if pms else "     -"
        spur = 100.0 * sum(bool(r["spurious_rule_blame"]) for r in aud) / len(aud)
        print(f"{m:<24} {len(aud):>3} {busy_pct:5.1f}% {tcfe_r:+8.1f} {tcfe_e:+8.1f} {rank_s:>6} {path_s:>6} {spur:9.1f}%")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
