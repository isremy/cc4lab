"""Reproduce all paper result tables (Tables 3, 4, 5, 6) from logged JSON/JSONL outputs.

Usage:
    uv run python scripts/summarize_paper_tables.py
    uv run python scripts/summarize_paper_tables.py --table 4
    uv run python scripts/summarize_paper_tables.py --csv-dir results/judge/summary_csv

Reads only committed result artifacts under ``results/ced/``, ``results/judge_cases/``,
and ``results/judge/`` — requires no simulator execution or LLM API calls.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CED_DIR = ROOT / "results/ced"
CASES_64 = ROOT / "results/judge_cases/mix2_test_w60__blue_rules"
CASES_12 = ROOT / "results/judge/cases/trained_planted_w60__blue_rules"
RUNS_DIR = ROOT / "results/judge/runs"


def pct_se(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    return 100.0 * p, 100.0 * math.sqrt(p * (1.0 - p) / n)


def mean_se(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    mu = sum(vals) / len(vals)
    if len(vals) == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
    return mu, math.sqrt(var / len(vals))


def load_cases_map(cases_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(cases_dir.glob("*.json")):
        if p.name == "manifest.json":
            continue
        d = json.loads(p.read_text())
        out[d["id"]] = d
    return out


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize_table3() -> list[dict]:
    """Table 3: Natural-window SCM/CED mechanistic decomposition (results/ced/)."""
    rows = []
    scan_p = CED_DIR / "scan.json"
    dec_p = CED_DIR / "decompose.json"
    icc_p = CED_DIR / "icc.json"
    if scan_p.exists():
        scan = json.loads(scan_p.read_text())
        entries = scan if isinstance(scan, list) else scan.get("interventions", scan.get("records", []))
        if entries:
            vals = sorted(abs(float(e.get("tcfe_realized", e.get("tcfe", 0.0)))) for e in entries)
            n = len(vals)
            med = vals[n // 2]
            p90 = vals[int(0.9 * (n - 1))]
            ge50 = 100.0 * sum(1 for v in vals if v >= 50.0) / n
            print(f"[Table 3] Natural screening: n={n} interventions, median |TCFE|={med:.1f}, p90={p90:.1f}, >=50: {ge50:.1f}%")
    if dec_p.exists():
        dec = json.loads(dec_p.read_text())
        items = dec if isinstance(dec, list) else dec.get("decompositions", dec.get("cases", []))
        for item in items:
            rows.append(item)
    if icc_p.exists():
        icc = json.loads(icc_p.read_text())
        print(f"[Table 3] Loaded ICC temporal decomposition from {icc_p.relative_to(ROOT)} ({len(icc) if isinstance(icc, list) else len(icc.keys())} entries)")
    return rows


def summarize_table4() -> list[dict]:
    """Table 4: Main 64-case mixed-fault attribution accuracy + clean twins + Top-10 recall."""
    cases = load_cases_map(CASES_64)
    specs = [
        ("random_guess", "mix2_test_w60__blue_rules__baselines.jsonl", None, "random_guess", None),
        ("first_violation", "mix2_test_w60__blue_rules__baselines.jsonl", "mix2_test_w60_full_clean__blue_rules__baselines.jsonl", "first_violation", None),
        ("longest_sleep_run", "mix2_test_w60__blue_rules__baselines.jsonl", "mix2_test_w60_full_clean__blue_rules__baselines.jsonl", "longest_sleep_run", None),
        ("Policy Shapley (L2)", "mix2_test_w60__blue_rules__shapley_L2.jsonl", "mix2_test_w60_full_clean__blue_rules__shapley_L2.jsonl", "shapley_L2", None),
        ("SCM/CED (K=4)", "mix2_test_w60__blue_rules__ced.jsonl", None, "ced", None),
        ("Gemma 4 31B", "mix2_test_w60__blue_rules__llmproxy__external_gemma-4-31b__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_gemma-4-31b__low.jsonl", "all_at_once", "ranked_audit"),
        ("Qwen 3.6 (--no-think)", "mix2_test_w60__blue_rules__llmproxy__internal_Qwen3.6-35B-A3B__nothink.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__internal_Qwen3.6-35B-A3B__nothink.jsonl", "all_at_once", "ranked_audit"),
        ("DeepSeek v3.2", "mix2_test_w60__blue_rules__llmproxy__external_deepseek.v3.2__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_deepseek.v3.2__low.jsonl", "all_at_once", "ranked_audit"),
        ("DeepSeek v4.1 Flash", "mix2_test_w60__blue_rules__llmproxy__external_deepseek-v4.1-flash-1017__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_deepseek-v4.1-flash-1017__low.jsonl", "all_at_once", "ranked_audit"),
        ("Kimi K3* (n=46)", "mix2_test_w60__blue_rules__llmproxy__external_kimi-k3__low.jsonl", None, "all_at_once", "ranked_audit"),
        ("Haiku 5.5", "mix2_test_w60__blue_rules__llmproxy__external_haiku-5-5__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_haiku-5-5__low.jsonl", "all_at_once", "ranked_audit"),
        ("Sonnet 5.5", "mix2_test_w60__blue_rules__llmproxy__external_sonnet-5-5__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_sonnet-5-5__low.jsonl", "all_at_once", "ranked_audit"),
        ("GPT-5.6 luna", "mix2_test_w60__blue_rules__llmproxy__external_us.openai.gpt-5.6-luna__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_us.openai.gpt-5.6-luna__low.jsonl", "all_at_once", "ranked_audit"),
        ("GPT-5.6 sol", "mix2_test_w60__blue_rules__llmproxy__external_us.openai.gpt-5.6-sol__low.jsonl", "mix2_test_w60_full_clean__blue_rules__llmproxy__external_us.openai.gpt-5.6-sol__low.jsonl", "all_at_once", "ranked_audit"),
    ]
    out_rows = []
    print("\n=== TABLE 4: 64-CASE MIXED-FAULT ATTRIBUTION (mix2_test_w60, blue+rules) ===")
    print(f"{'Method / Model':<24} {'n':>3} {'Agent %':>11} {'Joint=0 %':>11} {'Joint<=5 %':>11} {'Early %':>11} {'Twin %':>11} {'Top10 %':>11}")
    print("-" * 100)
    for label, pf, cf, m, ra in specs:
        prows = load_jsonl(RUNS_DIR / pf)
        by = {r["case_id"]: r for r in prows if r["method"] == m and r["case_id"] in cases}
        n = len(by)
        ag = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"])
        j0 = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"] and r.get("step") == cases[c]["truth"]["step"])
        j5 = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"] and r.get("step") is not None and abs(r["step"] - cases[c]["truth"]["step"]) <= 5)
        f5_den = sum(1 for r in by.values() if r.get("step") is not None)
        f5 = sum(1 for c, r in by.items() if r.get("step") is not None and r["step"] - cases[c]["window"][0] < 5)

        ag_p, ag_se = pct_se(ag, n)
        j0_p, j0_se = pct_se(j0, n)
        j5_p, j5_se = pct_se(j5, n)
        e_p, e_se = pct_se(f5, f5_den) if f5_den else (float("nan"), float("nan"))

        tm_p = tm_se = float("nan")
        if cf:
            crows = {r["case_id"]: r for r in load_jsonl(RUNS_DIR / cf) if r["method"] == m and r["case_id"] in by}
            if crows:
                mt = sum(1 for c, r in crows.items() if r.get("agent") == by[c].get("agent") and r.get("step") == by[c].get("step"))
                tm_p, tm_se = pct_se(mt, len(crows))

        t10_p = t10_se = float("nan")
        if ra:
            rby = {r["case_id"]: r for r in prows if r["method"] == ra and r["case_id"] in cases}
            if rby:
                h10 = sum(
                    1
                    for c, r in rby.items()
                    if any(
                        a == cases[c]["truth"]["agent"] and s is not None and abs(s - cases[c]["truth"]["step"]) <= 5
                        for a, s in (r.get("candidates") or [])[:10]
                    )
                )
                t10_p, t10_se = pct_se(h10, len(rby))

        def f(p, se):
            return "--" if math.isnan(p) else f"{p:5.1f}±{se:4.1f}"

        print(f"{label:<24} {n:3d} {f(ag_p, ag_se):>11} {f(j0_p, j0_se):>11} {f(j5_p, j5_se):>11} {f(e_p, e_se):>11} {f(tm_p, tm_se):>11} {f(t10_p, t10_se):>11}")
        out_rows.append(
            {
                "model": label, "n": n,
                "agent_pct": round(ag_p, 2), "agent_se": round(ag_se, 2),
                "joint0_pct": round(j0_p, 2), "joint0_se": round(j0_se, 2),
                "joint5_pct": round(j5_p, 2), "joint5_se": round(j5_se, 2),
                "early_bias_pct": None if math.isnan(e_p) else round(e_p, 2),
                "twin_match_pct": None if math.isnan(tm_p) else round(tm_p, 2),
                "top10_recall_pct": None if math.isnan(t10_p) else round(t10_p, 2),
            }
        )
    return out_rows


def summarize_table5() -> list[dict]:
    """Table 5: Focused n=12 high-harm open-weight ablations."""
    cases = load_cases_map(CASES_12)
    models = [
        ("Gemma 4 31B", "external_gemma-4-31b__low"),
        ("DeepSeek v4.1 Flash", "external_deepseek-v4.1-flash-1017__low"),
        ("Kimi K3", "external_kimi-k3__low"),
        ("Qwen 3.6 (--no-think)", "internal_Qwen3.6-35B-A3B__nothink"),
    ]
    conds = [
        ("blue_rules", "all_at_once"),
        ("blue_rules", "cf_cot"),
        ("blue_rules", "binary_search"),
        ("full_rules", "all_at_once"),
        ("blue_norules", "all_at_once"),
    ]
    out_rows = []
    print("\n=== TABLE 5: FOCUSED n=12 HIGH-HARM OPEN-WEIGHT ABLATIONS ===")
    print(f"{'Model':<22} {'Setting / Prompt':<28} {'Agent %':>11} {'Joint=0 %':>11} {'Joint<=5 %':>11} {'Early':>7}")
    print("-" * 96)
    for label, slug in models:
        for view, meth in conds:
            p = RUNS_DIR / f"trained_planted_w60__{view}__llmproxy__{slug}.jsonl"
            by = {r["case_id"]: r for r in load_jsonl(p) if r["method"] == meth and r["case_id"] in cases}
            n = len(by)
            ag = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"])
            j0 = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"] and r.get("step") == cases[c]["truth"]["step"])
            j5 = sum(1 for c, r in by.items() if r.get("agent") == cases[c]["truth"]["agent"] and r.get("step") is not None and abs(r["step"] - cases[c]["truth"]["step"]) <= 5)
            f5 = sum(1 for c, r in by.items() if r.get("step") is not None and r["step"] - cases[c]["window"][0] < 5)
            ag_p, ag_se = pct_se(ag, n)
            j0_p, j0_se = pct_se(j0, n)
            j5_p, j5_se = pct_se(j5, n)
            cond_s = f"{view} / {meth}"
            print(f"{label:<22} {cond_s:<28} {ag_p:5.1f}±{ag_se:4.1f} {j0_p:5.1f}±{j0_se:4.1f} {j5_p:5.1f}±{j5_se:4.1f} {f5:2d}/{n:<2d}")
            out_rows.append(
                {
                    "model": label, "view": view, "method": meth, "n": n,
                    "agent_pct": round(ag_p, 2), "joint0_pct": round(j0_p, 2),
                    "joint5_pct": round(j5_p, 2), "early_bias": f"{f5}/{n}",
                }
            )
    return out_rows


def summarize_table6() -> list[dict]:
    """Table 6: Simulator-audited causal validity across 1,930 verdicts (n=64)."""
    audit_rows = load_jsonl(RUNS_DIR / "mix2_test_w60__blue_rules__ced_audit.jsonl")
    by = defaultdict(list)
    for r in audit_rows:
        if r.get("auditable"):
            by[(r.get("model"), r["method"])].append(r)

    specs = [
        ("random_guess", "none", "random_guess", None),
        ("first_violation", "none", "first_violation", None),
        ("Gemma 4 31B", "external/gemma-4-31b", "all_at_once", "cf_cot"),
        ("Qwen 3.6 (--no-think)", "internal/Qwen3.6-35B-A3B", "all_at_once", "cf_cot"),
        ("DeepSeek v3.2", "external/deepseek.v3.2", "all_at_once", "cf_cot"),
        ("DeepSeek v4.1 Flash", "external/deepseek-v4.1-flash-1017", "all_at_once", "cf_cot"),
        ("Kimi K3* (n=46)", "external/kimi-k3", "all_at_once", "cf_cot"),
        ("Haiku 5.5", "external/haiku-5-5", "all_at_once", "cf_cot"),
        ("Sonnet 5.5", "external/sonnet-5-5", "all_at_once", "cf_cot"),
        ("GPT-5.6 luna", "external/us.openai.gpt-5.6-luna", "all_at_once", "cf_cot"),
        ("GPT-5.6 sol", "external/us.openai.gpt-5.6-sol", "all_at_once", "cf_cot"),
        ("SCM/CED Oracle", "ced_oracle", "ced", None),
    ]
    out_rows = []
    print(f"\n=== TABLE 6: COUNTERFACTUAL ORACLE AUDIT ({len(audit_rows)} verdicts, K=4) ===")
    print(f"{'Judge / Model':<22} {'Busy %':>7} {'Real Gain (all / cf)':>25} {'Exp Gain (all / cf)':>25} {'Spur Rule %':>12}")
    print("-" * 96)
    for label, mod, m1, m2 in specs:
        r1 = by[(mod, m1)]
        r2 = by[(mod, m2)] if m2 else []
        b1 = 100.0 * sum(1 for r in r1 if r["llm_busy_at_step"]) / len(r1)
        tr1, tr1_se = mean_se([r["llm_tcfe_realized"] for r in r1])
        te1, te1_se = mean_se([r["llm_tcfe_expected"] for r in r1])
        sp1, sp1_se = pct_se(sum(1 for r in r1 if r["spurious_rule_blame"]), len(r1))
        if r2:
            tr2, tr2_se = mean_se([r["llm_tcfe_realized"] for r in r2])
            te2, te2_se = mean_se([r["llm_tcfe_expected"] for r in r2])
            tr_s = f"{tr1:+5.1f}±{tr1_se:3.1f} / {tr2:+5.1f}±{tr2_se:3.1f}"
            te_s = f"{te1:+5.1f}±{te1_se:3.1f} / {te2:+5.1f}±{te2_se:3.1f}"
        else:
            tr2 = tr2_se = te2 = te2_se = float("nan")
            tr_s = f"{tr1:+5.1f}±{tr1_se:3.1f}"
            te_s = f"{te1:+5.1f}±{te1_se:3.1f}"
        print(f"{label:<22} {b1:6.1f}% {tr_s:>25} {te_s:>25} {sp1:5.1f}±{sp1_se:4.1f}%")
        out_rows.append(
            {
                "model": label, "n_all": len(r1), "n_cf": len(r2),
                "busy_pct": round(b1, 2),
                "tcfe_real_all": round(tr1, 2), "tcfe_real_all_se": round(tr1_se, 2),
                "tcfe_real_cf": None if math.isnan(tr2) else round(tr2, 2),
                "tcfe_exp_all": round(te1, 2), "tcfe_exp_all_se": round(te1_se, 2),
                "tcfe_exp_cf": None if math.isnan(te2) else round(te2, 2),
                "spurious_rule_pct": round(sp1, 2), "spurious_rule_se": round(sp1_se, 2),
            }
        )
    return out_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=int, choices=[3, 4, 5, 6], help="print only one table (default: all)")
    ap.add_argument("--csv-dir", type=Path, help="optional folder to write summary CSVs")
    args = ap.parse_args()

    if args.table in (None, 3):
        summarize_table3()
    if args.table in (None, 4):
        r4 = summarize_table4()
        if args.csv_dir:
            write_csv(args.csv_dir / "table4_mix2_64_accuracy.csv", r4)
    if args.table in (None, 5):
        r5 = summarize_table5()
        if args.csv_dir:
            write_csv(args.csv_dir / "table5_ablation_12.csv", r5)
    if args.table in (None, 6):
        r6 = summarize_table6()
        if args.csv_dir:
            write_csv(args.csv_dir / "table6_mix2_64_scm_audit.csv", r6)


if __name__ == "__main__":
    main()
