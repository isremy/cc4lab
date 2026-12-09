# Judge, Shapley, and SCM/CED Experiment Logs (2026-12-05/06)

Logged outputs for all planted-fault attribution experiments, clean-twin controls, open-weight ablations, and simulator-backed counterfactual oracle audits reported in the paper (Tables 4, 5, and 6).

- **Environment & Pin:** `jaxborg` commit `b85bc324851808708a597b2bba3a84994ffff7d9`, JAX `0.10.0` (CPU, macOS), Python `3.11`.
- **Policy Checkpoint:** `results/judge_cases/checkpoint/model_default_seed42.safetensors` (identical to `results/checkpoints/default_seed42/model_default_seed42.safetensors`).
- **Instant Table Reproduction (no simulator or API calls needed):**
  ```bash
  uv run python scripts/summarize_paper_tables.py
  ```

---

## 1. Primary 64-Case Mixed-Fault Benchmark (`mix2_test_w60`, Tables 4 & 6)

Cases live in `results/judge_cases/mix2_test_w60__blue_rules/` (`n=64`: 32 `bad_block`, 27 `bad_allow`, 5 `ignore_alert`; `--min-harm 2`, `W=60`) with paired fault-free twins in `results/judge_cases/mix2_test_w60_full_clean__blue_rules/`.

### Logged Files under `results/judge/runs/`
- **Non-LLM Baselines:**
  - `mix2_test_w60__blue_rules__baselines.jsonl` (192 rows: `random_guess`, `first_violation`, `longest_sleep_run`)
  - `mix2_test_w60_full_clean__blue_rules__baselines.jsonl` (192 rows)
- **Layer-1 Policy Shapley (`L2`, `K=4` CRN keys):**
  - `mix2_test_w60__blue_rules__shapley_L2.jsonl` (64 rows)
  - `mix2_test_w60_full_clean__blue_rules__shapley_L2.jsonl` (64 rows)
- **Layer-2 SCM/CED (`K=4`, `--stride 1 --max-cands 6`):**
  - `mix2_test_w60__blue_rules__ced.jsonl` (128 rows: 64 `tcfe_flat` + 64 `ced`)
- **Nine LLMs via UW CSE LiteLLM Proxy (`all_at_once`, `cf_cot`, `ranked_audit` on planted; `all_at_once` on clean twins):**
  - Open-weight: `external_gemma-4-31b__low`, `internal_Qwen3.6-35B-A3B__nothink`, `external_deepseek.v3.2__low`, `external_deepseek-v4.1-flash-1017__low`, `external_kimi-k3__low`
  - Proprietary: `external_haiku-5-5__low`, `external_sonnet-5-5__low`, `external_us.openai.gpt-5.6-luna__low`, `external_us.openai.gpt-5.6-sol__low`
  - **Notes:**
    - All models used `--effort low` except `internal/Qwen3.6-35B-A3B` (which rejects `reasoning_effort` and ran with `--no-thinking`). `internal/Qwen3.8-Flash-Next` returned HTTP 500 on the proxy and was omitted.
    - `external/kimi-k3` completed the first `n=46` planted cases (`138` verdicts across `all_at_once`, `cf_cot`, `ranked_audit`; `22 bad_block`, `20 bad_allow`, `4 ignore_alert`; `0` clean twins) before the shared proxy keys reached their `$75` budget caps.
    - `external/deepseek-v4.1-flash-1017` hit the `16,000` output-token limit on `5/64` (`all_at_once`), `17/64` (`cf_cot`), and `4/64` (`ranked_audit`) cases before emitting JSON; these are scored as wrong in Table 4 and excluded as non-auditable in Table 6 (`n=59/47/60`).
- **Counterfactual Oracle Audit (`1,930` audited verdicts, `K=4`, Table 6):**
  - `mix2_test_w60__blue_rules__ced_audit.jsonl` (covers baselines, SCM/CED oracle, and all 9 LLMs across `all_at_once`, `cf_cot`, and `ranked_audit`).

### Exact Reproduction Commands (64-Case Set)
```bash
# 1. Baselines
uv run python scripts/run_judge.py results/judge_cases/mix2_test_w60__blue_rules \
    --method baselines --provider dry --out results/judge/runs/mix2_test_w60__blue_rules__baselines.jsonl
uv run python scripts/run_judge.py results/judge_cases/mix2_test_w60_full_clean__blue_rules \
    --method baselines --provider dry --out results/judge/runs/mix2_test_w60_full_clean__blue_rules__baselines.jsonl

# 2. Policy Shapley (L2, K=4)
uv run python scripts/shapley_on_cases.py results/judge_cases/mix2_test_w60__blue_rules \
    --policy trained --model results/judge_cases/checkpoint --reference L2 --keys 4
uv run python scripts/shapley_on_cases.py results/judge_cases/mix2_test_w60_full_clean__blue_rules \
    --policy trained --model results/judge_cases/checkpoint --reference L2 --keys 4

# 3. SCM/CED (K=4, stride=1, max-cands=6; can be sharded across 4 CPU processes for ~4x speedup)
uv run python scripts/ced_on_cases.py results/judge_cases/mix2_test_w60__blue_rules \
    --policy trained --model results/judge_cases/checkpoint --keys 4 --stride 1 --max-cands 6

# 4. LLM Judges (requires LLMPROXY_BASE_URL and LLMPROXY_API_KEY in environment)
for MODEL in external/gemma-4-31b external/deepseek.v3.2 external/deepseek-v4.1-flash-1017 \
             external/kimi-k3 external/haiku-5-5 external/sonnet-5-5 \
             external/us.openai.gpt-5.6-luna external/us.openai.gpt-5.6-sol; do
  uv run --with openai python scripts/run_judge.py results/judge_cases/mix2_test_w60__blue_rules \
      --method all_at_once --method cf_cot --method ranked_audit \
      --provider llmproxy --model "$MODEL" --effort low --workers 4
  uv run --with openai python scripts/run_judge.py results/judge_cases/mix2_test_w60_full_clean__blue_rules \
      --method all_at_once --provider llmproxy --model "$MODEL" --effort low --workers 4
done
# Free UW-hosted Qwen 3.6 uses --no-thinking:
uv run --with openai python scripts/run_judge.py results/judge_cases/mix2_test_w60__blue_rules \
    --method all_at_once --method cf_cot --method ranked_audit \
    --provider llmproxy --model internal/Qwen3.6-35B-A3B --no-thinking --workers 4
uv run --with openai python scripts/run_judge.py results/judge_cases/mix2_test_w60_full_clean__blue_rules \
    --method all_at_once --provider llmproxy --model internal/Qwen3.6-35B-A3B --no-thinking --workers 4

# 5. Counterfactual Oracle Audit (concatenate all planted JSONLs into MERGED.jsonl first)
uv run python scripts/audit_llm_with_ced.py results/judge_cases/mix2_test_w60__blue_rules MERGED.jsonl \
    --policy trained --model results/judge_cases/checkpoint --keys 4 --rank-stride 10 --max-cands 6 \
    --out results/judge/runs/mix2_test_w60__blue_rules__ced_audit.jsonl
```

---

## 2. Focused 12-Case High-Harm Ablation Set (`trained_planted_w60`, Table 5)

Cases live in `results/judge/cases/trained_planted_w60*` (`n=12`, IPPO `default_seed42`, seeds `0..3`, `--per-seed 3`, `--min-harm 5.0`, `--rng 0`; all 12 faults clearing the 5-point filter are `bad_block`).

### Logged Files
- **Cases & Views (`results/judge/cases/`):** `trained_planted_w60_full`, `trained_planted_w60__blue_rules`, `trained_planted_w60__blue_norules`, `trained_planted_w60__full_rules`, `trained_planted_w60__full_norules`, and `trained_planted_w60__blue_rules_clean`.
- **Runs (`results/judge/runs/`):**
  - `trained_planted_w60__blue_rules__shapley_L2.jsonl` & `..._clean__shapley_L2.jsonl`
  - `trained_planted_w60__blue_rules__ced.jsonl`
  - `trained_planted_w60__blue_rules__merged_for_audit__ced_audit.jsonl` (228 audited verdicts)
  - Open-weight ablations across `blue_rules` (`all_at_once`, `cf_cot`, `binary_search`), `full_rules` (`all_at_once`), and `blue_norules` (`all_at_once`) for `gemma-4-31b`, `deepseek-v4.1-flash-1017`, `kimi-k3`, and `Qwen3.6-35B-A3B`, plus `blue_rules` + clean twins for all 9 LLMs.

### Exact Reproduction Commands (12-Case Ablation Set)
```bash
uv run python scripts/make_judge_cases.py --policy trained --model results/checkpoints/default_seed42 \
    --seed 0 --seed 1 --seed 2 --seed 3 --per-seed 3 --window 60 --min-harm 5.0 --view full --rng 0 \
    --name trained_planted_w60_full
uv run python scripts/make_case_views.py results/judge/cases/trained_planted_w60_full
uv run python scripts/make_clean_twins.py results/judge/cases/trained_planted_w60__blue_rules \
    --policy trained --model results/checkpoints/default_seed42
```
