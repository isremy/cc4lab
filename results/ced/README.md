# Natural-Window SCM/CED Mechanistic Results

Output of `scripts/eval_ced.py` on trained IPPO checkpoint `default_seed42` (in `results/checkpoints/default_seed42/`), jaxborg `b85bc324`, JAX `0.10.0` (CPU, macOS). Reproduces Table 3 of the paper and the 425-intervention natural failure window screening in Section 6.2.

## Contents
- `scan.json`: Candidate-screened single-action TCFE scan over 425 interventions across 4 seeds (`H=50`) around worst natural failure windows.
- `decompose.json`: Full Level-1 (`TCFE`, `tot-ASE`, `SSE`, `r-SSE`) and Level-2a (`ASE-SV`) decompositions (`K=16` CRN keys, `sleep_when_busy` open-loop replay) on contrasting high-leverage natural interventions (`t=408` busy-lock avoidance vs. `t=232` direct state remediation).
- `icc.json`: Level-2b chronological `r-SSE-ICC` temporal harm profiles over five 10-step blocks (`t=153` and `t=232`), including Gini concentration and exact theorem checks.
- `compare.json`: Side-by-side comparison of raw-busy vs. `sleep_when_busy` open-loop replay and flat TCFE vs. CED decomposition.

## Reproduction
```bash
uv run python scripts/eval_ced.py --model results/checkpoints/default_seed42 --out-dir results/ced
```
