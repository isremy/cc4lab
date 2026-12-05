# Main attribution run, 2026-12-04/05

Output of `scripts/main_attribution.py` at cc4lab `ef1288a`, jaxborg `b85bc32`, on CPU (macOS). Findings:
`NOTES.md`, "Main attribution run".

- **Branches:** trained checkpoints seeds 42-45 (500k steps; in `results/checkpoints/`) x episode
  seeds 0 and 1 x the worst 20-step window by total reward; branch 20 steps before the window, evaluate
  through it plus 50 steps (shorter where the episode ends). Episode `N` uses `PRNGKey(N)` for reset and
  step keys, as `eval_checkpoint.py`, `violation_rates.py`, `visualize_run.py` and the judge recorder do.
- **References:** L1, L2, L5 (`RULEBOOK.md`); K = 130 keys, key 0 = the observed episode.
- **Run:** four processes in parallel, one per checkpoint, about 5 h; 24 of 24 files, no replay failures.

Contents:

- `branches/<checkpoint>_ep<N>_w0__<reference>.json` (schema `cc4lab.main_attribution/1`): full 32 x K
  coalition values for both cost modes, Shapley and leave-one-out per key and summarized, the keys,
  window, branch step and span, observed rule-violation counts per agent, provenance. The primary cost
  mode is `raw` for L1 and L2 and `busy_corrected` for L5. The script's docstring documents every field.
- `cases/<checkpoint>/`: each branch's span as a natural judge case (`view full`) with `manifest.json`,
  for `run_judge.py`, `make_case_views.py` and `shapley_on_cases.py --policy trained --model <checkpoint>`.
  Spans are 90 steps except where the episode ends (seed 43 ep 0: 75, seed 44 ep 1: 43).
- `summary.csv`: one row per branch, reference, cost mode and agent.
- `logs/`: `run_s42.log` ... `run_s45.log` are the four processes; `run.log` is a first single-process
  attempt, stopped after its first file (`default_seed42_ep0_w0__L1.json`, kept and reused).

Re-simulating a branch needs the checkpoint, the jaxborg pin and CPU. The checkpoints are in
`results/checkpoints/` (their sha256 match `provenance.checkpoint_sha256` in every record; the records'
`checkpoint` path is where the file lived on the machine that ran it).
