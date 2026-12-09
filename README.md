# cc4lab

Counterfactual responsibility attribution among CAGE Challenge 4 blue agents, built on jaxborg.

cc4lab computes exact Shapley values over the 5 blue defenders in CC4 by
branching jaxborg episodes mid-trajectory and replaying them under all 32
coalitions (agents outside the coalition follow a reference policy), with
common random numbers across coalitions.

## Pinned jaxborg

| | |
|---|---|
| Upstream | https://github.com/ITM-Kitware/jaxborg |
| Commit | `b85bc324851808708a597b2bba3a84994ffff7d9` (2026-05-15) |
| Installed as | uv git dependency (`[tool.uv.sources]` in `pyproject.toml`), read-only upstream |

The `rev` in `pyproject.toml` is the single source of truth for the pin;
`uv.lock` records the resolved commit too. `describe_backend()` prints the
commit actually in use at the top of every script (read from the install
metadata; `+dirty` if a local checkout override has uncommitted changes).

## Setup

```bash
uv sync --extra cpu     # macOS / CPU
uv sync --extra cuda    # NVIDIA Linux (unagi)
```

No separate jaxborg clone is needed: uv fetches the pinned commit from GitHub.

Pick exactly one extra; plain `uv sync` can silently fall back to CPU on a GPU
host. Python is pinned to 3.11 to match jaxborg.

`pyproject.toml` pins every package to the version in jaxborg's own
`uv.lock`, because a dependency does not pass its lockfile on and a fresh
resolve drifts (see `NOTES.md`). To bump jaxborg, change `rev` in
`[tool.uv.sources]` to the new full SHA, then regenerate the pins (needs
network; the script fetches jaxborg's `uv.lock` at that rev):

```bash
uv run python scripts/pin_jaxborg_lock.py && uv lock
```

Also update the commit and date in the table above.

## Working with jaxborg's source

The installed package contains only `src/jaxborg`. Its `recipes/`, `scripts/`
(training, eval) and docs are not installed, and `jaxborg.recipe` looks for
`recipes/` relative to the package, so recipes cannot be loaded from a git
install. cc4lab never needs them to run; two cases do:

- **Reading jaxborg code or docs, or training with its recipes as-is.** Keep a
  scratch clone at the pinned commit, outside this repo:

  ```bash
  git clone https://github.com/ITM-Kitware/jaxborg ~/src/jaxborg-ref
  git -C ~/src/jaxborg-ref checkout b85bc324851808708a597b2bba3a84994ffff7d9
  ```

  Train from cc4lab's environment with the clone's trainer script and an
  **absolute** recipe path (recipes are not found by name from a git install).
  Verified on CPU (macOS):

  ```bash
  JAXBORG_EXP_DIR=~/cc4lab-exp uv run python ~/src/jaxborg-ref/scripts/train/algorithms/ippo_jax.py \
      --recipe ~/src/jaxborg-ref/recipes/default.yaml --total-timesteps 500000 --num-envs 8 --tag default_seed42
  ```

  This writes `model_<tag>.safetensors` and `recipe_<tag>.yaml` under
  `$JAXBORG_EXP_DIR/ippo_jax/<tag>/`. MLflow also drops run artifacts in
  `./mlruns` of the launch directory (gitignored here), regardless of `JAXBORG_EXP_DIR`. Measured on CPU: ~74 s one-time compile,
  then ~350 steps/s at 8 envs in a short run. Full 500k-step runs took longer:
  2326 s (~39 min, ~215 steps/s average, alongside test runs) for seed 42, and
  about 78 min each for seeds 43-45 trained three in parallel. Budget 25-40 min
  for one run alone; the recipe's 3M is several hours (48 envs, the recipe
  default, not measured). The recipe notes say returns plateau by ~500k steps,
  but returns fluctuate between checkpoints and differ across seeds, so use the
  final checkpoint and report across seeds (`NOTES.md`, "First trained policy
  and reference comparison" and "Four training seeds").

  Load and check a checkpoint with `cc4lab.policies.loaders.load_policy`, or
  play it (several checkpoints at once are fine) against the baselines (random, sleep, firewall rulebook):

  ```bash
  uv run python scripts/eval_checkpoint.py ~/cc4lab-exp/ippo_jax/default_seed42/model_default_seed42.safetensors
  ```

  Two diagnostics for trained policies: `scripts/action_mix.py` (share of steps per action type,
  per agent) and `scripts/swap_decomposition.py` (an agent's marginal contribution split into LWF, ASF,
  RIA and Restore cost).

  To watch an episode of a trained policy, see "Watching an episode" below.

  Only the `shared` architecture is supported by the loader. The sidecar's
  `git_commit` is the commit of the directory the trainer was launched from
  (not necessarily jaxborg), so record the jaxborg pin yourself next to results.

- **Trying a local change to jaxborg** (jaxborg is read-only upstream; describe
  any change that turns out to be necessary in `NOTES.md`). Layer a local
  checkout over the pinned install without touching `pyproject.toml` or
  `uv.lock`:

  ```bash
  uv run --with-editable ../jaxborg python scripts/spike/branching.py
  ```

  `describe_backend()` then reports that checkout's HEAD, with `+dirty` if it
  has uncommitted changes.

If cc4lab ends up leaning on jaxborg's repo tree, moving to a git submodule
(`git submodule add` at the pinned SHA, `path = "./jaxborg"` in
`[tool.uv.sources]`, point `scripts/pin_jaxborg_lock.py` at the submodule, and
restore the `git -C` commit lookup in `describe_backend()`) is a one-commit change.

## Attribution

`cc4lab.attribution` computes exact Shapley values (`shapley_values`) and the
leave-one-out baseline (`loo_values`) from the 32 coalition values. Coalition
`c` contains agent `i` iff bit `i` of `c` is set (index 0 = all reference
policy, 31 = all actual); `coalition_masks()` gives the masks in that order.
Run the tests (no GPU needed) with:

```bash
uv run pytest
```

The reference agent is the NIST-informed rulebook specified in `RULEBOOK.md`:
`cc4lab.policies.rulebook.make_rulebook(RulebookConfig(...))`, with the evaluated
ladder in `RUNGS` (primary reference **L2** = firewall + Remove flagged hosts; L1
and L5 for sensitivity). `cc4lab.rules.rule_violations` flags rule breaches per
agent and step (omission and commission of the firewall rule, unaddressed
incidents, unjustified Restores). Ladder and violation rates:

```bash
uv run python scripts/reference_ladder.py --seed-start 0 --episodes 32
uv run python scripts/violation_rates.py MODEL.safetensors --rungs L1 L2
```
`cc4lab.rollout.make_coalition_returns_fn` evaluates all coalitions over shared
random keys (`batch_mode`: `map` for CPU, `vmap` for GPU; `cost_mode`: `raw` or
`busy_corrected`, see `NOTES.md`). End to end for one branched episode:

```bash
uv run python scripts/attribute_branch.py MODEL.safetensors --branch-t 250 --keys 4
# or branch around the worst failure window of the observed episode:
uv run python scripts/attribute_branch.py MODEL.safetensors --worst-window 20 --term ria --keys 8
```

Key 0 is the observed episode's own key, so the output has both the realized
(that failure) and the expected (over fresh randomness) attribution. It prints
Shapley values and the leave-one-out baseline with standard errors and checks
efficiency; results are written to `results/attribution/`.
`--reference` (`sleep`, `rulebook`, or a rung such as `L2`; `L5` requires
`--cost-mode busy_corrected`) and `--cost-mode` expose the design choices.
See `NOTES.md`, "Coalition rollouts and the first end-to-end attribution".

### Main attribution run

`scripts/main_attribution.py` runs the attribution over many branches and saves the results in a
form other methods can reuse: by default the four trained checkpoints (seeds 42-45) x episodes 0
and 1 x the worst 20-step failure window, against references L1, L2 and L5, with K = 130.

```bash
uv run python scripts/main_attribution.py --plan-only                      # list the branches
uv run python scripts/main_attribution.py --max-branches 1 --out-dir results/main_run_timing   # time one branch
uv run python scripts/main_attribution.py                                  # the full run (resumable)
```

Episode `N` here is episode `N` of `eval_checkpoint.py`, `violation_rates.py`, `visualize_run.py`
and the judge recorder (keys from `PRNGKey(N)`; `attribute_branch.py` uses another episode key).
Output under `results/main_run/` (`results/` is tracked by git: commit a finished run as
`results/run<YYYYMMDD>/`, as with `results/run20261204/`, and leave scratch output uncommitted):

- `branches/<branch>__<reference>.json`: one self-contained record per branch and reference. It holds
  the full 32 x K coalition values for both cost modes, Shapley and leave-one-out per key, the keys,
  the window and branch step, observed rule-violation counts per agent, and provenance (commits,
  checkpoint sha256). Another attribution method can work from the coalition values alone; one that
  re-simulates has what it needs to replay the branch (same checkpoint, jaxborg pin, CPU).
- `cases/<checkpoint>/`: each branch's span as a natural judge case (`view full`) for `run_judge.py`,
  `make_case_views.py` and `shapley_on_cases.py`.
- `summary.csv`: one row per branch, reference, cost mode and agent (`--summarize-only` rebuilds it).

The script's docstring has the details.

## Watching an episode

`scripts/visualize_run.py` replays one episode and writes it as a self-contained HTML player: a
single file with no external dependencies that opens in any browser and can be shared as is.
Training runs store weights, not episodes, so the script plays the episode again. It uses the same
reset key and step keys as `cc4lab.rollout`, so `--seed N` is the episode that `eval_checkpoint.py`
and `action_mix.py` score as episode N.

```bash
# one episode of a trained run (a run directory holding one model_*.safetensors, searched recursively)
uv run python scripts/visualize_run.py ~/cc4lab-exp/s43 --seed 0

# several episodes; one HTML file each
uv run python scripts/visualize_run.py ~/cc4lab-exp/s43 --seed 0 --seed 1 --seed 2

# a baseline on the same topology and red randomness, for side-by-side comparison
uv run python scripts/visualize_run.py ~/cc4lab-exp/s43 --seed 0 --policy rulebook

# the model file itself, and output somewhere else (results/ is tracked: commit only what you mean to keep)
uv run python scripts/visualize_run.py ~/cc4lab-exp/ippo_jax/default_seed42/model_default_seed42.safetensors \
    --seed 0 --out-dir results/viz
```

| Option | Meaning |
|---|---|
| `RUN` | Run directory (must contain exactly one `model_*.safetensors`) or the `.safetensors` file. |
| `--seed N` | Episode seed; repeat for several episodes (default 0). |
| `--policy` | Who plays blue: `trained` (the run's model, default), `rulebook`, `random` or `sleep`. `rulebook` is the original firewall-only rulebook (R1), not the L2 reference used for attribution. The run's model is still needed for its directory and recipe. |
| `--out-dir` | Output folder (default `<model dir>/viz/`, next to the run it shows). |

Output: `episode_<policy>_seed<N>.html`, about 0.5 MB each. The script prints the episode's team
return. The first episode of a call takes longer while JAX compiles.

In the player:

- **Map:** the subnets with their hosts. Each host is coloured by red's access (clean, user,
  privileged), with rings for red sessions, detected activity and attempted impact. Decoys and
  blocked links are marked, and each blue agent's badge sits on the subnets it defends. Hover a
  host for its details. The legend under the timeline lists every mark.
- **Side panel:** each blue agent's action at this step, decoded to its type and target. Busy agents
  are shown finishing an earlier action. Block/Allow moves that break the mission phase's comms
  policy are in magenta. The panel also shows red agents and a log of recent events.
- **Timeline:** cumulative team return, reward per step, compromised hosts and one row of actions
  per blue agent, over the whole episode. Click or drag on it to jump to a step.
- **Keys:** space plays or pauses; ←/→ step by one (shift: by 10); Home/End go to the first or last
  step. The speed menu sets 2 to 60 steps per second.
- **Links to a step:** add `#t=<step>` to the file's URL (for example `episode_trained_seed0.html#t=250`)
  to open the player at that step.

## LLM judges

An LLM reads the text log of a stretch of an episode and names the agent at fault and the step.
Code is in `src/cc4lab/judge/`; each script's docstring has its usage.

```bash
uv run python scripts/make_judge_cases.py --policy L2 --seed 0 --per-seed 2 --view full --name L2_planted_w60_full
uv run python scripts/make_case_views.py results/judge/cases/L2_planted_w60_full
uv run python scripts/run_judge.py results/judge/cases/L2_planted_w60__blue_rules --method all --method baselines --provider dry
```

## SCM/CED and logged paper results

Layer-2 Structural Causal Model Counterfactual Effect Decomposition (CED) lives in `src/cc4lab/ced.py`,
with evaluation and LLM-oracle audit scripts in `scripts/eval_ced.py`, `scripts/ced_on_cases.py`, and
`scripts/audit_llm_with_ced.py`.

Logged outputs reproducing all paper tables live in `results/ced/` (natural-window mechanisms, Table 3)
and `results/judge/` (64-case mixed-fault benchmark, 12-case open-weight ablations, and 1,930-verdict
counterfactual oracle audit; Tables 4–6). See `results/ced/README.md` and `results/judge/README.md` for
exact reproduction commands, or regenerate all paper tables directly from the saved logs:

```bash
uv run python scripts/summarize_paper_tables.py
```

## Spikes (Milestone 1)

```bash
uv run python scripts/spike/benchmark.py      # throughput vs batch size
uv run python scripts/spike/branching.py      # branch determinism + action timers
uv run python scripts/spike/variance.py       # seed count K, CRN vs independent
uv run python scripts/spike/variance_trained.py MODEL.safetensors  # re-measure K per agent with a trained policy
uv run python scripts/spike/reward_check.py   # team vs per-agent reward, per-zone terms
```

Each writes to `results/spike/`; `variance_trained.py` needs a checkpoint (see above). Findings are logged in `NOTES.md`.

## GPU runs on unagi

- Install with `--extra cuda` from the same lockfile; never copy the venv.
- Confirm `describe_backend()` lists a GPU device.
- GPUs are shared: set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or cap with
  `XLA_PYTHON_CLIENT_MEM_FRACTION`) and retune batch size for 12 GB.
- Rerun `branching.py` on GPU; CPU determinism results do not carry over.
