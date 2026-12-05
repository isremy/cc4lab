# NOTES

Findings log. Every **[unverified]** claim from `HANDOFF.md` is resolved here.
jaxborg paths are relative to the root of the jaxborg repo at commit `b85bc32`.

## Milestone 0: scaffold

### Install

- jaxborg extras are `cpu` (`jax[cpu]>=0.7.1`) and `cuda` (`jax[cuda12]>=0.7.1`).
  cc4lab mirrors them as `cpu`/`cuda` and declares them conflicting.
  **Confirmed** (`pyproject.toml` `[project.optional-dependencies]`).
- jaxborg pins Python 3.11.13 (`.python-version`). On 3.14, `ray==2.38.0`
  (via cyborg) has no wheel, so cc4lab pins `==3.11.*` too.
- **A dependency does not pass on its lockfile.** (Found with a path dependency;
  the same holds for a git dependency.) A fresh `uv lock` in
  cc4lab resolved different versions from jaxborg's `uv.lock`:
  - `jaxmarl` (declared as `branch = "main"`) moved from `63226c5` to `d4b185d`.
    The newer `MultiAgentEnv.__init__` sets `self.agents = ["agent_0", ...]`
    after `FsmRedCC4Env` set it, so `FsmRedCC4Env.reset` raised
    `KeyError: 'agent_0'`.
  - `mujoco-mjx` 3.1.3 → 4.0.1, which made `import jaxmarl` fail on macOS
    (`libmujoco.3.1.3.dylib` not loaded).
  - Also `flax` 0.10.4 → 0.12.8, `optax`, `chex`, `jax` 0.10.0 → 0.10.2.
  - Fix: `scripts/pin_jaxborg_lock.py` copies every locked version from
    jaxborg's `uv.lock` (fetched at the pinned rev) into `[tool.uv] constraint-dependencies`. Git URLs
    go to `override-dependencies`. jaxborg's own overrides are repeated by
    hand, because uv honours overrides only in the root project.
    jaxborg's `[tool.uv.sources]` (cyborg, jaxmarl git) *are* honoured
    through the path dependency. After the move to a git source, `uv lock`
    changed no package versions; the root overrides carry those URLs anyway,
    so this does not show whether uv still reads jaxborg's own sources.
  - After the fix, `jax 0.10.0`, `flax 0.10.4`, `mujoco-mjx 3.1.3` and the rest
    match jaxborg's lock exactly.
- **Upstream bug: jaxborg's `cuda` extra installs CPU-only JAX.**
  jaxborg's `override-dependencies = ["jax>=0.7.1", ...]` replaces the
  whole `jax[cuda12]>=0.7.1` requirement, extras included. jaxborg's own
  `uv.lock` has no `jax-cuda12-plugin`, so `uv sync --extra cuda` in jaxborg
  gives `CpuDevice` on GPU hosts. Reproduced in a two-line probe project:
  adding the override drops `jax-cuda12-plugin` from the lock. cc4lab works
  around it by requiring `jax-cuda12-plugin[with-cuda]==0.10.0` (Linux only)
  in its own `cuda` extra. This is worth reporting upstream (Nam's call). The
  unagi `jax.devices()` check is still required.
- **[unverified] install via `uv sync --extra cpu` / `--extra cuda`: confirmed
  for `cpu`; `cuda` was corrected as above.** It was locked but not run on a
  GPU here.
- No jaxborg files were modified.
- **Dependency layout: git source, not a sibling path.** jaxborg is a uv git
  dependency pinned by `rev` in `pyproject.toml` (previously an editable
  `../jaxborg` path). Reasons: the pin lives in code and `uv.lock` instead of
  README prose, and no second clone is needed on a fresh machine or on unagi.
  Trade-off: only `src/jaxborg` is installed, so jaxborg's `recipes/` and
  `scripts/` need a separate clone (see README, "Working with jaxborg's
  source"). Switching to a submodule later is a one-commit change.

### Interfaces the code depends on

- Env: `jaxborg.parity.fsm_red_env.FsmRedCC4Env` (built through
  `jaxborg.evaluation.jax_env_factory.make_jax_env(CC4_STOCK)`). This is the
  blue-only env; red actions come from the internal FSM selector.
  `ScenarioEnv` (`src/jaxborg/env.py`) takes red actions as inputs and is not
  used directly.
- cc4lab calls `step_env`, not `step`: `step` auto-resets on `done` and
  builds a fresh reset state every step, which we never need.
- **[unverified] obs dim 210, action dim 242, agents 0–3 zero-padded with
  masking: confirmed.** Obs = 1 (mission phase) + up to 3 subnet blocks × 59
  + 4 × 8 message floats (`src/jaxborg/observations.py`). Agents 0–3 fill one
  subnet block, then messages, then zeros. Action = 2 + 4 × 48 host-slot
  actions + 2 × 24 traffic slots = 242 (`actions/action_defs.py`). The
  mask is static per topology and ignores busy state (`actions/masking.py`).
- **[unverified] one shared actor-critic for all 5 agents: confirmed as the
  default** (`recipes/default.yaml` `arch.name: shared`;
  `policies/shared_actor_critic.py`). `separate` and `per_agent` archs also exist.
- **Messages are always zero.** `state.messages` is created in `state.py`
  and read in `observations.py`, but no action writes to it. The 32 message
  dims carry no information in jaxborg.
- **No trained checkpoint ships with jaxborg.** Spikes use `random_valid`.
- Action durations match the handoff: Sleep 1, Monitor 1, Analyse 2,
  Remove 3, Restore 5, Decoy 2, Block 1, Allow 1
  (`actions/encoding.py` `BLUE_ACTION_DURATIONS`).
- **Milestone 2 caveat on busy agents:** while an agent is busy, its
  submitted action is ignored (`actions/duration.py`
  `process_blue_with_duration`). But `compute_reward_breakdown` charges −1
  for every *submitted* Restore, even on busy ticks (`rewards.py:59-69`,
  intentional CybORG parity). Coalition masking changes which action is
  submitted, so it can change action cost on busy ticks with no effect on
  the env.

## Milestone 1: feasibility spike

All runs: macOS, CPU backend (`cpu:0`), jax 0.10.0, jaxborg `b85bc32`,
blue policy `random_valid`. Raw output is in `results/spike/` (untracked at the time; `results/` was gitignored until 2026-12-05);
rerun with `uv run python scripts/spike/<name>.py`.

### 1. Throughput (`benchmark.py`)

500-step rollouts. steps/s excludes compile and reset.

| engine | batch | compile (s) | run (s) | steps/s |
|---|---|---|---|---|
| jaxborg, no vmap | 1 | 14.5 | 0.76 | **657** |
| jaxborg, vmap | 1 | 334.9 | 5.82 | 86 |
| jaxborg, vmap | 32 | 42.1 | 26.10 | 613 |
| jaxborg, vmap | 1024 | 49.7 | 1815.96 | 282 |
| CybORG `EnterpriseMAE`, 1 process | 1 | (setup 0.09) | 6.74 | 74 |

- **On CPU, vmap hurts.** Under `vmap`, `lax.cond` becomes `select`, so every
  branch of jaxborg's action and red-FSM dispatch runs for every env. One
  episode without vmap runs ~8× faster than vmapped batch 1. Batch 1024
  gets *less* total throughput than batch 32. Compile time also blows up
  (335 s vmapped vs 14.5 s unbatched). The no-vmap row is in
  `benchmark_novmap.json`.
- On CPU, the efficient layout is `lax.map` (sequential, real branches)
  inside each process, plus process-level parallelism. GPU is untested here.
  There, vmap should still win (jaxborg's README reports 2,512 steps/s
  at 1024 envs on an A6000), and unagi must measure it.
- **[unverified] "CybORG ~7 steps/s per process": corrected.** On this
  machine, one CybORG process with random-valid actions runs **74 steps/s**.
  The ~7 figure was 332/48 from jaxborg's PPO training runs, which include
  learner overhead and 48-way contention. jaxborg without vmap is still ~9×
  faster per process. The handoff's case for jaxborg holds (branching
  matters more than speed), but the speed gap on CPU is ~9×, not ~100×.

### 2. Branch determinism (`branching.py`): **PASS**

At t = 100 and t = 250, all of these hold bitwise (structure, dtype, shape, bytes):
- the prefix equals the first t steps of the full run;
- two continuations from a copied state with the same key give identical
  actions, rewards, and final `EnvState`;
- the branched continuation **replays the unbranched run** exactly,
  including the final state. The key schedule depends only on
  `(episode_key, state.time)`, so the copy loses nothing;
- a different key changes actions and rewards. The first divergence is at
  the branch step.

In-progress timers live in `SimulatorState` (`src/jaxborg/state.py`):
`blue_pending_ticks`, `blue_pending_action` (per blue agent), and
`red_pending_ticks`, `red_pending_action`, `red_pending_key` (per red agent).
The logic is in `actions/duration.py` `process_blue_with_duration`. The copy
(`jax.tree.map(jnp.copy, state)`) carries them. Timer probe at t = 100:
`blue_pending_ticks = [1,1,1,0,4]`. Changing a busy agent's submitted
action (Sleep vs BlockTraffic) leaves the next state bitwise identical.
Changing the idle agent's action changes `blocked_zones` and
`blue_pending_action`.

### 3. Seed count K (`variance.py`)

Per-episode σ of total return (100 full episodes):
- independent topologies: σ = **966** (mean −5105);
- one fixed topology, different episode keys: σ = **630** (mean −4298).

σ of D = V(all actual) − V(agent 0 → always-Sleep), from t = 250 to 500,
256 keys at each of 4 branch states (distinct topologies and prefixes):

| base | mean D | σ_D CRN | σ_D indep | corr(V_all, V_swap) CRN |
|---|---|---|---|---|
| 0 | 485.7 | 155.9 | 713.0 | 0.944 |
| 1 | 79.6 | 237.8 | 443.6 | 0.735 |
| 2 | 191.4 | 222.7 | 426.0 | 0.723 |
| 3 | 71.9 | 167.9 | 499.6 | 0.894 |
| pooled | | **199.2** | **533.0** | |

CRN cuts variance by **7.2×**. Recommended K for 2·σ_D/√K ≤ 50:

| | pooled σ | worst base |
|---|---|---|
| CRN | **K = 64** | K = 91 |
| independent | K = 455 | K = 814 |

Caveats: the "actual" policy is random-valid, not trained. A trained policy
is less noisy per action but may make agent-0 effects larger, so K must be
rechecked once a real policy exists. Here agent 0 → Sleep *raises* return
in every base, because random blue Restores cost −1 each.

Cost at K = 64: one branch point is 32 coalitions × 64 × 250 steps =
512k steps, about 13 min on one CPU core at 657 steps/s.

### 4. Reward structure (`reward_check.py`): **PASS**

- **One shared team reward.** All 5 blue agents get the same scalar every
  step (spread 0.0). `env.py:491-497` assigns one value to every blue
  agent. `fsm_red_env.py`'s post-step update touches only FSM fields.
- **Per-zone components are recoverable** from state, with no jaxborg changes.
  `const.phase_rewards[mission_phase]` gives the (subnet, [LWF, ASF, RIA])
  weights, and `green_lwf_this_step`, `green_asf_this_step`,
  `red_impact_attempted` give the per-host flags. Grouping by
  `const.host_subnet` (masked by `host_active`) rebuilds `info`'s
  `reward_lwf/asf/ria` and the total with max error 0.0. This is the same
  formula as `rewards.py` `compute_reward_breakdown`.
- Action cost is per agent (−1 per submitted Restore), so it can be
  attributed directly. Episode example: [−73, −78, −79, −54, −92].
- Subnet ownership (`const.blue_agent_subnets`): blue_0 RESTRICTED_ZONE_A,
  blue_1 OPERATIONAL_ZONE_A, blue_2 RESTRICTED_ZONE_B, blue_3
  OPERATIONAL_ZONE_B, blue_4 ADMIN/OFFICE/PUBLIC_ACCESS. No one owns
  CONTRACTOR_NETWORK or INTERNET.

## Spike verdict

**Go**, with one design change for CPU.

- **Throughput:** jaxborg runs 657 steps/s per CPU process without vmap
  (613 at vmap 32, 282 at vmap 1024). CybORG runs 74. GPU is unmeasured.
- **Branching: PASS** at t = 100 and 250. Continuations are bitwise
  reproducible and replay the unbranched run. Timers are carried in
  `SimulatorState.{blue,red}_pending_*`.
- **Recommended K = 64 under CRN** (91 for the worst branch state; 455
  without CRN). Use CRN.
- **Reward:** one shared team scalar. Per-subnet LWF/ASF/RIA and per-agent
  Restore cost can be rebuilt exactly from state.
- **[unverified] claims:**
  - obs dim 210, action dim 242, agents 0–3 zero-padded with masking: **confirmed**.
  - one shared actor-critic for all 5 agents: **confirmed** as the
    default arch (others exist).
  - `uv sync --extra cpu`: **confirmed**. `uv sync --extra cuda`:
    **corrected**, because jaxborg's override drops the CUDA plugin. cc4lab adds
    `jax-cuda12-plugin` itself; still unchecked on a GPU host.
  - CybORG ~7 steps/s per process: **corrected** to 74 measured
    (single process, random policy).
- **Change for Milestone 2:** the handoff's "32×K rollouts in one vmap call"
  is right for GPU but ~8× slow on CPU. `rollout.py` should take a
  `batch_mode` (`vmap` | `map`) so each backend can use its fast path.

## Training and checkpoint loading (after the git-source move)

- **Training runs on CPU with jaxborg's own trainer**, launched from cc4lab's
  environment: `ippo_jax.py` from a scratch clone plus an absolute recipe path
  (`recipe.py` resolves `recipes/` relative to the package, so name lookup fails
  under a git install). 12k steps, 8 envs: compile 73.7 s, then 357 and 342
  steps/s (learner included). Extrapolation, not measured: 500k steps about 25 min,
  3M about 2.5 h. 48 envs (recipe default) may differ in both compile and speed.
- **Checkpoints load into cc4lab from the installed package alone**
  (`policies/loaders.py`: `safetensors` file + `recipe_<tag>.yaml` sidecar). Tested
  with a unit test (matches a manual `apply` plus per-key `categorical`, respects masks,
  each agent uses only its own key) and with a real 12k-step checkpoint played
  for full episodes (`scripts/eval_checkpoint.py`). Shared arch only.
- The smoke checkpoint is near random-level (mean return -5069 vs -4508
  random_valid, n=4, noisy), as expected at 12k steps. No claim about trained-policy
  quality yet.
- **Sidecar caveat:** `write_sidecar` records `git rev-parse HEAD` of the launch
  directory, which is cc4lab's commit when training runs from here, not jaxborg's.
- The loader samples with one key per agent; the trainer uses one key per flattened batch.
  Same distribution, different random streams.

## Milestone 2 progress

- **Done: exact Shapley and leave-one-out** (`attribution/shapley.py`, `attribution/loo.py`),
  tested without any simulator (`tests/test_attribution.py`, 14 tests). Shapley is
  checked against closed forms (two-player asymmetric, additive, symmetric,
  3-player majority), the null-player and efficiency axioms, and an independent
  brute force over all 120 player orderings. Both take `values` of shape
  `(32, *batch)` and return `(5, *batch)`; they are jit-friendly.
- **Coalition index convention** (documented in `attribution/__init__.py`; the rollout
  code must use it): coalition `c` contains agent `i` iff bit `i` of `c` is set, so index 0 is
  the empty coalition (all reference) and 31 is the full coalition (all actual).
  `coalition_masks()` returns the `(32, 5)` bool masks in index order.
- Leave-one-out misses redundancy: if any 2 of 3 agents suffice, every agent
  scores 0, while Shapley gives each 1/3 (tested).
- **Done: rulebook reference agent and violation flags** (`policies/rulebook.py`,
  `rules.py`; `tests/test_rulebook.py`, 4 tests). First rule only: the firewall
  matches the mission phase's communication policy for each subnet the agent observes.
  - It is a pure function of `obs` and `masks`. The obs holds, per observed subnet,
    a one-hot, a `blocked` row and a `comms` row in CybORG subnet order
    (`observations.py`). `comms_policy` is "True = not connected" (`state.py:43`);
    `blocked_zones[dst, src]` is what Block/AllowTraffic write (`actions/blue_traffic.py`).
    A mismatch is fixed with BlockTrafficZone (policy blocked, firewall open) or
    AllowTrafficZone (the reverse). Action indices follow `encode_blue_action`:
    the destination slot is the observation block slot, and the source offset skips the destination.
  - **Trap: the comms-policy diagonal is `True` for every subnet** (a subnet toward
    itself is "not connected"). The rule must exclude `src == dst`, or it would try to
    "fix" a nonexistent link forever.
  - It fixes one mismatch per step (first in slot, column order), only if the action is
    valid under the mask, else it submits `default_action` (Sleep; `make_firewall_rulebook`
    takes another, e.g. Monitor). Sleep vs Monitor is not decided; it does not change
    this rule's behaviour but may matter once more rules exist.
  - Starting states are far out of compliance (e.g. agent 1 has 7 mismatches in phase 0),
    and from a fresh episode the rulebook reaches full compliance within 25 steps and
    re-adapts after a phase change (tested). The first-action test uses jaxborg's own
    encoder as an independent oracle; a Block/Allow swap mutation makes it fail.
  - **The rulebook never emits Restore**, so the busy-agent action-cost caveat above
    does not apply to it: a busy agent re-submitting a Block/Allow is ignored and costs nothing.
  - `rules.firewall_violations(obs, actions, masks=None, busy=None)` returns
    `firewall_mismatch` (state: the obs shows a disagreement) and `firewall_unaddressed`
    (mismatch present and the chosen action fixes none). Observations do not say whether
    an agent is busy, so pass `busy = blue_pending_ticks > 0` to exempt busy agents.
    Any fixing action counts as addressing; it does not demand the rulebook's order.
- **Not started, deferred by Nam (2026-11-11):**
  1. Train a real blue policy (500k steps, ~25 min on this CPU) and re-measure K.
  2. Busy-tick action-cost semantics for coalition masking (see "Milestone 2 caveat
     on busy agents" above). Decide before `rollout.py`; proposed default is to count
     the raw submitted cost and keep it switchable.
  3. How branch points (which failures, which step) are chosen; ties into the
     ex-ante vs ex-post decision.
  (Item 2 now has a switch, below; items 1 and 3 are still open.)

## First trained policy and reference comparison

- **Run:** jaxborg recipe `default.yaml` (IPPO, `shared` arch), seed 42, 500k steps, 8 envs
  (the recipe's default is 48), jaxborg `b85bc324`. 2326 s wall, 215 steps/s average (slowed by
  concurrent test runs). Launched from a non-git directory, so the sidecar's `git_commit` is
  empty; the pin above is the record. Artifacts are outside the repo, in
  `~/cc4lab-exp/ippo_jax/default_seed42/` (final `model_default_seed42.safetensors` +
  sidecar, checkpoints at 200k and 400k, `metrics.jsonl`).
- **Training curve** (`train_episode_reward_mean`, one noisy batch per update): -5252 at
  update 1, -1678 at 204k steps, -2192 at 304k, -2765 at 404k, -2568 at 500k.
- **Evaluation** (`scripts/eval_checkpoint.py`, 32 full episodes, the same seeds 0-31 and topologies
  for every policy, mean +/- standard error):

  | policy | mean return |
  |---|---|
  | trained, 200k steps | -2055 +/- 112 |
  | trained, 400k steps | -2774 +/- 159 |
  | **trained, 500k (final)** | **-2265 +/- 135** |
  | firewall_rulebook | -6262 +/- 209 |
  | random_valid | -5037 +/- 157 |
  | always_sleep | -6260 +/- 208 |

- **Reading it.** The trained policy is far better than random and sleep. Performance fluctuates
  across training: 200k vs 400k differ significantly (720 +/- 194); final vs 200k does not
  (210 +/- 175). The final checkpoint is the one to use: choosing the best of three on
  the same eval seeds would bias it. The recipe notes report -1998 +/- 118 at 3M steps, but that is a
  training metric over 3 seeds with a different budget, so this is a rough comparison, not a
  replication. This is **one training seed**; seed-to-seed spread is unknown.
- **Finding: the firewall-only rulebook is indistinguishable from doing nothing.** -6262 +/- 209
  vs -6260 +/- 208 for always_sleep at n=32. It does act: paired on 6 episodes, the final firewall differs
  in 28 cells and per-step rewards differ on 80-160 of 500 steps, but the per-episode
  return difference ranges -164 to +109 (mean about -1) against episode totals of -5000 to -10000, so
  enforcing the comms policy has no systematic effect on return. Consequence: with
  only this rule, "agent i follows the reference" is value-equivalent to "agent i sleeps", so
  marginal contributions measured against it cannot be told apart from those measured against Sleep.
  Whether that is acceptable depends on which further rules the team adds (their decision).
  Why the rule has so little effect was not investigated.
- **Not yet done:** re-measure K with this policy (the spike's K = 64 used random policies).

## Coalition rollouts and the first end-to-end attribution

- **Done: coalition-masked rollouts** (`rollout.make_coalition_returns_fn`, `tests/test_coalitions.py`).
  `(state, keys (K, 2), masks (C, 5)) -> returns (C, K)`: agent i in a coalition follows the actual
  policy, the rest the reference; every coalition shares the K keys (CRN) and each agent
  is evaluated with its own key. Tested: the full/empty coalitions equal plain single-policy
  rollouts exactly, a mixed coalition equals a hand-composed policy, and Shapley efficiency holds on
  real rollouts. `batch_mode` is `map` (default, sequential, fast on CPU) or `vmap` (intended for
  GPU); a `map`/`vmap` agreement test exists but is opt-in (`CC4LAB_SLOW=1`) because vmap compiles
  for minutes on CPU, and it has not been run.
- **Busy-tick cost is now a switch, not a decision** (`cost_mode`): `raw` (default; jaxborg's
  reward as reported, -1 per submitted Restore even when the agent is busy and the env ignores it)
  or `busy_corrected` (refund those). `Trajectory` gained a `busy` field (agent mid-action before
  the step) and `ignored_restore_count`; a test checks the refund equals exactly the ignored Restores.
- **First end-to-end run** (`scripts/attribute_branch.py`): trained policy (final 500k checkpoint),
  episode seed 0, branched at t = 250, reference = Sleep, K = 4, all 32 coalitions.
  Shapley efficiency error 1.2e-4. One episode, one branch, K = 4: this shows the pipeline
  works, not what the numbers mean.

  | agent | Shapley, raw | Shapley, busy_corrected | leave-one-out, raw |
  |---|---|---|---|
  | 0 | -413 +/- 45 | -396 +/- 43 | -385 +/- 57 |
  | 1 | 361 +/- 61 | 376 +/- 60 | 361 +/- 54 |
  | 2 | 38 +/- 46 | 46 +/- 47 | 51 +/- 49 |
  | 3 | 1215 +/- 233 | 1230 +/- 234 | 1227 +/- 234 |
  | 4 | -61 +/- 30 | -42 +/- 30 | -48 +/- 24 |

  v(all actual) = -2703.5 (raw) or -2628.5 (corrected); v(none) = -3843.0.
- **How much the cost choice matters here:** the corrected values differ by 9 to 19 points per
  agent (75 points in total, exactly the refund for ignored Restores), against effects of hundreds.
  It does not change the ranking, and agent 0's negative value persists, so that is not a
  cost artifact. At the 50-point resolution used for K, though, 15-20 points is not nothing.
  Evidence from one branch only.
- Leave-one-out and Shapley agree closely here (no strong redundancy at this branch); the
  difference between them is within the standard errors.

## Branch points

- **What failures look like** (16 full episodes, trained policy, seeds 0-15): every episode has red
  impact; it hits on 46-137 of 500 steps in 43-115 separate bursts, first at step 3-66 (median 13.5).
  Green local-work failure is usually the largest cost (about -200 to -2000 per episode), then
  access-service failure, with red impact the smallest (about -140 to -630). Phase boundaries are at
  steps 167 and 334 in every episode. So failures are a continuous stream of penalties, not rare
  events, and "branch before the first impact" would pick step 0-20 almost every time.
- **Design: a failure is a window** (`cc4lab/failures.py`, `tests/test_failures.py`, 7 tests).
  `observed_profile` replays an episode and splits the reward by subnet and term (LWF, ASF, RIA; same
  decomposition as spike 4, excludes Restore cost). `find_windows(profile, W, n, term)` ranks
  non-overlapping worst windows of W steps, for the total or one term. `plan` branches `lookback`
  steps before the window and evaluates through it plus `tail` steps, so the horizon is bounded
  instead of running to the episode end (a shorter horizon should also lower the variance of v(S);
  not yet measured).
- **Realized vs expected (my reading of the ex-post / ex-ante choice; confirm with the team).**
  Key 0 of the K shared keys is the observed episode's own key, so the all-actual coalition replays
  the observed failure exactly (tested; and the script's replay check matched to the digit:
  -950.0 vs -950.0). Shapley for key 0 is the *realized* attribution of this specific failure;
  the mean over keys is the *expected* attribution from the branch state, which does not condition on
  the failure happening. They can differ in sign (below).
- **CLI:** `scripts/attribute_branch.py --worst-window W [--rank R] [--term total|lwf|asf|ria]
  [--lookback L] [--tail T]`, or `--branch-t T [--horizon H]` for a fixed step.
- **First run** (episode seed 0, W = 20, `--term ria`, lookback 20, tail 50, reference Sleep, raw
  cost, K = 4): window steps 232-251, mostly OPERATIONAL_ZONE_A red impact, reward -42 over the window;
  branched at 212, 90 steps. Efficiency error 2.3e-5.

  | agent | Shapley realized (key 0) | Shapley expected (mean +/- SE) |
  |---|---|---|
  | 0 | -8 | -31 +/- 23 |
  | 1 | -28 | +36 +/- 32 |
  | 2 | -8 | -14 +/- 3 |
  | 3 | -3 | +3 +/- 5 |
  | 4 | -1 | -11 +/- 4 |

  Values are tens of points with standard errors of similar size, and the window itself is only
  -42 of a -950 horizon, so at K = 4 this demonstrates the mechanism, not a finding.
- **Caveats, not yet measured:** the window is selected on the observed trajectory, so fresh-key
  replays of that branch will tend to look less bad than the observed failure (selection effect);
  the realized column is the one that is exact. `W = 20`, `lookback = 20`, `tail = 50` are
  placeholders, not tuned.
- **Still the team's call:** which failures to analyse (the handoff's planted-negligence scenarios,
  e.g. Restore on an Operational Zone A server in phase 2A with vs without red present, would
  replace automatic selection with a chosen step and horizon, which `--branch-t/--horizon` already
  supports), and the lookback, tail and term to use.

## K re-measured with the trained policy

`scripts/spike/variance_trained.py` (final 500k checkpoint, reference Sleep, branch at t = 250 so the
horizon is 250 steps, 4 bases = distinct topologies and prefixes, 128 keys per coalition per base, 100
episodes for the per-episode spread). Raw output is in `~/cc4lab-exp/results/variance_trained.json`
(outside the repo). The criterion is the spike's: 2 * sigma_D / sqrt(K) <= 50 points.

- **Per-episode return spread** (trained policy): sigma 700 over independent topologies (mean -2356),
  544 on one fixed topology (mean -2180). Spike with random policies: 966 and 630.
- **sigma_D under CRN, per agent** (pooled over the 4 bases), and the K it implies:

  | agent | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | sigma_D | 200 | 192 | 149 | 281 | 123 |
  | K | 64 | 59 | 36 | 127 | 25 |

  **Recommended K = 127 with CRN** (set by agent 3, the agent whose swap matters most), and 274 for the
  worst single base (agent 3, sigma 413). The spike's K = 64 used random policies and agent 0 only;
  agent 0 alone still gives 64 here, but other agents are noisier.
- **CRN helps less than in the spike:** for agent 0, independent keys give sigma 445 vs 200 with CRN, a
  variance reduction of 5.0x (spike: 7.2x). Without CRN the required K would be about 5x larger.
- **Cost:** one branch point is 32 coalitions x K x horizon steps. At K = 127 and 250 steps that is
  about 1.0M steps (roughly half an hour on one CPU core at the ~600 steps/s measured in the spike, not
  re-timed with the trained policy). With the ~90-step horizons that window branching uses (below), it
  should be about a third of that. How sigma_D scales with horizon is **not measured**.
- **Observation, one policy and four bases:** the mean difference D (all actual minus agent i swapped to
  Sleep) is consistently negative for agents 0 (-285, -200, +5, -333) and 4 (-156, -98, -105, -160),
  and large and positive for agent 3 (+109 to +909). So at these states the trained agents 0 and 4 do worse
  than sleeping, in line with the first attribution run. Possible reasons are the single 500k-step seed, a
  weak policy for those agents, or Sleep being an odd reference; busy-tick cost does not explain it (it moved
  values only 9-19 points). Not investigated.

## Four training seeds

Seeds 43, 44 and 45 were trained with the same recipe as seed 42 (`default.yaml`, 500k steps, 8 envs); the
three ran in parallel, about 78 min each. Final training reward (one noisy batch): -2615, -2563, -2231
(seed 42: -2568). Models are in `~/cc4lab-exp/{ippo_jax/default_seed42,s43,s44,s45}`; raw results and logs
in `~/cc4lab-exp/results/` (outside the repo).

- **Evaluation** (`scripts/eval_checkpoint.py`, the same 32 episodes for every policy, mean +/- SE):

  | policy | mean return |
  |---|---|
  | seed 42 | -2265 +/- 135 |
  | seed 43 | -2683 +/- 148 |
  | seed 44 | -2163 +/- 130 |
  | seed 45 | -2091 +/- 135 |
  | random_valid | -5037 +/- 157 |
  | always_sleep | -6260 +/- 208 |

  All four are far better than the baselines, but they differ from each other by up to 592 points
  (seed 43 vs 45, about 3 standard errors unpaired); seed-to-seed standard deviation is about 265. An
  attribution result describes one specific policy, and policy variability is comparable to some of the
  effects measured, so final results should be reported across seeds or the chosen policy justified.
- **Per-agent swap to Sleep** (`variance_trained.py`, 4 bases, keys per base 128 for seed 42 and 32 for the
  others; mean D = all actual minus agent i swapped, +/- SE from the CRN spread over keys):

  | seed | agent 0 | agent 1 | agent 2 | agent 3 | agent 4 |
  |---|---|---|---|---|---|
  | 42 | -204 +/- 9 | 335 +/- 8 | 187 +/- 7 | 536 +/- 12 | -130 +/- 5 |
  | 43 | 44 +/- 16 | 71 +/- 9 | 149 +/- 13 | 576 +/- 25 | -189 +/- 9 |
  | 44 | 112 +/- 9 | 87 +/- 7 | 138 +/- 8 | 274 +/- 24 | -345 +/- 15 |
  | 45 | 87 +/- 11 | 138 +/- 9 | 168 +/- 9 | 990 +/- 33 | -232 +/- 17 |

  These SEs only cover key sampling at 4 branch states; per-base values vary by hundreds, so they do not
  express uncertainty about behavior in general.
  - **Agent 4 is worse than Sleep in all four seeds and in all 16 (seed, base) cells** (-98 to -445):
    a pattern, not a seed quirk.
  - **Agent 0's negative value was specific to seed 42**: positive for seeds 43-45, and its sign varies by base.
  - Agent 3 is the most valuable agent in every seed (+274 to +990); agents 1 and 2 are positive throughout.
- **K by policy** (CRN, pooled, max over agents): 127 (seed 42), 126, 115, 220. Seeds 43-45 used only 32
  keys, so their sigma (and K, which goes with sigma squared) is uncertain by perhaps 25%. A working K of
  about 130 holds for most policies; budget up to about 220.
- **The trained policies are barely sharper than random.** Sleep plus Monitor is under about 5% of steps
  for every agent, and the action mix stays near uniform over valid actions (`scripts/action_mix.py`; recipe
  entropy about 3.84 against a maximum near 5.5). Agent 4 restores 11.7 / 13.2 / 15.2 / 13.5% of its steps
  (seeds 42-45), the most of any agent in seeds 43-45.
- **Why agent 4 loses to Sleep** (`scripts/swap_decomposition.py`, 3 bases x 16 keys, D split by reward term):

  | seed | agent 4: LWF | ASF | RIA | restore cost | total D |
  |---|---|---|---|---|---|
  | 42 | +11 | -103 | +3 | -27 | -116 |
  | 43 | +11 | -164 | +4 | -31 | -180 |
  | 44 | +8 | -338 | +6 | -28 | -353 |
  | 45 | +20 | -224 | +7 | -33 | -230 |

  The harm is almost entirely **ASF** (green access-service failure); Restore cost is only 27-33 points
  (8-29% of the total). Across the four seeds the ASF harm ranks in the same order as agent 4's Restore share
  (-103, -164, -224, -338 vs 11.7, 13.2, 13.5, 15.2%), which is suggestive but four points; **which action
  type causes it was not tested.** For agent 0 the same split gives LWF +61 to +141 (helpful) in every seed
  and ASF -173 to +1, so its net sign depends on the seed.
- **Not investigated:** the cause of agent 4's ASF harm; whether the recipe's full 3M steps (about 8 h per
  run at this speed, with 48 envs) would change the picture. These policies used a sixth of that budget.


## Why agent 4 loses to Sleep: policy-violating Blocks

Two scripts, same branch states and shared keys as `swap_decomposition.py` (branch at t = 250, 3 bases x 16
keys, all four seeds). Raw output: `~/cc4lab-exp/results/action_type_swap.{log,json}` and
`block_compliance.{log,json}`. Check: the "everything -> Sleep" row reproduces `swap_decomposition`'s D exactly
in every seed (-116 / -180 / -353 / -230), and "all Blocks -> Sleep" is identical in both scripts.

- **By action type** (`scripts/action_type_swap.py`; D = V(actual) - V(variant), +/- SE of total):

  | seed | everything -> Sleep | remove Block | only Block | remove Allow | remove Restore | remove Analyse / Remove / Decoy |
  |---|---|---|---|---|---|---|
  | 42 | -116 +/- 18 | -124 +/- 17 | -332 | +52 | +15 | +20 / +9 / +26 |
  | 43 | -180 +/- 15 | -173 +/- 15 | -316 | +38 | +16 | +7 / +16 / -6 |
  | 44 | -353 +/- 28 | -349 +/- 27 | -560 | +53 | +42 | +27 / +9 / +4 |
  | 45 | -230 +/- 25 | -224 +/- 26 | -440 | +19 | +22 | +25 / +3 / +23 |

  ("only X": agent 4 keeps only its X actions, Sleep otherwise, compared with always Sleep.) Blocks account for
  all of agent 4's net harm, almost entirely through ASF. Its Allows partly undo it (Blocks alone cost 316-560).
  Restore is about neutral (-27 to -33 action cost, +33 to +62 ASF). Analyse, Remove and Decoy are small positives.
  The seed with the most harm (44) is the one that Blocks most (18.9 per 100 steps vs 10.5-11.3); the
  Restore-share correlation suggested above was the wrong lead. The ASF harm lands on other zones too
  (e.g. Restricted Zones A/B), not only agent 4's own. Effects are not additive (the "remove" rows do not sum
  to the total; Block and Allow interact). Removing Blocks frees agent 4's time but its other action rates barely
  change (it sleeps instead), so the busy-time confound is small here.
- **By policy compliance** (`scripts/block_compliance.py`, `cc4lab.rules.traffic_action_kind`): a Block is
  *violating* if the phase's communication policy says the link should stay open, *compliant* if it says
  blocked, *redundant* if the link is already blocked.

  | seed | violating Blocks -> Sleep | all Blocks -> Sleep | compliant Blocks -> Sleep | agent 4 violating Blocks / 100 steps (other agents) |
  |---|---|---|---|---|
  | 42 | -124 +/- 17 | -124 | -9 +/- 13 | 2.1 (0.0-0.9) |
  | 43 | -174 +/- 15 | -173 | -51 +/- 16 | 2.0 (0.0-0.8) |
  | 44 | -348 +/- 27 | -349 | +4 +/- 15 | 2.0 (0.0-0.4) |
  | 45 | -223 +/- 26 | -224 | +100 +/- 25 | 1.4 (0.1-0.4) |

  **Agent 4's harm is entirely its policy-violating Blocks** (about 2 per 100 steps, more than any other agent
  in every seed). Redundant Blocks change nothing (exactly 0, as expected). Compliant Blocks are mixed (-51 to
  +100). So *violating* the communication policy is costly while *enforcing* it is worth about nothing, which
  is consistent with the firewall-only rulebook scoring the same as Sleep. Counts are over 8 full episodes.
- **Caveats:** one branch time (t = 250), 3 bases, 16 keys; the SEs cover key sampling only.

## NIST-informed reference ladder and rule-violation rates

Spec: `RULEBOOK.md` (R1 Firewall = PR.IR-01, R2 Remove = RS.MI-02, R4 Restore = RC.RP-02; R3 Contain
dropped, §12 there). Code: `policies/rulebook.py` (`RulebookConfig`, `make_rulebook`, `RUNGS`),
`rules.py` (`rule_violations`), `scripts/reference_ladder.py`, `scripts/violation_rates.py`. Raw output:
`~/cc4lab-exp/results/reference_ladder_seeds{1000,0}.{log,json}`, `violation_rates.{log,json}`.

- **Ladder** (full episodes, mean +/- SE, paired differences on the same seeds; L5 under busy_corrected,
  the rest raw; L0 = always Sleep):

  | rung | config | selection seeds 1000-1031 | evaluation seeds 0-31 | eval: rung - L1 (paired) |
  |---|---|---|---|---|
  | L0 | always Sleep | -6171 +/- 250 | -6260 +/- 212 | +2 +/- 20 |
  | L1 | firewall only | -6143 +/- 248 | -6262 +/- 212 | |
  | **L2** | **L1 + Remove flagged host** | **-3240 +/- 173** | **-3319 +/- 151** | **+2942 +/- 197** |
  | L3 | L2, idle = Monitor | -3240 +/- 173 | -3319 +/- 151 | identical to L2 |
  | L5 | L2 + Restore escalation p = 0.25 | -2784 +/- 161 | -2859 +/- 137 | +3403 +/- 203 (L5 - L2: +460 +/- 116) |
  | L2-respond-first | R2 before R1 | -3217 +/- 169 | -3315 +/- 151 | (- L2: +5 +/- 6) |

  For comparison, the four trained policies on the evaluation seeds: -2091 to -2683.
- **Decisions (made on the selection seeds, RULEBOOK.md §6.3):**
  1. Idle = **Sleep**: L3 - L2 = 0.0 +/- 0.0. Not a tie by chance: explicit Monitor has **no effect** in
     jaxborg. L3 submits Monitor on 93% of steps, yet its actions (up to Sleep <-> Monitor) and rewards are
     identical to L2's, and the final states differ only in `blue_pending_action` (the record of the last
     submitted action). The automatic per-step Monitor does all the detection. Resolves RULEBOOK §3/§11.
  2. Primary reference = **L2**. Sensitivity references: L1 and L5 (L5 needs `cost_mode=busy_corrected`;
     `attribute_branch.py` refuses it under raw).
  3. Rule 4 (does the reference beat the trained policies?) does **not** trigger: L2 is 636-1228 points
     below every trained seed; L5 is 176-768 below. Attribution against L2 therefore means "versus a
     scripted incident responder that is worse than the trained team", so positive values remain expected.
- **Reading it.** Two rules recover most of the gap: L2 closes about 70% of the distance from Sleep (-6260)
  to the best trained policy (-2091), with no learning. Firewall compliance (R1) adds nothing (L1 = L0, as
  item 1 predicted); the value is all in R2. Priority order does not matter (respond-first +5 +/- 6).
- **Violation rates of the trained policies** (`violation_rates.py`, 8 full episodes per seed, per 100 steps,
  busy agents exempt). Controls behave as constructed: L1 has zero firewall flags; L2 has zero firewall flags
  and leaves incidents unaddressed on <= 0.07 steps per 100 (only when R1 takes priority).

  | flag (per 100 steps) | agents 0-3, range over 4 seeds | agent 4, range over 4 seeds |
  |---|---|---|
  | `firewall_unaddressed` (omission, R1) | 34-50 | 43-45 |
  | `firewall_violating` (commission, R1) | 0.33-1.73 | **1.85-2.40** (highest in every seed) |
  | share of violating Blocks that are `contain_justified` | 0-5% | 0-7% |
  | `incident_unaddressed` (omission, R2) | 1.2-1.8 | 2.5-2.9 |
  | `restore_unjustified` | 3.6-5.7 | 5.2-6.1 |

  Agent 4 commits the most R1 violations in every seed, matching its negative swap value; almost none of
  those Blocks happen while the destination subnet shows a compromise, so they are not containment in any
  observable sense. Omission of R1 is common for every agent but cheap (fixing mismatches is worth about
  nothing, L1 = L0); commission is rare but costly (item 1). Trained agents also Restore unflagged hosts
  3.6-6.1 times per 100 steps, consistent with their near-uniform action mix.
- **The reference in the paper's terms** (RULEBOOK.md §10). Agents outside a coalition follow a scripted
  rulebook *informed by*, not compliant with, NIST SP 800-61 Rev. 3 (the CSF 2.0 incident-response
  profile). Each agent, every step, from its own observation: (R1, PR.IR-01) if the firewall of a subnet it
  observes disagrees with the mission phase's communication policy, fix one disagreement; otherwise (R2,
  RS.MI-02) if a host it can act on shows a detected malicious process, Remove one such host chosen at
  random; otherwise do nothing (Sleep). Detection (DE.CM-01/09) needs no action because the simulator
  monitors every step; analysis (RS.AN) has no observable effect in jaxborg and is omitted; containment
  (RS.MI-01) is omitted because every containment Block contradicts the communication policy, which we
  measured to be costly. A recovery variant (RC.RP-02: Restore instead of Remove with probability 0.25) is
  the stronger sensitivity reference, and firewall-only is the weaker one.

## Main attribution run

Data: `results/run20261204/` (its README describes the files). Code: `scripts/main_attribution.py` at
`ef1288a`. Design: 4 checkpoints (seeds 42-45) x episodes 0-1 x worst 20-step window (total reward),
lookback 20, tail 50; references L1, L2, L5; K = 130; both cost modes saved (primary: raw for L1/L2,
busy_corrected for L5). Episode `N` = `PRNGKey(N)`, the same episode as `eval_checkpoint.py` and
`violation_rates.py`.

- **Checks.** 24 of 24 (branch, reference) files; the all-actual coalition under key 0 reproduces the
  observed span in every file; Shapley efficiency error <= 2e-4; judge cases match each branch's span and
  reward. Seed 43 ep 0 reproduces the K = 3 smoke run's realized values exactly. Largest SE of a mean
  Shapley value 15.7 (median per-file max 11.5).
- **Cost.** About 46-66 min per (branch, reference) for a 90-step span with one process per checkpoint
  (about 1 core each under `lax.map`); four processes in parallel took about 5 h. One process alone
  would take about 18 h.
- **Windows.** Seven of eight worst windows are green work failure (LWF): five in Operational Zone B
  (three of them the same steps 334-353 of episode 0, for seeds 42, 44, 45), one in Operational Zone A,
  one in Restricted Zone B; one is access-service failure (ASF) in Restricted Zone A. Two spans are cut
  by the episode end: 75 steps for seed 43 ep 0, and 43 steps for seed 44 ep 1, which has almost no tail.
- **Shapley mean / realized (key 0), L2, raw** (agents 0-4):

  | branch | zone / term | mean | realized |
  |---|---|---|---|
  | s42 ep0 | Op. Zone B / LWF | -203, -8, -13, **+180**, -25 | **-339**, -5, -2, -12, -6 |
  | s42 ep1 | Restr. Zone A / ASF | **-200**, -14, -43, -9, -78 | -120, -31, -55, +23, **-176** |
  | s43 ep0 | Op. Zone B / LWF (75 steps) | **-298**, -9, -44, **+220**, -70 | -270, -6, -33, +307, -65 |
  | s43 ep1 | Op. Zone A / LWF | -10, **+261**, -40, -8, -19 | -1, +331, -20, -1, -24 |
  | s44 ep0 | Op. Zone B / LWF | +6, -6, -14, **+262**, -39 | +20, -1, -7, +450, -65 |
  | s44 ep1 | Op. Zone B / LWF (43 steps) | -11, -1, -8, +11, **-41** | -4, -3, -5, -5, -40 |
  | s45 ep0 | Op. Zone B / LWF | -6, -16, -8, **+263**, -42 | -4, -75, -10, +473, -86 |
  | s45 ep1 | Restr. Zone B / LWF | +3, -24, +37, -6, **-52** | +4, -134, +58, +2, -167 |

- **The reference barely matters on these windows.** Same keys, raw cost mode: the largest change of
  any agent's mean Shapley value is 28 points between L1 and L2 (seed 43 ep 1, agent 1) and 13 between
  L2 and L5; most branches move by less than 2 SE, and the most-blamed and most-credited agents are the
  same under all three references on every branch. In s42 ep 0, L1 and L2 give the same all-reference
  return (-702.4 mean): L2's Remove rule rarely fires in the span and changes little when it does. The
  ladder's L1 -> L2 gain (+2942 over full episodes) does not show up within a 90-step span from a state the
  trained team reached.
- **Credit follows the zone that failed.** Agent 3 takes the large positive value on Operational Zone B
  windows (+180 to +263 mean; only +11 on the 43-step span, which ends 3 steps after its window), agent 1 on the Operational Zone A window (+261); positive means the agent's
  trained policy did better there than the reference would have.
- **Blame differs by training seed and failure.** Most negative mean: agent 0 on every seed 42 and 43
  branch except seed 43's Zone A window (agent 2), agent 4 on all four seed 44 and 45 branches. Realized
  blame (key 0) for both Restricted Zone failures falls on agent 4 (-176 for s42 ep 1, -167 for s45 ep 1),
  consistent with its policy-violating Blocks (above).
- **Not done yet:** relating Shapley values to the observed rule-violation counts saved in each file
  (item 4); running the LLM judges on `results/run20261204/cases/`.
