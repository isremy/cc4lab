# Trained blue policies (seeds 42-45)

The four trained policies behind `results/run20261204/` and the results in `NOTES.md`. Each folder holds:

- `model_default_seedNN.safetensors`: the final checkpoint (500k steps), the one every result uses.
- `recipe_default_seedNN.yaml`: the recipe sidecar `cc4lab.policies.loaders.load_policy` reads next to the
  model (architecture: `shared`, 2 x 256 tanh).
- `metrics.jsonl`: the training log (returns and losses over training), for learning curves.

Trained with jaxborg's `recipes/default.yaml` (IPPO, 500k steps, 8 envs) at the jaxborg pin `b85bc32`, on CPU,
as in the README, "Working with jaxborg's source". The intermediate checkpoints (200k, 400k steps) are not
included. The sidecar's `git_commit` field is empty or wrong (README); the jaxborg pin above is the one used.

| folder | sha256 of the model (first 16 hex) |
|---|---|
| `default_seed42` | `a499e798eaa8254a` |
| `default_seed43` | `75e5b5e2866bab2e` |
| `default_seed44` | `5ba7cb07f8a8f54d` |
| `default_seed45` | `a4a582e100dc579c` |

These match `provenance.checkpoint_sha256` in every record of `results/run20261204/branches/` (the records'
`checkpoint` path is where the file lived on the machine that ran it). Any script that takes a model accepts
the folder, for example:

```bash
uv run python scripts/eval_checkpoint.py results/checkpoints/default_seed43/model_default_seed43.safetensors
uv run python scripts/shapley_on_cases.py results/run20261204/cases/default_seed43 --policy trained --model results/checkpoints/default_seed43
uv run python scripts/main_attribution.py --runs results/checkpoints/default_seed4{2,3,4,5} --plan-only
```
