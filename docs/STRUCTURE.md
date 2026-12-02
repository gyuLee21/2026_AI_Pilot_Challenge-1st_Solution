# Code and model storage layout

## Code

```text
cuda_fdm/                     GPU environment, PPO, league, training CLI (214-D lineage)
research/competition_36500/   Final 3-9 training source with settings and hash records (184-D lineage)
policy/                       Checkpoint-compatible networks, observation and reward definitions
controllers/mpc/              MPC source · configs · native predictor · tests
controllers/bt/               Custom BT nodes (requires the original SDK)
src/dogfight/                 Shared environment conventions, geometry, UDP interface
evaluation/                   League runners, policy adapters, tests
submission/                   Inference and networking contracts, packaging
scripts/                      Training · evaluation · runtime-preparation launchers
configs/                      Example training, evaluation and model-registry configs
third_party/                  Part of the competition-provided runtime (kept separate)
tests/                        Storage-layout and launcher tests
artifacts/                    Local only (only its README is tracked)
```

`evaluation/campaigns/` and `cuda_fdm/campaigns/` keep one-off evaluation and checkpoint-conversion scripts
from the competition period. New experiments should start from `evaluation/tournament.py` or `native_baselines.py`.

Bundles saved during the competition record module paths such as `claude_code.my_observation`
(the former name of `policy/`). These are mapped to `policy.*` automatically when loading.

## Local model storage (`artifacts/`, not tracked)

```text
artifacts/models/
  rl/3-9/<run-name>/          3-9 training runs
  rl/headon/<run-name>/       Head-on training runs
  rl/common/<name>/           Shared reference models
  bt/<name>/                  BT DLL + XML
  mpc/<name>/                 MPC snapshots
  external/inbox|approved/    Teammates' models (before / after review)
artifacts/evaluations/        Evaluation results
artifacts/runtimes/           Isolated installs of the competition runtime
```

Runs started with `scripts/train.py` write `checkpoint.pt`, `iter_*.pt`, `training.csv` and `league/` to
`artifacts/models/rl/<scenario>/<run-name>/`. A non-empty run folder is never overwritten without `--resume`.

## External models

Teammates' models go into `external/inbox` together with their code. After recording the source, hashes and
observation/action definitions, they are reviewed and moved to `approved`. Untrusted PyTorch/pickle files are
never loaded, not even for inspection.
