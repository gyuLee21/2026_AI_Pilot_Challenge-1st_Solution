# Setup and usage guide

## Environment levels

| Level | Requirements | What you can do |
|---|---|---|
| 1. Source checks | Python 3.11, Git | Hash, launcher and storage-layout tests (no GPU, weights or DLL loading) |
| 2. CPU policy and league tests | `requirements.txt` | League-state logic, policy inference |
| 3. CUDA training | NVIDIA driver, CUDA build of PyTorch (with NVRTC) | GPU environment and PPO training |
| 4. CPU match evaluation | Windows x64, competition DLLs and CRT, model files | Evaluation on the competition simulator |
| 5. MPC and submission builds | Visual Studio 2022, CMake, PyInstaller | See the [MPC](../controllers/mpc/README.md) and [submission](../submission/README.md) docs |

`requirements.txt` lists dependency ranges. Pick the CPU or CUDA build of PyTorch that matches your system separately.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python scripts/prepare_runtime.py            # only verifies the competition DLL hashes
python scripts/prepare_runtime.py --install  # isolated install into artifacts/runtimes/competition
```

The install command never overwrites an existing file whose contents differ. It does not run any DLL or install a CRT.

## Choosing a training lineage

| Lineage | Observation | How to select |
|---|---|---|
| Root `cuda_fdm/` | 214-D (Head-on, etc.) | default |
| `research/competition_36500/` | 184-D (final 3-9) | `--runtime competition36500` |

The two lineages use modules with the same names but run in separate interpreters and working directories,
so they never mix in one process. Always check the command with `--dry-run` first.

```powershell
python scripts/train.py --runtime competition36500 --scenario three_nine --run-name my_run `
  --config configs/training/competition36500.example.json --dry-run
```

The example configs are meant for new experiments and do not reproduce the submitted weights exactly.
Continuing a past run exactly requires the original checkpoint, opponent archive and runtime state.

## Evaluation

```powershell
python scripts/evaluate.py --spec configs/evaluation/three_nine.local.json --output artifacts/evaluations/three_nine --validate-only
```

Model paths go into a local evaluation spec ([example](../configs/evaluation/README.md)).
CPU vs GPU evaluation and 10 Hz vs 60 Hz decision rates are different conditions; interpret their results separately.
See [evaluation/README.md](../evaluation/README.md) for the full protocol.

## Tests

```powershell
python -m unittest discover -s tests -v
python -m unittest discover -s evaluation -p "test_*.py"
```

Some integration tests need local weights or build tools.
