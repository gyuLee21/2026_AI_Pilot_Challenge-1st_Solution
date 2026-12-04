<div align="center">

# AI Pilot — GPU League Self-Play for Air Combat

**🏆 1st Place — 2026 AI Pilot Top Gun Challenge**<br/>
<sub>1st Korea Aerospace University President's Cup</sub>

Team **추락도락이다** · Junhwa Shin · Jihwan Shin · Gyuyeon Lee · Taemin Lee · Daham Jeon

![Python](docs/assets/badges/python.svg)
![PyTorch](docs/assets/badges/pytorch.svg)
![CUDA](docs/assets/badges/cuda.svg)
![Platform](docs/assets/badges/platform.svg)

</div>

A deep reinforcement learning pilot for 1-vs-1 F-16 air combat (3-9 and Head-on scenarios).
We **re-implemented the JSBSim F-16 flight dynamics in CUDA** so that thousands of engagements
run in parallel on a single GPU, and trained the policy there with **PPO, league self-play and exploiters**.
The trained policy was packaged as a CPU inference executable and submitted to the competition server.

## Highlights

| | |
|---|---|
| ⚡ **CUDA flight dynamics** | JSBSim F-16 (40 aerodynamic coefficients · FCS · F100 engine · WGS84) ported to shared host/device C. Position error of **0.036 ft** after a 6 s maneuver versus the original; **48 M env-steps/s** on an RTX 3070 Ti |
| 🔥 **GPU-resident training loop** | Observation, reward, termination and auto-reset fused into NVRTC kernels; rollout, GAE and PPO updates are all GPU tensors. The same training job went from **180 s to 2 s (~90×)**, about **82.5 years** of simulated flight in total |
| 🧠 **Policy** | Separate actor/critic Tanh MLPs, 4 channels × 21-bin discrete actions, and an **auxiliary head** that predicts the opponent's position 0.5 s ahead and our own 1 s ahead (removed at inference) |
| 🏟️ **League self-play** | Opponent pool of up to 24 (latest 1 · recent 4 · core 16 · new candidates 3). Side-swapped evaluation with 95% confidence intervals, core opponents chosen by **Nash weight** on the payoff matrix, and rematches against archived policies to catch regressions |
| 🎯 **Exploiters** | **12 exploiter types** = 3 initializations (copy of the current main / the archived policy with the highest Nash weight / the archived policy with the most distinctive matchup profile) × 4 reward styles (balanced · aggressive · defensive · crash-inducing). A per-role bandit picks the reward style; exploiters are trained and evaluated every 500 iterations, then added to the pool |
| 📦 **Submission & evaluation** | CPU inference with 10 Hz decisions / 60 Hz responses, UDP client, single-file PyInstaller EXE. Cross-checked between the GPU league and CPU matches using the competition DLLs |

## Training architecture

```mermaid
flowchart LR
    subgraph GPU["GPU (CUDA · PyTorch)"]
        direction LR
        ENV["Parallel engagements<br/>JSBSim F-16 CUDA kernel<br/>4,096 envs × 2 aircraft"] -->|observation · reward| PPO["PPO + auxiliary prediction<br/>Actor / Critic MLP"]
        PPO -->|action @ 10 Hz| ENV
    end
    POOL["Opponent pool (≤ 24)<br/>latest · recent · core · candidates"] -->|sampled per episode| ENV
    PPO -->|snapshot| POOL
    EXP["12 exploiters<br/>3 inits × 4 reward styles"] -->|added after evaluation| POOL
    ARCH["Cold archive"] -->|re-inserted on regression| POOL
```

## Submitted models

| Scenario | Model | Configuration |
|---|---|---|
| **3-9** (main) | iteration 36,500 | 184-D observation · actor/critic MLP 384×3 · 4,096 envs · final rollout 104 / LR 5e-5 / entropy 1e-4 / γ 0.997 |
| **Head-on** | iteration 46,500 | 214-D observation lineage · 10 Hz decisions |

The submission ZIPs and the local battle server are available under
[Releases](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/releases).

| File | Contents |
|---|---|
| `APTGC2026_1st_main.zip` | 3-9 submission executable (36.5k) |
| `APTGC2026_1st_headon.zip` | Head-on submission executable (46.5k) |
| `BattleServer_V1.2_VeryLow.zip` | Server for local matches |

Model weights and training logs are not stored in this repository.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Verify the competition DLL hashes (does not load any DLL)
python scripts/prepare_runtime.py

# Basic tests that need neither a GPU nor model weights
python -m unittest discover -s tests -p "test_*runtime*.py" -v
```

Training commands can be inspected first with `--dry-run`:

```powershell
# Final 3-9 lineage (184-D)
python scripts/train.py --runtime competition36500 --scenario three_nine --run-name my_run `
  --config configs/training/competition36500.example.json --dry-run

# Default 214-D lineage (Head-on, etc.)
python scripts/train.py --scenario headon --run-name my_headon --dry-run -- --iters 20000 --rollout 64
```

GPU training needs an NVIDIA driver and a CUDA build of PyTorch (with NVRTC).
See the [setup guide](docs/REPRODUCIBILITY.md) for details.

## Repository layout

```text
cuda_fdm/                   CUDA flight dynamics · GPU environment · PPO · league (214-D lineage)
research/competition_36500/ Training source of the final 3-9 model, preserved as-is (184-D lineage)
policy/                     Policy network · observation and reward definitions
controllers/mpc/            CEM-based MPC + C++ reduced-order predictor
controllers/bt/             Custom behavior-tree nodes for the competition SDK
src/dogfight/               Shared state/action conventions, UDP interface
evaluation/                 GPU league matches · CPU cross-evaluation · regression tests
submission/                 CPU inference · networking · EXE build
third_party/                Competition-provided runtime (kept separate, original bytes)
scripts/ configs/ tests/    Launchers · example configs · tests
```

The two training lineages (214-D / 184-D) differ in observation, kernels and checkpoint format, so they are
kept apart and selected explicitly with `scripts/train.py --runtime`.

## Documentation

| Document | Contents |
|---|---|
| [cuda_fdm/README.md](cuda_fdm/README.md) | How the CUDA port works, validation accuracy, performance |
| [cuda_fdm/FUTURE_AUXILIARY.md](cuda_fdm/FUTURE_AUXILIARY.md) | Design of the future-position auxiliary task |
| [research/competition_36500](research/competition_36500/README.md) | Final 3-9 training lineage and settings |
| [evaluation/README.md](evaluation/README.md) | Evaluation protocol |
| [controllers/mpc](controllers/mpc/README.md) · [controllers/bt](controllers/bt/README.md) | Controllers |
| [submission/README.md](submission/README.md) | Submission packaging |
| [docs/STRUCTURE.md](docs/STRUCTURE.md) | Code and model storage layout |
| [docs/PROVENANCE.md](docs/PROVENANCE.md) | Provenance and rights |

Team repository with the competition environment manual:
[idearendil/2026_AI_Pilot_Challenge-1st_Solution](https://github.com/idearendil/2026_AI_Pilot_Challenge-1st_Solution).

## Provenance and license

Competition-provided DLLs, F-16 model data and other external material are kept unmodified in
[`third_party/`](third_party/competition_runtime/README.md) and remain under their original owners' terms
([NOTICE](third_party/competition_runtime/NOTICE.md)). Existing copyright notices in JSBSim-derived code and
model data are retained. No open-source license is granted for this repository.
