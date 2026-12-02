# cuda_fdm — CUDA port of the JSBSim F-16 and a GPU training loop

This module moves the competition's CPU JSBSim v1.0.0 F-16 flight physics onto the GPU so that thousands of
1-vs-1 engagements are simulated at once, with PPO data collection and updates finished entirely on the GPU.

> This folder is the runtime of the **214-D observation lineage** (Head-on, etc.).
> The training source of the final 3-9 36.5k model (184-D) lives separately in [research/competition_36500](../research/competition_36500/README.md).

## Approach

1. **Python reference (`ref/`)** — the full single-aircraft JSBSim F-16 data flow flattened into double-precision Python
   (atmosphere · 10-channel FCS · mass/inertia · F100 engine · 40 aerodynamic coefficients · ECI/ECEF/body frames · WGS84 J2 gravity · integrators).
2. **CUDA-C generation (`gen/`)** — the validated reference is ported to shared host/device C (`fdm.cuh`, auto-generated `f16_gen.cuh`)
   and compiled at run time with NVRTC. It works with the NVRTC bundled in PyTorch, without a CUDA toolkit.
3. **Batched RL environment (`gpu_env.py`, `rl_env.py`, `obs_reward.py`)** — 1 env = 2 aircraft, the competition's initial-condition
   distribution, termination checks and in-GPU auto-reset (no CPU-GPU synchronization).
4. **Kernel fusion (`gen/obs_kernel.cu`)** — observation, HP/fuel integration, reward and termination fused into two NVRTC kernels.
5. **GPU-native PPO (`ppo_gpu.py`, `train_gpu.py`)** — rollout, GAE, updates and opponent inference all as GPU tensors,
   including the league opponent pool and exploiter training.

## Validation accuracy

A 6 s, 4-channel maneuver was compared with a per-step recording (golden) from CPU JSBSim v1.0.0.

| Comparison | Position | Attitude | Velocity | Angle of attack |
|---|---|---|---|---|
| Python reference vs golden | 0.036 ft | 0.0030° | 0.017 fps | 0.0005° |
| GPU (NVRTC) vs golden | 0.0356 ft | 0.0030° | 0.017 fps | 0.00055° |
| GPU vs host C | 0 ft | 2.9e-15 rad | 1.1e-12 fps | 5.5e-16 rad |

All errors are accumulated double-precision drift concentrated in the final steps. Bit-exact CPU/GPU agreement is
impossible because of FMA and libm differences, so it is locked in with a tolerance-based regression test (`tests/regression_test.py`).
GPU observations and rewards match the CPU reference within 1e-13 (`tests/obs_reward_val.py`).

## Performance (RTX 3070 Ti)

| Item | Result |
|---|---|
| Physics kernel alone (FP64, 262k envs) | 48 M env-steps/s |
| Register cap tuning (255 → 96) | occupancy 17% → 42%, throughput +24% |
| FP32 option (65k aircraft, action repeat 4) | 7.3× faster than FP64 (43 ft position drift over 6 s) |
| Full RL step (4,096 envs, incl. observation · reward · auto-reset) | 3.68 ms — 13.6× faster than the PyTorch-ops version (~50 ms) |

## Porting notes

- FCS component dt is captured as 1/120, half of the integration dt (1/60) — the original v1.0.0 behavior.
- `FGMatrix33` stores its array in column-major order.
- Gravity is WGS84 J2, and `altitudeASL = |eci| − a` (not geodetic altitude).
- Integrators: quaternion and angular rate = rectangular Euler, position = AB3, velocity = AB2.
- `throttle_pos = 2 × throttle_cmd` (0.8 → military 1.0 + afterburner 0.6).
- Model order: Propagate → Inertial → Atmosphere → FCS → MassBalance → Auxiliary → Propulsion → Aero → Accelerations.

## Files

| Path | Role |
|---|---|
| `ref/` | Validated Python reference (`jsb_fdm.py` integrated step) |
| `gen/` | CUDA-C generator · physics and observation kernels |
| `gpu_env.py`, `rl_env.py`, `ic.py` | Batched environment, competition initial conditions, ECI↔NED conversion |
| `obs_reward.py`, `reward_modes.py` | Batched observation and reward |
| `ppo_gpu.py`, `train_gpu.py`, `future_aux.py` | PPO, training CLI, future-position auxiliary task |
| `league.py`, `league_vnext/`, `exploiter_init.py` | Opponent pool · Nash selection · exploiters |
| `gpu_ckpt_to_bundle.py` | Training checkpoint → submission bundle conversion |
| `campaigns/` | One-off checkpoint migration scripts from the competition |
| `tests/` | Golden comparisons, consistency and regression tests |

## Usage

Run from the repository root.

```powershell
# Regression test (needs a GPU)
python cuda_fdm/tests/regression_test.py

# Train / resume
python -m cuda_fdm.train_gpu --save runs/gpu.pt --log runs/gpu.csv
python -m cuda_fdm.train_gpu --resume runs/gpu.pt --save runs/gpu.pt --log runs/gpu.csv

# Convert a checkpoint into a submission bundle
python -m cuda_fdm.gpu_ckpt_to_bundle --ckpt runs/gpu.pt --output-dir artifacts/models/my_bundle
```

For managed runs, prefer `scripts/train.py` at the repository root. The auxiliary-task design is in
[FUTURE_AUXILIARY.md](FUTURE_AUXILIARY.md), and the architecture-search log in [MLP_SIZE_SEARCH.md](MLP_SIZE_SEARCH.md).
