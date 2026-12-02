# Release_MPC — team share bundle

A minimal development bundle that contains only the **MPC guidance + direct stick-command controller** for the
air-combat competition. It has no reinforcement-learning model and no opponent-specific branching rules,
and it uses only the ownship/target states from the public packets.

The current default version is `v7`.

- Simulation: 60 Hz
- MPC replanning: 10 Hz
- Prediction horizon: 2.0 s
- Control knots: 4 × 0.5 s
- Search: CEM, 48 candidates × 2 iterations
- Output: roll / pitch / rudder / throttle

## Contents

```text
configs/mpc.yaml                 Final MPC settings and cost weights
student/my_submission.py         Competition UDP entry point
src/mpc/                         Python MPC, CEM, target predictor
src/dogfight/                    Minimal UDP/action interface
native/reduced_predictor/        Standalone C++ F-16 predictor source
runtime/predictor/Release/       Predictor DLL (built locally; not in this repository)
aircraft/f16/f16.xml             Source XML for model coefficients
engine/F100-PW-229.xml           Source XML for engine coefficients
tests/test_mpc_core.py           Minimal regression tests
tools/build_native.cmd           Rebuilds the C++ predictor
docs/                            Architecture, build and validation notes
```

Intentionally excluded:

- Training code, PPO checkpoints, W&B files
- Evaluation logs and tuning-candidate configs
- The pure-pursuit baseline DLL
- The official competition JSBSim DLL
- CMake build trees and Python caches
- Outputs of aborted benchmarks

So this bundle alone cannot reproduce the official local match environment, but it is enough to read and modify
the MPC source, build the predictor, run the unit tests and connect to the competition server.

## 1. Quick start

In Windows PowerShell, from this folder:

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python student\my_submission.py --help
```

Connecting to the competition server:

```powershell
python student\my_submission.py `
  --server-ip <SERVER_IP> `
  --server-port 9999 `
  --team-name <TEAM_NAME> `
  --config configs\mpc.yaml
```

The same values can be set with the environment variables `DOGFIGHT_SERVER_IP`, `DOGFIGHT_SERVER_PORT`
and `DOGFIGHT_TEAM_NAME`.

## 2. Input and output contract

The competition network provides nine public state values per aircraft:

```text
[north_m, east_m, down_m,
 roll_deg, pitch_deg, yaw_deg,
 body_u_mps, body_v_mps, body_w_mps]
```

Only these 18 public values (two aircraft) are used directly. Angular rates and relative accelerations are
estimated causally from past public frames.

The output order is:

```text
[roll_cmd, pitch_cmd, rudder_cmd, throttle_cmd]
[-1, 1], [-1, 1], [-1, 1], [0, 1]
```

The protocol field is named `yaw_cmd`, but physically it is a rudder command, not a yaw-angle tracking command.

## 3. Execution flow

```text
Public 18-D state
  → estimate own/target p, q, r from Euler history
  → predict the target's 2 s trajectory
  → generate 48 control sequences with CEM
  → 60 Hz rollout and cost in the standalone C++ predictor
  → apply the first 0.1 s of the best sequence
  → replan at the next public state
```

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for equations and frames, [BUILD_AND_INTEGRATION.md](docs/BUILD_AND_INTEGRATION.md)
for building and modifying, and [VALIDATION.md](docs/VALIDATION.md) for results and limitations.

## 4. Files you will usually modify

- Cost and horizon: `configs/mpc.yaml`
- CEM candidate generation and warm start: `src/mpc/planner.py`
- Opponent trajectory prediction: `src/mpc/target_prediction.py`
- Packet/command wiring: `src/mpc/command_policy.py`
- 6-DoF and FCS approximation, cost equations: `native/reduced_predictor/reduced_predictor.cpp`

If the field order of a C++ struct changes, `reduced_predictor.h` and `src/mpc/native.py` must be updated together.

## 5. Important limitations

- The predictor is not a copy of the competition JSBSim DLL but an independent approximation built from the XML coefficients.
- The server's internal actuator, PID integral and engine-spool states are not observable, so they are estimated from
  the command history and reset assumptions.
- The opponent's future inputs are unknown, so its recent motion is extrapolated with decay.
- Long open-loop predictions accumulate error; in our experiments a 2 s horizon was much more stable than 4 s.
- Win rates from a particular benchmark must not be read as a guarantee against arbitrary opponents.

## 6. Integrity

`MANIFEST_SHA256.txt` in the shared ZIP lists the SHA-256 of every included file.
Use it to check for missing or altered files after sharing.
