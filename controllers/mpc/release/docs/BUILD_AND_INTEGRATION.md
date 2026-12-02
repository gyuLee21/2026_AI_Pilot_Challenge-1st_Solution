# Build, test and competition integration

## Requirements

With a prebuilt DLL:

- Windows x64
- Python 3.10 or later
- NumPy 2.x
- PyYAML 6.x

Additionally, to rebuild the C++ predictor:

- Visual Studio 2022 C++ toolchain
- CMake 3.20 or later

The Visual Studio and CMake paths in `tools/build_native.cmd` are written for the development PC.
If your edition or install path differs, change only those two paths.

## Python install and smoke test

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python student\my_submission.py --help
```

The tests check:

- body/NED frame conversion and Euler wrap
- YAML/default config agreement
- higher attack score as ATA approaches 0°
- opponent-independent nose advantage
- CEM antithetic sampling and reset reproducibility
- left/right-symmetric structured candidates
- deterministic native rollout
- initial FCS actuator/engine response

## Rebuilding the native predictor

```powershell
cmd.exe /d /c tools\build_native.cmd
python -m pytest tests -q
```

The DLL is written to:

```text
runtime/predictor/Release/MPCJSBSim.dll
```

If you change a C++ ABI struct, always update these two files together:

```text
native/reduced_predictor/reduced_predictor.h
src/mpc/native.py
```

A mismatch in field order, `double`/`int32` or `_pack_=8` can silently corrupt the computed values.

## Running against the competition server

```powershell
python student\my_submission.py `
  --server-ip <SERVER_IP> `
  --server-port <SERVER_PORT> `
  --team-name <TEAM_NAME> `
  --config configs\mpc.yaml `
  --monitor
```

`student/my_submission.py` only:

1. creates the UDP client
2. passes public packets to `MPCCommandPolicy`
3. sends roll/pitch/yaw_cmd/throttle packets
4. releases the native handle on exit

Here the protocol's `yaw_cmd` is the rudder command.

## Using only the MPC from other code

Without the competition UDP adapter, pass an `ActionContext` to `MPCActionProvider`:

```python
from pathlib import Path

from dogfight.ai.action_provider import ActionContext
from mpc.config import load_config
from mpc.provider import MPCActionProvider

root = Path(__file__).resolve().parent
config = load_config(root / "configs" / "mpc.yaml")
provider = MPCActionProvider(root, config)

result = provider.compute_action(
    ActionContext(
        sim=None,
        opponent_sim=None,
        ownship_state=own_state,
        target_state=target_state,
    )
)
action = result.action
```

At least entries 0:9 of `ownship_state` and `target_state` must follow the public state contract in the README.
If angular rates are available, put them in 9:12 in deg/s; time can go in index 41 in seconds.
The competition adapter builds this extended state causally.

Call `provider.reset()` at the start of each episode and always call `provider.close()` at the end.

## Changing settings

The most frequently tuned values are in `configs/mpc.yaml`.

| Key | Current value | Meaning |
|---|---:|---|
| `horizon_seconds` | 2.0 | Prediction length |
| `knot_seconds` | 0.5 | Action hold interval |
| `cem.candidates` | 48 | Candidates per iteration |
| `cem.iterations` | 2 | CEM updates |
| `compute_budget_ms` | 80 | Planning-time monitoring threshold |
| `policy_hz` | 10 | Replanning rate |
| `simulation_hz` | 60 | Predictor/server rate |

Increasing the horizon or number of knots also increases the search dimension. Lengthening only the horizon while
keeping the candidate count is not necessarily more accurate.

## Rebuilding the share ZIP

```powershell
python tools\package_team_share.py
```

The output is `dist/Release_MPC_team_share.zip`. The packager includes only an allow-list and fails if baseline or
official DLLs, logs, checkpoints or build caches would be included.
