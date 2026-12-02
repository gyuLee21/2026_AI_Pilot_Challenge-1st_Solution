# MPC controllers

`release/` is a **source-only copy** of the team's `Release_MPC_team_share` development bundle.
It contains CEM-based 2 s prediction, 10 Hz replanning, 60 Hz control and a C++ reduced-order F-16 predictor.
The relative directory paths of the original configs and sources are preserved.

```powershell
cd controllers/mpc/release
python -m pip install -r requirements.txt
tools\build_native.cmd
python -m pytest tests -q
python student/my_submission.py --help
```

Building requires Visual Studio 2022 (C++) and CMake 3.20 or later; see `tools/build_native.cmd` for tool paths.
The generated DLL is placed in `runtime/predictor/Release/` and is ignored by Git.
Where the bundle docs mention a "prebuilt DLL", they refer to the original distribution package —
**this source repository does not contain that binary**.

More: [architecture](release/docs/ARCHITECTURE.md), [build and integration](release/docs/BUILD_AND_INTEGRATION.md),
[validation record](release/docs/VALIDATION.md).
The original ROM/NMPC experiments are kept locally in `artifacts/models/mpc/rom_nmpc_snapshot`.
Experiment outputs, auto-generated solvers and SDK-dependent code are not promoted to product code without validation.
