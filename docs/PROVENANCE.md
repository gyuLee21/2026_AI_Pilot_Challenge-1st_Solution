# Provenance and rights

| Component | Source and handling |
|---|---|
| `cuda_fdm`, `policy`, `src/dogfight` | Team-developed code. Parts started from the simulator, policy and networking code provided by the competition |
| `cuda_fdm/ref`, `cuda_fdm/gen` | Python/CUDA re-implementation of the JSBSim v1.0.0 F-16 model. Attribution of the original model data is retained |
| `controllers/mpc/release` | Source, configs and tests of the team MPC bundle. Build outputs are excluded |
| `controllers/bt/.../BT_Content` | Custom node sources applied on top of the competition SDK. The SDK itself (BehaviorTree.CPP, etc.) is not included |
| `research/competition_36500/runtime` | Original source used to train the final 3-9 model. Per-file SHA-256 recorded in `source_manifest.json` |
| `third_party/competition_runtime` | Competition-provided DLLs, wrappers and F-16 data kept as original bytes. See [NOTICE](../third_party/competition_runtime/NOTICE.md) |
| `artifacts/` | Local-only material such as weights, teammates' models and run logs. Not distributed |

No open-source license is granted for this repository.
Existing copyright notices are kept, and external material remains under its original owners' terms.

## What the repository alone can do

| Possible | Additionally required |
|---|---|
| Source tests, league-state logic checks | — |
| New training runs | A CUDA GPU environment |
| Resuming past training | Original checkpoints and opponent archive |
| CPU match evaluation | Competition SDK runtime, model files |
| MPC native tests · BT build | Build tools, original SDK |
| Submission executables | Provided under [Releases](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/releases) |
