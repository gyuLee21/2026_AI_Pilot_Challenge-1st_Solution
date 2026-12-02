# Competition-provided native runtime (Windows x64)

The three DLLs, three Python wrappers, F-16/engine XML and default rule received from the competition are kept here
as original bytes. This is not the full SDK, the Unreal server or any other team's policy.
The DLLs total about 8.92 MB (about 9.03 MB with assets and wrappers), so they are stored without Git LFS.

| File | Role |
|---|---|
| `win64/JSBSimAIPLib.dll` | Native CPU FDM / simulator API |
| `win64/AIP_BASE.dll` | Competition baseline rule-based pilot |
| `win64/AIP_BASE_target.dll` | Baseline pilot for the target slot; byte-identical to the DLL above in this version |
| `python/` | Provided wrappers, kept separate from the project's modified evaluation wrappers |
| `assets/` | F-16 aircraft and engine XML, default rule, original descriptions and attribution |

The three DLLs have the same Git blob SHA-1 as the files of the same name published in
`idearendil/2026_AI_Pilot_Challenge-1st_Solution` at commit `e677b4bdf93947663501224d5c9122bf71c9d37a`.
Sources and per-file SHA-256 are listed in [manifest.json](manifest.json).
Matching a public copy does not mean a redistribution license has been confirmed;
read the [NOTICE](NOTICE.md) and follow the original rights holders' terms.

```powershell
# Default: hashes only. Does not load DLLs, download files or create a runtime.
python scripts/prepare_runtime.py

# Explicitly create an isolated local directory; different existing files are preserved.
python scripts/prepare_runtime.py --install
```

The default install target is `artifacts/runtimes/competition/`. It never overwrites the existing `cpu_baselines/`
runtime or the runtime of a running training/evaluation process. Models, BT rules and policy adapters are separate.
A successful preparation does not mean the DLLs load, a CRT is installed or a match will run.
Some distributed DLLs may depend on the Visual C++ debug CRT, which this repository does not copy;
if there is a problem, check the dependencies described in the provided environment/SDK documentation.
