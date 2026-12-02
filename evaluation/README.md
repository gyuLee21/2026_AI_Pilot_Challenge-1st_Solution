# Evaluation — GPU league matches and CPU verification

## Reusable runners vs. past campaigns

Start new evaluations from `tournament.py` / `parallel_tournament.py` or
`native_baselines.py` / `native_matchups.py`. `decision_rate_match.py` compares CPU decision rates.
The CPU native path needs the competition SDK/DLLs, which are not in Git.

Scripts that were run once during the competition for specific paths, iterations or candidates are collected in
[`campaigns/`](campaigns/README.md); do not run them as-is for new experiments.
`transfer_campaign.py` and `final_selection.py` stay in this folder because other runners import them.
Always write results to a new output path and never mix settings with an existing manifest.

## GPU league matches

Read-only evaluation, separate from training. It never modifies checkpoints, optimizers, pools or W&B.

- `tournament.py`: input validation, full round-robin, per-pair save/resume, standings
- `policy_io.py`: observation/normalization compatibility for legacy 184-D submission bundles
- `parallel_tournament.py`: assigns pairings to independent GPU processes; results are verified and saved by the existing runner
- `teammate_actor.py`: frozen adapter for actors trained by a teammate (MLP/GRU, 4 categorical heads)
- `cuda_fdm/search_eval.py`: shared GPU match execution and mirrored-block statistics
- `test_*.py`: regression tests for ranking aggregation, resume, scenario separation and bundle compatibility

From the repository root:

```powershell
python evaluation/tournament.py --spec evaluation/models.template.json --output ../evaluation_results/my_league --validate-only
python evaluation/tournament.py --spec evaluation/models.template.json --output ../evaluation_results/my_league
python -m unittest discover -s evaluation -p "test_*.py"
```

Fill in `models` in the template. `scenario` is `three_nine` or `headon` and is never mixed.
For Head-on, state the distance explicitly as `headon_distance_m: 5539.0`.
Each scenario uses its own output folder. The default is 50 games = 25 initial conditions × 2 side swaps.
Actions are argmax; simulation is CUDA / 10 Hz / 6 substeps / 200 s with a 304.8 m altitude floor.

Regular model:

```json
{"name":"main_70000", "path":"C:/absolute/path/iter_70000.pt"}
```

For archived policies, set `config_from` to a full checkpoint with the same architecture.
184-D submission bundles can be used only under their validated observation contract:

```json
{"name":"submission4499", "kind":"legacy184_bundle", "path":"C:/absolute/path/iter4499_bundle", "legacy_min_altitude_m":300.0}
```

For model 4499, the observation selects the 164 shared features of the 214-D vector plus the last 20 action-history values.
The altitude-margin feature is restored to its original 300 m reference, and the original float64 normalization/clip-10 and weights are kept.
This does not change the match altitude floor. Do not assume other 184-D models share the same semantics.
The GPU runner does not support BTs; for BT/MPC CPU evaluation see [NATIVE_BASELINES.md](NATIVE_BASELINES.md).

Outputs: `manifest.json`, `pairs/*.json`, `progress.json`, `rankings.csv`, `score_matrix.csv`, `report.json`.
Results are never mixed with existing ones when inputs, metadata, runner hashes, scenario or distance differ.
If `--stop-file PATH` exists, the run stops at the next completed-pair boundary.

The mean score is (wins + 0.5 × draws) / games; the worst-opponent score and crash rate are reported too.
Observed rankings depend on the opponent set and sample; re-verify the top candidates with new seeds before final selection.
`smoke.headon.json` is a 2-game functional check that refers to local files, not a performance evaluation.

To use parallel evaluation, first benchmark with the same roster:

```powershell
python evaluation/parallel_tournament.py --spec evaluation/campaign.headon.json --output ../evaluation_results/headon_benchmark --benchmark-only
python evaluation/parallel_tournament.py --spec evaluation/campaign.headon.json --output ../evaluation_results/headon --benchmark-result ../evaluation_results/headon_benchmark/benchmark.json
```

Four pairings are warmed up and compared with 1, 2 and 4 processes. A mode is chosen only if every per-game record and
statistic matches exactly and the measured time drops by at least 10%; otherwise one process is used.
Each process has its own environment and RNG, and the 50 games of a pairing stay together.
Only the parent verifies and saves results. The runner and worker count are part of the manifest,
so results produced in different modes are never mixed in one folder.
This small check does not prove bit-exact equivalence for every policy and hardware.

`start_after_league.ps1` waits for the previous evaluation process to exit and its report to complete, then runs the
GPU benchmark followed by the next evaluation in the chosen mode.
Benchmark only after other GPU jobs finish, so throughput is measured fairly.
