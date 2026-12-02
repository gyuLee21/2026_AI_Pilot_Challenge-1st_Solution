# Validation results and limits of interpretation

## Current settings

The final v7 uses a generic defensive cost and a 2 s horizon. No opponent ID or behavior pattern is hard-coded as a condition.

```yaml
horizon_seconds: 2.0
damage_dealt: 140.0
damage_taken: 180.0
attack_geometry: 3.5
control_zone: 9.0
closure: 1.0
threat_geometry: 12.0
nose_advantage: 9.0
far_range: 4.0
overshoot: 6.0
ground: 120.0
envelope: 6.0
terminal_geometry: 28.0
control_slew: 0.03
```

## Against the RL champion

The opponent was a fixed deterministic PPO checkpoint, and every evaluation ran the official 3-9 North/South mirrors
paired with the same seeds.

Results on a 20-game holdout that was never used for tuning:

| Setting | W-L-D | Score rate | Mean HP margin | Mean plan p95 |
|---|---:|---:|---:|---:|
| Previous v6, 3 s | 8-11-1 | 42.5% | -0.214 | 35.3 ms |
| Current v7, 2 s | **9-10-1** | **47.5%** | -0.281 | **29.8 ms** |

The current setting is one game ahead, but the difference is small and the HP margin is worse, so a clear advantage
over the champion has not been shown.

Including the two seed banks used during tuning (60 games), v7 went 32-23-5 and v6 24-31-5, but these numbers are
not an unbiased holdout win rate.

Also, 8 of v7's 9 holdout wins came from the opponent departing below the altitude floor and only 1 from a direct kill.
This is valid under the competition's win conditions but must not be read as a pure weapons-employment advantage.

## Pure-pursuit baseline regression

16 games on 8 unused seeds, run on both mirrors:

```text
13 wins, 1 loss, 2 draws
score rate 87.5%
mean damage margin +0.602
10 direct target kills
0 planner fallbacks
```

There was no evidence that tuning against the RL champion degraded performance against the pure-pursuit baseline.

## Horizon experiment

Same cost, same 20 games:

| Horizon | W-L-D | Score rate | HP margin | Plan p95 |
|---:|---:|---:|---:|---:|
| 2 s | 11-8-1 | 57.5% | -0.066 | 27.4 ms |
| 3 s | 11-8-1 | 57.5% | -0.161 | 37.6 ms |
| 4 s | 3-16-1 | 17.5% | -0.584 | 45.3 ms |

The 4 s failure is better explained by the difficulty of searching 8 knots with the same 48-candidate, 2-iteration CEM
combined with accumulated reduced-model error than by a longer horizon being bad in itself.

## Caveats when sharing

- The results are finite samples against one RL checkpoint and one baseline implementation.
- Re-measure with a different opponent pool, server latency or CPU.
- `compute_budget_ms=80` is a planning-time profiling threshold, not a hard real-time cutoff. The current fixed
  candidate profile does not reduce the candidate count automatically.
- The official simulator DLL is not in this bundle, so predictor parity and official local match evaluation must be
  done in the original development environment.
