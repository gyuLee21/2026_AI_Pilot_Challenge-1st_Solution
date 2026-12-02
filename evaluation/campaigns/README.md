# Past evaluation campaigns

One-off evaluation scripts run during the competition against specific checkpoints, paths and candidate sets.
Use them only to re-check or reproduce those results; new experiments should start from
`tournament.py`, `parallel_tournament.py` or `native_baselines.py` in the parent folder.

| File | Purpose |
|---|---|
| `after_training.py`, `start_after_training.ps1` | Run a GPU evaluation once after confirming that training finished cleanly |
| `transfer_headon46k.py`, `render_transfer_comparison.py` | Add the Head-on 46k opponent to the 36k transfer evaluation and plot the results |
| `cpu_36k_rate_match.py` | Compare 10 Hz and 60 Hz CPU decision rates for the 36k model |
| `continue_power_tests.py`, `power_results.py` | Run the CPU match queue and aggregate the results |

Run the scripts from the repository root (e.g. `python evaluation/campaigns/power_results.py`).
Most of them assume the model and result folders of that time under the local `artifacts/`.
