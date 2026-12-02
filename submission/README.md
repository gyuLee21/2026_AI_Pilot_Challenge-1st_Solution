# Submission packaging and wire contracts

This folder holds inference, UDP and packaging sources; it is not an archive of submission ZIPs.

- `frozen_policy.py`: actor-only CPU inference
- `decision_rate.py`: separates the state-response rate from the policy decision rate
- `main_client.py`: entry point for the 36.5k main model (10 Hz decisions / 60 Hz responses)
- `headon_client.py`: **legacy 46k 60 Hz entry point** and shared packet mapping
- `build_headon.py`: builds the main/Head-on one-file EXEs in a CPU-only PyTorch environment
- `verify_*`: local wire-protocol and executable checks

Note: the final 46.5k 10 Hz Head-on ZIP was produced in a separate, isolated build.
Do not run the legacy Head-on entry point here to regenerate the final submission.
For every release, check the payload SHA-256, iteration, decision rate, team name and wire-check results together.

10 Hz decisions / 60 Hz responses means a new control is computed every 6 state frames and the previous
command is held in between, so the number of responses differs from the number of network inferences.
Executables are built in a separate CPU-only PyTorch/PyInstaller environment so the training
environment's CUDA libraries are not bundled.

`tests/test_decision_rate.py` checks the decision-rate contract.
`tests/test_main_submission.py` is an integration test that uses local policy weights and cannot run
from a fresh clone.
