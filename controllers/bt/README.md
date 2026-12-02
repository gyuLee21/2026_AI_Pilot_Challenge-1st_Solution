# Behavior-tree controllers

`aip_dcs/BehaviorTree/BT_Content/` contains the custom node sources from the team's AIP_DCS project.

- `Competition/`: threat and engagement-geometry conditions, maneuver selection
- `BlackBoard/`: shared observation and maneuver state
- `Decorator/`, `Service/`, `Task/`: condition checks, state updates, action nodes
- `Functions.*`: shared BT computations

This folder is **a source overlay for the SDK, not a standalone program**.
Apply it at the same relative path in the original SDK and build it inside the AIP_DCS project.
Original dependencies such as BehaviorTree.CPP headers/implementation, Geometry and project files are required separately.

Neither the full competition SDK nor other teams' BT DLLs are copied here.
Opponent binaries/XML for testing are managed locally under `artifacts/models/bt/`.
Do not assume a particular DLL was built from this source based on folder names alone.
Because SDK code and custom changes live together, the SDK's original terms apply.
