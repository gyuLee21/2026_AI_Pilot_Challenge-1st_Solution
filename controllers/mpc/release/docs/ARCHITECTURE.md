# MPC architecture and mathematical contract

## Layers

There is no separate hand-coded lead/lag tactical state machine. Every 0.1 s, the controller directly evaluates
candidate control sequences from the current state in a receding-horizon loop.

```text
MPCCommandPolicy
  └─ public UDP packet → internal state and causal angular-rate estimate
MPCActionProvider
  ├─ called at 60 Hz, replans only at 10 Hz
  └─ holds the previous action for the 5 frames in between
TargetMotionPredictor
  └─ decaying extrapolation of opponent velocity/acceleration/ground-track turn rate
MPCPlanner
  ├─ warm start by shifting the previous CEM distribution by 0.1 s
  ├─ symmetric Gaussian candidates + a small generic BFM maneuver library
  └─ two mean/std updates from the elites
NativePredictor
  └─ 60 Hz rollout of each candidate in a standalone 6-DoF model
```

## Frames

Positions and world velocities use NED:

- `N`: positive north
- `E`: positive east
- `D`: positive down

Packet velocities are in the body frame:

- body `x/u`: forward along the nose
- body `y/v`: right
- body `z/w`: down

`src/mpc/transforms.py` converts body velocity to NED velocity using the Euler attitude. Network Euler angles are in
degrees; internal angular rates and rigid-body dynamics use radians.

So that a wrap from `179° → -179°` does not look like a huge angular rate, ownship and target `p/q/r` are estimated
from the SO(3) relative rotation.

## Opponent trajectory prediction

The opponent prediction uses only the current and previous public samples.

1. Estimate acceleration from the NED velocity difference and clip it to 80 m/s².
2. Estimate the turn rate from the wrapped heading difference of the horizontal ground track and clip it to ±1.5 rad/s.
3. Low-pass filter the acceleration and turn rate.
4. Decay them exponentially into the future with time constants 1.25 s / 1.5 s.
5. Build a 2 s trajectory at 60 Hz.

The opponent's policy, controller or future actions are neither read nor assumed.

## CEM optimization

One action knot has four values:

```text
roll, pitch, rudder, throttle
```

With four 0.5 s knots, each candidate has shape `[4, 4]`. CEM evaluates 48 candidates twice and updates the mean and
std from the top 1/6.

Random candidates are drawn as `noise` / `-noise` pairs to reduce left/right sampling bias. Only the following generic
candidates are added:

- the previous optimal mean
- holding the previous actual action
- a level pull
- relax and decelerate
- three strengths of a symmetric bank-then-pull

No candidate branches on detecting a particular opponent's behavior.

## Standalone C++ predictor

`native/reduced_predictor` does not link to or call the competition DLL. It implements on its own:

- aerodynamic force/moment equations and tables generated from the F-16 XML
- mass, inertia and geometry coefficients
- F100 thrust tables
- ISA atmosphere
- quaternion rigid-body dynamics
- midpoint integration
- FCS PID/actuator/engine-spool approximation

The two XML files are kept alongside to document the provenance of the coefficients and the runtime-asset contract.

## Cost function

Conceptually, the utility of each 60 Hz prediction step is:

```text
dt × (
  + damage_dealt_weight × predicted_damage_dealt
  - damage_taken_weight × predicted_damage_taken
  + attack_geometry
  + control_zone
  + closure_utility
  + nose_advantage
  - enemy_threat
  - far_range
  - overshoot
  - ground_risk
  - envelope_risk
)
- control_slew
```

At the end of the horizon a terminal geometry term combining attack, control zone, nose advantage, closure and threat is added.

Meaning of the main terms:

- `attack_geometry`: a smooth potential whose unique maximum is ATA 0°
- `control_zone`: prefers a small ATA and being inside the effective range of the current phase at the same time
- `nose_advantage`: relative advantage `enemy ATA - own ATA`
- `threat_geometry`: larger risk the smaller the enemy ATA and the closer than 12,000 ft
- `closure`: prefers closing at long range and about 20 m/s closure at short range
- `overshoot`: suppresses excessive closure inside 1,800 ft
- `ground/envelope`: suppresses low altitude, sink, low/high speed, large AoA and sideslip

The exact equations are in `damageRate`, `attackPotential`, `threatPotential`, `controlZonePotential`,
`closureUtility`, `scoreStep` and `terminalScore` in `reduced_predictor.cpp`.

## Application and fallback

Only the first knot of the best candidate is applied for 0.1 s before replanning. If the native computation fails or an
action is non-finite, the last valid action is held and `PlanResult.fallback=True` is recorded. There were zero fallbacks
in the normal validation runs.
