# Integration verification — 29 November 2026

Status: **incomplete; autonomous oval scenario acceptance failed**.

The merged code passes 45 offline tests, including a mocked path through all
nine FSM states. The ROS package builds. `oval.launch.py` starts the new
scenario adapter with exactly one command publisher and shuts the launch down
when that adapter exits. Final-stop export schedules adapter exit; successful
full-scenario shutdown has not been observed in Gazebo.

A provisional planar calibration was derived from nominal camera dimensions
(320x180, HFOV 1.5, ground-relative height 1.72m). It is diagnostic, not a
validated calibration artifact. Two real Gazebo runs reached LANE_KEEP_DASHED.
The first 8.021s probe measured 27.43 camera FPS, 27.68 command Hz, and 26.81
odometry Hz. Vehicle odometry showed 1.38m lateral displacement after roughly
16m forward travel. An experimental heading-feedback change did not remove
drift and was reverted. The second probe measured 27.69 FPS, 27.94 command Hz,
and 27.06 odometry Hz. Neither run completed a lap.

Remaining acceptance work:

- Validate homography and metric scales from actual settled camera poses and
  visible ground-plane reference points; verify tracking through oval curves.
- Resolve lane tracking/control drift before enabling autonomous lane changes.
- Produce fresh adjacent-lane clearance and confirm lane identity automatically;
  no such publishers currently exist in the integrated launch. Setting those
  inputs manually is not an autonomous scenario test.
- Correct scenario timing: with the slow car starting far ahead on the upper
  straight, the ego car may not catch it during the intended solid segment.
- Verify inverse-projected hazard markers (the current new HUD draws lane
  geometry and telemetry, but does not yet project obstacle overlays).
- Measure following distance, overtaking/cone margins, final braking location,
  metrics export and complete launch shutdown in an actual full Gazebo run.
- Record the calibration package and full-lap raw/enhanced recording for handoff.

Passing stream probes and mocked FSM transitions are not evidence of scenario
success or durability. No full-system success ratio is available yet.

## Follow-up: actual chassis-motion diagnosis

Desktop Gazebo testing exposed a difference between wheel-derived odometry and
actual model motion. The oval collision tiles were replaced with a seamless
foundation, a green surrounding surface was added for border contrast, and
camera-polynomial lookahead steering replaced offset-only steering (06dcbf0).

After these changes a world-pose sample at simulator time 37.238s reported
x=-24.8359m, y=-26.0140m versus spawn x=-38m, y=-26m: approximately 13.16m
forward displacement with 1.4cm lateral displacement. This is a sampled
straight-run result, not a maximum error over the entire run.

For a targeted curve check, the vehicle was repositioned to x=38m, y=-26m,
heading +X. Later samples were (45.2817,-25.0866) and
(47.9193,-24.2965). Relative to the outer-lane circle centered at (40,0)
with radius 26m, these are approximately 0.36m and 0.45m inside the lane
center, respectively. The vehicle remained inside the lane in these samples.
The complete curve and full scenario still require acceptance testing.

The repository now packages the nominal diagnostic calibration, and the HUD
projects hazard boxes. The solid section and slow-car spawn were moved earlier
(s=20..90m and s=30m), with the cone at s=170m. These layout changes pass SDF
validation and trajectory checks; actual traffic encounter timing remains to
be verified. The updated suite passes 46 Python tests plus two trajectory tests.
