# Latest Mehmet merge and right-side HUD — Yakup, 30 November 2026

Fetched and merged Mehmet's `64be15b` (and parent `f5e5238`) into `yakup`.
Preserved his 250 Hz physics, 15 Hz camera, disabled sun shadows, 1.5-second
camera watchdog and closed-loop crosswalk approach fixes. Camera mounting and
calibration did not change.

## Integration fixes

The `scenario_node.py` merge conflict was between Mehmet's OpenCV HighGUI layout
and the existing Qt weather window. Kept the Qt window, Gazebo render plugins,
weather buttons and shutdown lifecycle. The OpenCV layout helper is retained,
but the running node does not instantiate it or open another window.

Live button tests exposed an asynchronous pause-state race: a world-control
acknowledgement could precede the actual state update. The GUI now waits for the
requested pause/resume state before re-enabling controls and showing completion.
The test also polls for applied state. Diagnostic HUD screenshots now run only
after button actions, not after every routine status poll.

Raw BEV and Enhanced BEV are stacked in the right-side column, with lane/hazard
status above them. The left and center camera view remain unobstructed below
the telemetry bar. The layout itself does not change numerical processing.

The first full Night run missed the finish and left the road; captured failure
frames/state are retained. Corrected two perception weaknesses exposed while
investigating: detect/mask current-frame zebra paint before fitting lanes, and
retain the temporal identity of a single observed boundary rather than restarting
sliding windows around image center. The latter regression failed before the fix;
new tests cover both its image-center crossing and nearby/first-frame zebra paint.
Crosswalk approach remains closed loop until braking. Native Day/Night finish
fixtures both detect the crossing with two lane boundaries. Fixture capture uses
an explicit diagnostic vehicle-pose command and is distinct from the clean full
run and from non-destructive weather transitions.

## Verification

- Clean Docker/colcon build: both packages built successfully.
- 34 Python tests, two trajectory tests, duplicate-timestamp ROS callback test,
  and three pending-service shutdown tests passed. Tests publishing commands
  use isolated ROS domains. [Regression output](mehmet_merge_20261130/regressions.txt).
- Actual X11 clicks passed Foggy, Night, active-mode toggling, Reset weather,
  Pause and Resume. Both renderer modes agreed; weather transitions held the
  exact chassis pose/time and remained paused. Both windows measured 960x1080
  within the 1920x1080 screen work area.
  [Button/layout results](mehmet_merge_20261130/gui/results.json).
- Inspected actual captured HUDs in Day, Foggy and Night, confirming the new
  right-side column and visible headlight illumination.
  [Night HUD](mehmet_merge_20261130/gui/night_hud.png).
- Native sensor checks passed all six pause-first mode/toggle transitions and
  resumed processing without an FSM reset. Both lanes were detected in Day,
  Foggy, Night and restored Day. Mean image brightness was 153.92, 178.02,
  42.31 and 153.96 respectively.
  [Sensor/transition results](mehmet_merge_20261130/sensors/results.json).
- Road regeneration in a temporary directory preserved the complete vehicle,
  camera, two headlights and server plugins; retained 250 Hz/15 Hz settings;
  repeated regeneration was semantically idempotent.
  [Generator check](mehmet_merge_20261130/generator_check.txt).
- SDF validation passed; a short Day stream probe measured 5.44 camera FPS,
  5.44 command Hz and 11.24 odometry Hz under software rendering.
  [Probe](mehmet_merge_20261130/day_stream_probe.txt).

The initial failing GUI-test trace and first failed driving run are retained separately; it prompted the
pause-state fix. Historical November 29 reports are unchanged. Fog still uses
the flat-road ray approximation documented in the weather guide. Native paused
sensors refresh after Resume; WSLg placement still needs testing on Mehmet's PC.


## Final clean full-run result

The final source completed all nine FSM states in the real desktop Gazebo/Qt
simulation: following, overtaking, cone avoidance, return to original lane,
Foggy final approach, Night on the final curve, and STOP_AT_CROSSWALK with
`finished: true`. No reset or teleport was used during this complete run.
The car briefly returned from FOLLOW to SOLID and then reacquired the lead after
the initial GUI weather exercises; the controller's actual transitions are retained.
Both mid-run weather changes held pose/time/state while paused, then resumed.
The known-oval road-departure check passed. Maximum recorded final-approach
chassis-center deviation from the road centerline was 2.48 m
(the supplied road half-width is 4 m; the right lane is centered 2 m outwards).
This is separate from perception CTE and does not measure full-body clearance.

The run processed **1,670 valid frames over 325.84 wall-clock seconds**, averaging
**5.13 FPS** and **56.73 ms** callback processing latency. Short Day/Foggy probes
measured 5.44/5.20 camera FPS. These software-rendered measurements include GUI
and verification overhead. All Gazebo/ROS child processes exited cleanly with
launch exit code 0; no simulator remains running.

[Full metrics](mehmet_merge_20261130/full_run/summary.json),
[frame metrics](mehmet_merge_20261130/full_run/frames.csv), and
[weather/road/state evidence](mehmet_merge_20261130/full_run/scenario_check.json)
are retained, with native final-approach camera captures. The archived first
failed driving run is not counted as a success. One successful run after fixes
is not a statistical reliability/durability estimate. Obstacle distances retain
the existing BEV-near-row origin; this test does not establish bumper-distance
calibration or a precise final stopping margin.
