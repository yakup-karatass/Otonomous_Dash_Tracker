# Yakup's Project Session Log

**Owner:** Yakup  
**Branch:** `yakup`  
**Last updated:** 29 November 2026

This log records the work Yakup completed on the Autonomous Dash Tracker and
what remains for Mehmet. It is a running project history, not a safety or
durability certification.

## Work completed by Yakup

### Project direction and development environment

- Moved the project away from MATLAB and into a Python/OpenCV image-processing
  pipeline connected to ROS 2 and Gazebo Sim.
- Set up the ROS 2 Jazzy, Gazebo Harmonic, `colcon`, and Docker workflow used to
  build and run the simulation on the desktop.
- Connected Gazebo camera images to ROS through `ros_gz_image`, and connected
  velocity commands and odometry through `ros_gz_bridge`.
- Fixed the camera subscription QoS/transport integration so the ROS node
  receives the Gazebo sensor stream.
- Documented project setup, the technology stack, commands, validation results,
  and Yakup/Mehmet responsibilities in the README and handover files.

### Vehicle and road simulation

- Reworked the vehicle into a four-wheel Ackermann-steered model and corrected
  the wheel joint axes so the tires roll and front wheels steer in the vehicle
  plane.
- Built a 100 m by 24 m asphalt road with three equal 8 m sections, exactly two
  dashed divider paths, and two continuous outer border lines.
- Extended the last paired dash segments near the road end so the camera can
  observe lane markings farther along the course.
- Kept the existing `/camera/image`, `/cmd_vel`, and `/vehicle/odometry`
  project interfaces.

### Image processing and vehicle behavior

- Integrated the camera, bird's-eye view (BEV), enhanced image, and final mask
  into a four-panel debug window that shows marking status.
- Made a preliminary IPM trapezoid adjustment for the current camera and road.
  This is a scene-specific integration calibration; Mehmet still owns final
  IPM calibration and broader validation.
- Added road-surface support and valid-region handling to reject sky and black
  warp padding that could otherwise look like lane boundaries.
- Configured lane search around the two dashed center-lane boundaries and
  calibrated controller measurements for the simulation's 8 m lane width.
- Reduced lane-following defaults to 0.5 m/s and a 0.05 steering gain, and
  scaled Ackermann yaw rate with forward speed to limit steering overshoot.
- Added a marking stop gate: sustained loss of supported markings commands zero
  velocity after 0.45 seconds; three consecutive visible frames are required
  before movement resumes. A camera-frame watchdog also commands zero speed if
  image messages stop.

## Verification recorded

- The Python regression suite passed **12 tests** covering enhancement,
  controller behavior, lane-pair selection, paint evidence, stop/reacquisition,
  and warp-padding rejection.
- Gazebo reported the road SDF as valid.
- A 15-second ROS probe on the normal-start desktop run passed and measured
  **24.73 camera FPS**, **24.73 `/cmd_vel` messages per second**, and
  **23.93 odometry messages per second** at 320x180 camera resolution.
- In a controlled 1 m lateral-offset run, the car returned to within about
  **0.11 m** of lane center over 30 seconds, then held within about **0.02 m**
  for another 12 seconds. Peak yaw command was 0.03 rad/s.
- In a near-end run at 0.5 m/s, the camera lost supported markings at about
  **x = 43.27 m**. The vehicle commanded zero speed and remained stopped for a
  further 8 seconds. A separate blank-background check beyond the road also
  produced zero-speed commands.
- The desktop run uses software rendering. These checks do not establish
  long-term durability or real-vehicle safety.

## Mehmet's remaining responsibilities

1. Calibrate and document the final IPM source points against actual Gazebo
   camera frames; verify the road region, both lane boundaries, horizon, and
   invalid borders across supported resolutions and camera poses.
2. Validate and improve lane segmentation through dash gaps, distance, and
   perspective changes while preserving the current function contract or
   coordinating interface changes.
3. Implement and test stable solid-versus-dashed classification under glare,
   low light, fog, and partial occlusion. The current marking-type heuristic
   is provisional.
4. Review the existing processing window and improve mask/boundary overlays or
   confidence/status display where needed.
5. Keep overtaking policy separate from lane following. A dashed label alone
   must never authorize an overtaking maneuver.

See [Mehmet_Handover.md](Mehmet_Handover.md) for the detailed task list and
acceptance checks. The project overview and setup are in [README.md](README.md).

## Latest handoff state

Yakup's road geometry, vehicle integration, controller safeguards, debug view,
and preliminary IPM adjustment are implemented on `yakup`. The final IPM and
marking-segmentation work is handed to Mehmet for calibration and validation.
The desktop Gazebo simulation was stopped after the live demonstration at
Yakup's request.

### Yakup — 29 November 2026: scenario components

Merged Mehmet's Track B perception and camera placement. Added a single-visible-
dash plus solid-border regression for both travel lanes, which passed in Docker.
Added the nine-state controller, inverse-BEV HUD, metrics exporter, and a separate
ROS scenario adapter. Controller safety/transition tests, HUD/metrics tests, ROS
package build, and a synthetic-camera callback integration check passed in Docker.
These are component results. Measured calibration, automatic lane-change reference
coordination, simulation shutdown at completion, and a complete Gazebo lap remain
unfinished. The original ROS launch still uses the older controller by default.

### Yakup — 29 November 2026: live desktop diagnosis

Opened the integrated scenario visibly on the desktop. Captured real camera
and BEV images, compared wheel odometry with Gazebo model pose, replaced tiled
road contacts with a seamless foundation, added border contrast, and introduced
vision-polynomial lookahead steering. Sampled physical travel improved to about
13.16m with 1.4cm lateral displacement on the straight. Targeted curve samples
remained within the lane but were about 0.36–0.45m inside its center. Added HUD
hazard projection, packaged nominal calibration, and adjusted traffic placement.
These results do not establish a completed autonomous scenario; automatic lane
identity and clearance integration remain unfinished.

### Yakup — 29 November 2026: complete integrated scenario

Fixed the real empty-curve false-vehicle stop using a recorded Gazebo regression,
added saturation-edge and contour checks, and fixed recovery after false lead
detections disappear. Integrated visible destination-lane assessment and lane
identity transfer for the supplied isolated course. Widened the nominal BEV
calibration without moving Mehmet's camera.

Two complete camera-driven Gazebo runs traversed all nine FSM states, followed
the actual moving car, overtook, avoided the cone, returned to the original lane,
stopped at the crosswalk, exported CSV/JSON metrics and ended the launch. No
scripted state stepping or teleportation was used during these complete runs.
First run: 7,423 frames, 324.23s, 22.89 valid-frame FPS, 42.72ms mean callback
latency. Repeat with recording/viewer load: 6,783 frames, 352.54s, 19.24 FPS,
50.92ms. These are two scenario completions, not a durability claim.

Fixed braking steering against zebra-stripe distortion and ROS shutdown cleanup.
The final pending-service cleanup change passed three targeted ROS shutdown
checks; the complete runs preceded that cleanup-only fix. Recorded and inspected
a 40-second processing HUD video, exported M/M_inv and calibration scales, and
updated README, handover and verification evidence. The final suite has 50
Python tests plus two trajectory tests. Evidence and scope are recorded in
`reports/INTEGRATION_VERIFICATION.md`.

### Yakup — 29 November 2026: oval-only workspace cleanup

Removed the obsolete straight world/launch, old combined PID pipeline, legacy
ROS adapter and policy node, narrow calibration, old calibration capture/UI,
benchmark/weather helpers and their legacy-only tests. Current controller,
slow-vehicle helper, perception, calibration/export tools and measured run
artifacts are retained. No separate obsolete PID or speed artifact was found.

The oval road generator now preserves the vehicle/camera in the oval world
itself and no longer requires the deleted straight map. Regenerating it did
not change the world. Added a single root `start.sh` entry point, clean ROS
install rebuilds, WSLg display handling and LF shell checkout settings. Updated
README and workspace documentation so Mehmet uses the same startup command.
Pillow was removed from Python requirements because current modules do not use
it; requirements now match the tested NumPy/OpenCV stack.

The clean Docker headless startup passed all 26 retained Python tests and an
8.017-second live probe: 27.32 camera FPS, 28.32 command Hz and 27.57 odometry Hz.
The clean install contains only `oval.launch.py`, `scenario_node` and the
required `slow_vehicle_controller`. WSL instructions are based on official
Docker/Microsoft documentation; actual WSLg execution must be confirmed on
Mehmet's Windows machine.

The same `./start.sh` GUI path opened Gazebo and the processing HUD. Its
8.083-second probe measured 20.04 camera FPS, 13.24 command Hz and 19.55 odometry
Hz under software rendering. Trajectory tests and three pending-service shutdown
checks passed. The launcher now gives Docker a SIGINT stop signal; the GUI
smoke run and every child process exited cleanly with code 0 when stopped.
No simulation remains running after cleanup verification. The oval world and
current driving algorithms were unchanged, so this cleanup used startup/stream
checks rather than repeating the two previously completed full scenarios.

### Yakup — 29 November 2026: runtime weather and paired desktop windows

Fetched and fast-forward merged Mehmet's latest branch (`ee99bfd`) into `yakup`
before development. Inspected the Harmonic 8.11/Ogre2 world, Ackermann vehicle,
OpenCV HUD, root launcher and ROS/Gazebo bridge. Preserved Mehmet's 640x360
windshield camera/calibration, launch defaults and existing topic names.

Added a modular native `dash_environment` package, render-thread fog/night
controls, a persistent Gazebo client and two attached headlights. Replaced the
HighGUI window shell with PyQt5 while retaining its OpenCV perception/HUD code.
Sisli/Foggy, Akşam/Night and Reset weather pause first and hold the current
chassis pose, clock and FSM. Modes are exclusive; active-mode clicks restore
Day. Normal paused sensors hold their last image until Resume. Added a shared,
dynamic active-screen layout so HUD and Gazebo open left/right at full usable
height. Updated Docker dependencies and startup resource/plugin paths.

A real Night sensor test exposed a headlight pool incorrectly detected as a
near vehicle. Required straight bumper evidence with support for tilted bumpers;
added recorded-night and rotated-vehicle regressions. Preserved state on duplicate
paused image timestamps and integrated Qt/ROS shutdown. Callback smoke tests now
use a separate ROS domain to avoid publishing synthetic commands into a live run.

Live native-button tests passed mode switching, pause/resume, weather reset and
exact 50/50 geometry at the measured 1920x1080 work area. Six paused transitions
held exact simulation time/pose; real sensor captures showed fog/night/day
restoration and retained both lane boundaries. The 31 Python tests, two trajectory
tests, callback check and three service-shutdown checks passed. Screenshots and
JSON evidence are in `reports/weather_gui/` and `reports/weather_test/`.
Implementation details, reproducible commands and honest rendering/WSLg limits
are in `image_processing/gazebo_ws/WEATHER_CONTROLS.md` and
`reports/WEATHER_VERIFICATION.md`.

The complete desktop weather run finished all nine actual FSM states and stopped
at the crosswalk after Foggy final approach and Night on the last curve. It
processed 3,502 valid frames in 1,200.62 wall seconds (2.92 FPS, 51.78 ms mean
latency), including pauses/diagnostics under software rendering. All children
exited cleanly. Full metrics and raw weather-monitor evidence are retained in
`reports/weather_full_run/`; the verification report explains monitor reattachment,
isolated callback testing and the limits of the CTE/rate measurements.

The final clean build passed SDF validation and repeated native sensor/transition
checks on the finished source. An explicitly requested Gazebo world reset from
Night restored Day at simulation time 0 and the original spawn pose. Weather
buttons themselves never issue that destructive world reset. Evidence is in
`reports/weather_reset/`.

### Yakup — 30 November 2026: latest Mehmet merge and right-side BEV HUD

Fetched Mehmet's latest branch (`64be15b`, including `f5e5238`) and merged it into
`yakup`. Preserved the 250 Hz physics / 15 Hz camera settings, disabled sunlight
shadows, extended camera watchdog and revised closed-loop crosswalk approach.
Resolved the `scenario_node.py` conflict by retaining the Qt weather window and
its event loop/shutdown, rather than instantiating the additional OpenCV window
layout manager. Existing camera mounting/calibration and ROS topics are unchanged.

Moved Raw BEV and Enhanced BEV into a stacked column on the right of the HUD,
with perception status above them, leaving the left-turn camera view clear.
Live button verification exposed a pause/resume acknowledgement race; the Qt
worker now waits for the actual pause state before reporting completion.
Diagnostic screenshots now occur only after button actions, reducing status-poll
overhead. Added a separate output-directory option to the native GUI check so
historical screenshots are preserved.

The fresh desktop GUI tests passed all weather/toggle/reset/pause/resume actions,
exact pose/time preservation and 50/50 window placement. Inspected the real Night
HUD showing the right-side tiles and headlight illumination. Sensor transitions
retained both lane boundaries in Day, Foggy, Night and restored Day. The 32 Python
tests, two trajectory tests, duplicate-timestamp callback test and three shutdown
tests passed. Road regeneration preserved the camera, headlights and plugins in
a temporary world and remained semantically idempotent. New evidence is under
`reports/mehmet_merge_20261130/`; see `reports/MEHMET_MERGE_VERIFICATION.md`.

The first integrated Night finish test departed the road and was stopped for
inspection. Added same-frame crosswalk exclusion before lane fitting and retained
single-boundary temporal identity through turns; its image-center-crossing
regression failed before the fix. All 34 Python tests pass. Native finish fixtures
see the crossing in Day and Night. Added crosswalk/curvature status diagnostics,
road-departure detection and optional native final-approach captures to the full
run checker. Diagnostic fixture pose changes are separate from weather controls
and from the clean scenario tests.

The final clean desktop run completed all nine FSM states and stopped before the
crosswalk after Foggy and Night transitions, with no reset/teleport. The added
road-departure check passed. It processed 1,670 valid frames in 325.84 wall seconds
(5.13 FPS; 56.73 ms mean processing latency). All child processes exited cleanly.
The final verification report retains the earlier failure as well as the successful
run, native approach frames, metrics and all 34-test regression output. No simulation
is left running after verification.

### Yakup — 2 December 2026: weather safety debugging and paused handover

Worked from Mehmet baseline `88f14a3` on `yakup`. Added native scene-depth fog,
revised Night exposure, raw-color cone checks and recorded Foggy fixtures,
weather-aware ROS reacquisition, conservative following/divider permission,
destination clearance and body-centering diagnostics. These changes remain
uncommitted local work; no current-session delivery was pushed.

The latest offline suite passes 50 tests. An earlier intermediate `run9` finished
the mission, but the latest Night integration failed at 221.864 simulation
seconds: the vehicle left the road during FINAL_APPROACH without reaching the
final crosswalk stop. A previous continuous-Foggy run hit the cone; the newer
recorded-frame fix passes offline, but its full Foggy rerun is pending.

At Yakup's request, stopped all project simulation processes and created
[handover.md](handover.md) with code changes, failed/passed evidence, known limits,
remaining tasks and continuation commands. Docker showed no running containers
and no matching native project simulation processes remained. Full project
validation is incomplete; consult the handover before resuming.

### Yakup — 2 December 2026 (later): Night / Foggy driving fixes

Built a ground-truth camera dataset from the real renderer (3,276 frames, Day /
Foggy / Night, teleported poses with the red car and cone) and an evaluator
that scores the production pipeline against the known oval. It showed the old
tracker losing the bends (up to 4.6 m lateral error, cone never in its ROI), the
red car capturing the lane fit and hiding the divider, the zebra missed behind
the car and at Night, and false "lead vehicles" on zebra paint.

Replaced lane tracking with a three-line concentric-arc road model (comb Hough
vote, Gauss-Newton, Kalman), added a camera-silhouette occlusion mask, a
lane-aligned top-hat zebra detector, an odometry-integrated divider tape for
overtaking legality, lead memory, a predicted-geometry speed cap, a monotonic
crosswalk stop and a cone-blocked overtake abort. Dataset after
the fixes: worst-sequence p95 lane error 0.15 m (was 4.6 m), cone 30/30, zebra
24/24 in every weather including behind the red car, no false cones/crosswalks.

One full Night mission failed on an intermediate version (late overtake met
the cone and stopped astride the divider); it led to the divider tape and
abort. All later full missions completed all nine states without collision,
cone contact or road departure, including whole missions in continuous Night
and continuous Fog. A heading-damping control experiment made straight-road
following worse (0.6-0.8 m instead of <0.1 m) and was reverted; its runs are
kept and labelled. 64 offline tests, the ROS callback check and 3/3 shutdown
checks pass. Evidence: `reports/WEATHER_FIX_VERIFICATION.md` and
`reports/weather_fix_20261202/`. The desktop GUI path was not re-run; changes
are uncommitted.
