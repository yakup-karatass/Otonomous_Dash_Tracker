# Weather and GUI verification — Yakup, 29 November 2026

Baseline: Mehmet `ee99bfd`, merged into `yakup` before implementation.
Actual stack: ROS 2 Jazzy, Gazebo Sim Harmonic 8.11.0, Ogre2, Docker,
Linux/Xwayland; software OpenGL rendering. The original OpenCV HUD renderer
is hosted by a PyQt5 window. Camera mounting/calibration and ROS topics were
preserved.

## Completed checks

- Clean colcon startup built both packages and opened the two real desktop
  windows. Dynamic work area 1920x1080; HUD `(0,0,960,1080)`, Gazebo
  `(960,0,960,1080)`. These are measured results, not coded resolutions.
- Native X11 button events exercised Foggy, Night, active-mode toggle,
  Reset weather, and pause/resume. Both renderers agreed on the mode.
  [GUI results](weather_gui/results.json) and screenshots are retained.
- Six frozen-pose transitions preserved simulation nanoseconds, chassis
  position and rotation (absolute tolerance 1e-8) and kept physics paused.
  No vehicle-pose/reset operation was used for a weather transition.
- Native RGB sensor captures changed with the render scene: mean pixel
  brightness Day 154.06, Foggy 177.66, Night 40.84, restored Day 153.96.
  Both lane boundaries were detected cold in all four captures.
  [Sensor/transition results](weather_test/results.json).
- A final clean build passed SDF validation and repeated the real sensor/mode
  checks with the finished source. An explicit Gazebo world reset from Night
  restored Day, paused simulation time 0, and the original spawn pose;
  [reset-check evidence](weather_reset/results.json).
- 31 Python perception/controller/HUD tests passed, including a recorded
  headlight-pool false-vehicle regression and tilted-vehicle compatibility.
- Two trajectory continuity/geometry tests, ROS callback duplicate-timestamp
  preservation, and three in-flight-service shutdown checks passed.
  Callback tests now use an isolated ROS domain so their synthetic messages
  cannot command a running simulation.

## Complete desktop driving run

[Full metrics](weather_full_run/summary.json), [raw frame metrics](weather_full_run/frames.csv),
and [mid-run weather checks](weather_full_run/scenario_check.json) are retained.
All nine actual controller states completed, including following, overtaking,
cone avoidance and the final crosswalk stop. Foggy was held/resumed during
FINAL_APPROACH at simulation time 98.427 s; Night was held/resumed on the final
curve at 114.610 s. Both held-pose/time/FSM checks passed. All Gazebo/ROS processes
then exited cleanly with launch exit code 0.

The measured run processed 3,502 valid frames over 1,200.62 wall-clock seconds:
2.92 valid-frame FPS, 51.78 ms mean processing latency. Short live probes measured
2.61 camera FPS in Foggy and 2.82 in Night. Full-run elapsed time includes pauses
and diagnostic capture overhead. One completed weather scenario is not a
statistical success-rate or durability estimate.

The monitor was reattached during FINAL_APPROACH after its earlier 650-second
wall timeout was too short for software rendering; its default timeout is now
1,800 seconds. The controller's independent exported transition list covers all
nine states without a controller reset. The monitor's raw trace also includes
synthetic START_LAUNCH messages from an earlier callback check on the shared ROS
domain; those are not vehicle FSM transitions. The callback tool was subsequently
isolated on ROS domain 79 and rechecked. The maximum exported perception CTE was
196.25 cm, including intentional lane changes and crosswalk geometry distortion;
it is not ground-truth lane-departure error. The final Hough fallback for tilted
bumpers was regression-tested separately; the full running interpreter used the
preceding straight-row check, which already completed the real follow/overtake.

## Scope and practical limits

The fog is applied globally inside both renderers, including the sensor camera;
it uses exponential transmission and ground-plane ray distances. Road distances
are exact; elevated-object depths are approximate. It is not full volumetric
scattering. Headlights are real model-attached SDF spotlights.

Paused Gazebo does not publish new normal sensor frames: the viewport changes
immediately and the HUD refreshes after Resume. No physics steps are injected
for preview. WSLg window placement has not been tested on Mehmet's Windows PC.
Software rendering substantially reduces wall-clock camera FPS; simulation-time
FPS shown by the existing HUD is not wall-clock throughput. The live probe JSONs
under `weather_gui/` report actual wall-clock rates, including overhead from the
GUI and diagnostic captures. These checks are not a long-duration reliability
or general-road safety claim.

See [the feature and test guide](../image_processing/gazebo_ws/WEATHER_CONTROLS.md)
for startup, APIs and the implementation-file map.
