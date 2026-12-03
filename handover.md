# Project handover — Yakup

Prepared: **2 December 2026**. Project: **Autonomous Dash Tracker** (`Otonomous_Dash_Tracker`).

## Current status — Night / Foggy fixes (later session, 2 December 2026)

**The Night and Foggy driving problems are fixed and verified on the current
working tree.** Full closed-loop missions with the final source completed all
nine states with no collision, cone contact, road departure or solid-line
overtake: continuous Night, continuous Fog, continuous Day, Night→Fog→Night
and Fog-late (details and the one failed intermediate run are in
[reports/WEATHER_FIX_VERIFICATION.md](reports/WEATHER_FIX_VERIFICATION.md)).
70 offline tests, the ROS callback check and 3/3 shutdown checks pass.

What was wrong and what changed (all classical OpenCV/NumPy):

1. **Road tracking** — the old sliding-window tracker lost the 24 m bends (up to
   4.6 m lateral error) and never recovered; the cone ROI followed the wrong
   lane. Replaced by a structured three-line road model (comb Hough vote +
   Gauss-Newton fit of concentric arcs in metric BEV space, Kalman filter).
   Steering lookahead and body offset come from the exact arc model.
2. **Red car corrupting the lane fit / hiding the divider** (the previous Night
   `FINAL_APPROACH` departure) — its camera silhouette is warped into BEV as an
   occlusion mask; occluded pixels never vote for lanes or count as dash gaps.
3. **Zebra missed at Night and behind the car** — lane-aligned rectification +
   white top-hat + stripe-pitch test; the crossing is masked from lane and
   vehicle detection (no more "zebra = lead car").
4. **Overtake legality while following closely** — an odometry-integrated
   divider tape replaces consecutive-frame votes; an early overtake aborts if a
   cone blocks the destination lane.
5. **Control** — lead-vehicle memory (never assumes the gap grows), speed cap
   on predicted geometry, monotonic crosswalk stop.

New tools: `gazebo_ws/tools/capture_dataset.py` (ground-truth Day/Fog/Night
camera dataset), `evaluate_dataset.py` (scores perception against the known
oval), `oval_geometry.py`, and `check_weather_safety.py --initial-weather`.
The recorded dataset is kept locally in `datasets/` (git-ignored, ~97 MB).

**3 December follow-up:** the car no longer stops mid-mission (false "other
lane blocked" / "lead" on the bend, mis-ranged red car) and no longer sways
after the cone return (stale-frame camera queue). Desktop GUI runs in
continuous Night and continuous Fog completed with no stops before the
crosswalk — see the follow-up section of the verification report.

Earlier note (now done): the desktop GUI path (Qt HUD window + buttons) was not re-run in
this session — validation used headless runs and an offline HUD render check.
Run `./start.sh` once on the desktop before presenting. All changes are still
uncommitted local work.

The sections below are the earlier handover, kept for history; the blockers in
"Current blockers" are resolved as noted there.

## Read this first (earlier status, superseded by the section above)

**The project is not fully validated. The latest integrated Night run failed.**
The newest offline regression suite passes 50 tests, but the car subsequently
left the road during `FINAL_APPROACH` and never reached the final crosswalk stop.
A previous complete Night run succeeded on an earlier intermediate revision;
that success must not be attributed to the current working tree.

At Yakup's request, all project simulation processes have been stopped. Docker
reports no running containers, and no matching native Gazebo / project ROS
processes were found. Nothing needs to remain running to use this document.
Do not start another simulation until development/testing is resumed by Yakup.

This handover records actual implementation, failures, evidence and remaining
work. It does not replace or redistribute the agreed responsibilities in
[Task_Handover.md](Task_Handover.md).

## Repository and delivery state

- Working branch: **`yakup`**.
- Local HEAD: **`88f14a3`**, Mehmet's “Optimize Gazebo RTF, fix front headlight placement, and clamp lead-vehicle bbox height”.
- Local Git status reports **one commit ahead of the locally recorded `origin/yakup`**. No new fetch was performed while preparing this document; that comparison is not a fresh remote audit.
- The weather-safety development described below is **uncommitted local work**.
  No commit or push of these changes was made during this handover.
- Modified tracked files and new untracked files both matter. Do not use
  `git reset --hard`, `git clean`, or replace the working tree with a remote
  checkout when continuing: this would discard fixes, fixtures and evidence.
- A fresh clone will not contain this local work. Sharing this document alone
  does not transfer the implementation. Transfer the working changes and new
  files, or explicitly agree on a WIP commit, before changing computers.

Start a resumed session with `git status --short --branch` and `git diff`.
Do not assume every older report describes the current source version.

## Project aim and current architecture

The car follows an oval using classical camera image processing, identifies
solid versus dashed dividers, follows a slow car, overtakes only when allowed,
avoids an orange cone, returns to its original lane, and stops before a zebra
crossing. There is no MATLAB Engine, YOLO or neural-network dependency.

The inspected environment uses:

| Component | Current implementation |
| --- | --- |
| ROS | ROS 2 Jazzy in the project Docker image |
| Simulator | Gazebo Sim Harmonic 8.11, Ogre2; not Gazebo Classic |
| Vehicle | Ackermann `dashbot` in `image_processing/gazebo_ws/src/dash_lane_tracker/worlds/oval_world.sdf` |
| Camera | Mehmet's existing 640×360 windshield camera, 15 Hz; HFOV parameter 1.5 rad |
| Physics | Existing 250 Hz configuration |
| Vision | Python, OpenCV, NumPy; raw camera → preprocessing / BEV → lane, divider, actor and crosswalk perception |
| GUI | PyQt5 weather/HUD window, OpenCV-rendered panels; Gazebo Qt window |
| Startup | Root `./start.sh` → Docker `dash-oval` → `oval.launch.py` |

Raw and enhanced BEV panels remain on the **right** of the HUD. The two windows
use the existing automatic half-screen placement. Foggy, Night, Reset weather
and Pause/Resume controls remain present.

The nine-state sequence is unchanged:

1. `START_LAUNCH`
2. `LANE_KEEP_DASHED`
3. `LANE_KEEP_SOLID`
4. `FOLLOW_SLOW_VEHICLE`
5. `OVERTAKE_LANE_CHANGE`
6. `CRUISE_ADJACENT_LANE`
7. `AVOID_CONE_LANE_CHANGE`
8. `FINAL_APPROACH` — original lane, crosswalk detection armed
9. `STOP_AT_CROSSWALK`

The existing `/camera/image`, `/cmd_vel` and `/vehicle/odometry` interfaces are
preserved. Controller decisions use camera evidence and odometry. Simulator
actor poses and map coordinates are used by the verification tools only.
No camera relocation, road redesign or vehicle-physics redesign was made in
this weather-safety work.

## Problems that prompted this work

Yakup observed false orange-cone detection and worse lane tracking after a Night
transition. In Foggy mode the car could lose the front car, collide, or authorize
an overtake while the nearby divider was still solid. Debugging also exposed
unsafe lane-return clearance, missed fog-desaturated cones, and final-approach
tracking failures. These are safety issues; passing an image-only regression
is insufficient to declare them resolved.

## Implemented local changes

These changes exist in source, but their combined current version has not passed
all integrated acceptance tests.

### Native fog and Night rendering

`WeatherRenderer.cc` now renders a native D32 scene-depth target for the viewport
and RGB camera. Fog transmission is `exp(-0.025 × ray_distance)` using the actual
camera projection coefficients. This replaces the ground-plane approximation
which incorrectly fogged elevated vehicle bodies using the distant road below.
It is homogeneous depth fog, not volumetric scattering. Transparent surfaces
that do not write depth inherit the depth behind them.

The depth scene pass remains active even in Day/Night. An earlier attempt to
skip it caused an Ogre texture-layout exception; density zero now preserves the
original image while the pass still incurs rendering cost. Ogre Common header
lookup was added to CMake for the new compositor implementation.

Night ambient is `(0.14, 0.16, 0.20)` and headlight intensity is 1.5, reduced from
8. Headlight diffuse/specular color is neutral `(0.95, 0.97, 1)`. Mehmet's existing
front placement and dipped-beam direction are retained. Fog and Night remain
exclusive, with weather changes pausing first and preserving vehicle pose.

### Weather-aware ROS reaction

`oval.launch.py` bridges versioned `/environment/state` into ROS. The scenario
node rejects older revisions, publishes a zero command on a weather change and
acquires four new perception frames before advancing the FSM again.

FSM state, lane identity, maneuver distance and lane geometry are preserved.
Previously travelled physical dashed distance is also preserved, while visual
divider votes are cleared and must be freshly confirmed. Clearing the spatial
history as well caused a cone/clearance deadlock in an intermediate test.
Paused cameras retain their previous frame; the new weather image appears after
Resume. A held HUD image during pause is expected, not a fresh sensor preview.

### Segmentation and obstacle detection

- Lane paint uses a bounded row-adaptive contrast floor to retain dim/foggy
  markings. Warm cone-like pixels are excluded from lane fitting.
- Cone color checks use **raw BEV**, before enhancement and sharpening. Current
  limits include HSV hue 8–24, saturation ≥45, value ≥50; LAB a≥132, b≥135;
  pigment differences R−G≥10 and G−B≥10. Tall BEV cones may have aspect ratio
  as low as 0.10; car-sized warm regions are rejected.
- The lowered saturation threshold was introduced after an actual Foggy cone
  was missed. A recorded native Foggy-cone regression now passes.
- A supplementary lead-car cue operates in original camera pixels for the
  supplied **red actor**, using HFOV and approximate painted-cabin dimensions
  1.48×1.9 m, corrected by lane tangent. Generic bumper detection remains as
  fallback. This is scene-specific apparent-width ranging, not a calibrated
  general-purpose object-distance sensor.
- Reported camera lead distance is relative to the BEV near plane. It must not
  be treated as a certified physical bumper gap; verifier gaps use actor poses.
- Fresh nearest-80-row lane fits provide a body-centering reference. This is
  extrapolated behind the BEV near plane and can be noisy. **Steering still uses
  the global Kalman-filtered lane polynomials at the 10 m lookahead.**

### Following and lane-change safety

A missing followed vehicle now causes braking and retained FOLLOW state rather
than an eight-miss escape to cruising. Destination-lane visibility and obstacle
checks can block a maneuver; a confirmed destination obstacle brakes immediately.

Nearby solid/unknown evidence revokes stale DASHED votes. A nearby gap must be
observed and enough odometry accumulated to cover the camera blind region:
`5 m near plane + 0.88 m camera offset + 2 m half vehicle length = 7.88 m`.
Fresh visual confirmation is still required: seven frames for overtaking and
five for return. No map position grants driving permission.

Lane-change progression uses an 18 m maneuver and a forward pursuit reference;
completion additionally checks target-lane identity and body-centering over five
frames. Cone detection is latched through relevant states and its distance is
consumed by odometry. Early cone stand-off and a guarded overtake-abort path were
added. These guards can produce conservative waits and require integrated testing.

Native float/bool conversion prevents NumPy values from breaking status JSON.
The HUD exposes weather reacquisition, destination occupancy, cone/lead status
and estimated body offset. World status now includes lead pose/yaw for diagnostics
and verification, not controller input.

## Current blockers and unverified behavior

> **Resolved later on 2 December 2026** — blockers 1–3 below were diagnosed and
> fixed; see the status section at the top and
> [the fix verification](reports/WEATHER_FIX_VERIFICATION.md). Root cause of 1:
> the followed red car's warped body captured the lane fit, its detection then
> dropped and the controller accelerated; the zebra behind it was never found.

### 1. Latest Night run: final approach leaves the road — RESOLVED

[Latest results](reports/weather_safety_20261202/verified_night/results.json),
[failure image](reports/weather_safety_20261202/verified_night/failure.png),
[checker log](reports/weather_safety_20261202/verified_night.log).

Observed: all states through `FINAL_APPROACH` were reached, but
`STOP_AT_CROSSWALK` was not. At simulation time **221.864 s**, chassis position
was approximately **(−35.2084, −28.0809, 0.0400) m**, yaw **−0.4000 rad**.
The road-departure check failed. The run was paused, then stopped for handover.
This is an actual failed integration test, not an acceptable completed lap.

Root cause is **not conclusively diagnosed**. Investigate final-curve exit,
crosswalk visibility behind the lead car, zebra contamination of lane fitting,
and lag in global filtered steering geometry. Current crosswalk pre-detection
uses the previous ego-lane ROI; dense zebra suppression requires at least five
narrow peaks, so partially visible stripe groups may be missed.

Possible experiments, **not implemented fixes**: replay the failed frames;
compare fresh near geometry with global steering geometry; detect three or more
regularly spaced short zebra stripes with safeguards against ordinary road
lines; consider adjacent same-carriageway crosswalk evidence when the lead car
occludes the ego lane. Diagnose before changing thresholds or controller inputs.

### 2. Continuous Foggy cone avoidance — RESOLVED (verified `all_fog`, `final_all_fog`)

[Earlier Foggy results](reports/weather_safety_20261202/continuous_fog/results.json),
[failure image](reports/weather_safety_20261202/continuous_fog/failure.png).
At **130.948 s**, position approximately **(27.4607, 22.0434) m**, the verifier
reported a vehicle-footprint/cone intersection while still in
`CRUISE_ADJACENT_LANE`. Fog reduced orange saturation below the old threshold.
The subsequent pigment/shape fix passes the recorded regression, but **no full
continuous-Foggy run has been repeated on the newest source**. Do not mark this
scenario fixed end-to-end yet.

### 3. Current-source ROS and GUI checks — ROS checks pass; desktop GUI still to re-run

Earlier callback, shutdown, service and button tests passed on earlier source
versions. The newest callback test now expects retained physical dashed distance
and fresh visual votes; that exact version needs rerunning. The actual desktop
button matrix also needs rerunning after the latest rendering/reacquisition work.
Historical Nov30 GUI evidence does not establish current Dec2 acceptance.

### 4. Remaining practical limits

The red-car cue depends on actor color, dimensions and camera calibration.
Body-offset extrapolation and conservative clearance can cause waits or noisy
lane identity. The fog depth pass has a rendering cost even with fog disabled.
Forward-camera clearance assumes the supplied isolated oval with no rear traffic;
it is not a general road-driving safety system. No durability or statistical
success-rate claim is justified by the tests so far.

## Test evidence and what it proves

Evidence root: [reports/weather_safety_20261202](reports/weather_safety_20261202).

| Test / run | Result and interpretation |
| --- | --- |
| Latest offline Python suite | **50 passed in 1.89 s**; see `latest_python_checks.txt`. Regressions only, not full simulation acceptance. |
| `run5` | Reached finish, but JSON serialization errors and a weak center-distance collision checker prevent clean acceptance. |
| `run6` | Stronger footprint checker caught an unsafe return into the lead car; subsequent destination checks/braking changed. |
| `run7` | Cone-footprint intersection; subsequent maneuver reference, cone latch and stand-off changed. |
| `run8` | Interrupted clearance deadlock; subsequently preserved physical dashed-distance history across weather changes. |
| `run9` | **Earlier intermediate version** completed all nine states with no sampled collisions/road departure and clean shutdown. Not the latest-source result. |
| `continuous_fog` | Failed cone intersection; later offline cone fix has not had a full Foggy rerun. |
| `verified_night` | **Latest integrated run failed** final-approach road departure; current blocker. |

Historical `run9` measurements: **8.07 FPS**, **68.08 ms mean callback latency**,
**10.50 m minimum straight following bumper gap**, and **0.086 m maximum straight
following lane error**. Metrics are in `full_run9/summary.json` and `frames.csv`.
These values describe that earlier run and are neither current acceptance metrics
nor guaranteed performance. First pass authorization occurred around course
position 92.49 m; the verifier's known solid section ends at 90 m.

Earlier incomplete/debug runs are retained. `completed: false` remains incomplete
even if `error` is null. Do not aggregate changing source versions into a single
success percentage. No sustained endurance test has established durability.

The new `check_weather_safety.py` tests pause/time/pose preservation, early solid
section authorization, straight following, oriented ego/lead footprints, cone
clearance, road departure and final completion. It uses 4×2.1 m rectangular
vehicle footprints and a 0.3 m cone radius. Checks sample poses; they are **not
Gazebo contact-sensor measurements**. Road departure currently checks chassis
centre deviation, not the whole vehicle footprint. A future verifier should
also bound crosswalk passage/lap count explicitly. Some empty-result JSON cases
may contain nonstandard Infinity. These are known verifier limitations.

## File map for the next developer

Paths below are relative to the repository root.

| Area | Files |
| --- | --- |
| Native rendering/build | `image_processing/gazebo_ws/src/dash_environment/src/WeatherRenderer.cc`, `CMakeLists.txt` in that package |
| Native diagnostic status | `image_processing/gazebo_ws/src/dash_environment/src/WeatherServer.cc` |
| Scenario / mode bridge | `image_processing/gazebo_ws/src/dash_lane_tracker/dash_lane_tracker/scenario_node.py`, `launch/oval.launch.py` |
| Headlight color | `image_processing/gazebo_ws/src/dash_lane_tracker/worlds/oval_world.sdf` |
| Perception / raw image metadata | `image_processing/python_bridge/preprocessing.py`, `perception_pipeline.py` |
| Lane / actor segmentation | `image_processing/python_bridge/lane_perception.py`, `obstacle_perception.py` |
| Maneuver safety / FSM | `image_processing/python_bridge/lane_change_support.py`, `fsm_controller.py` |
| HUD | `image_processing/python_bridge/hud_logger.py` |
| Regressions | `image_processing/python_bridge/tests/test_weather_sensor.py`, `test_scenario_controller.py` |
| New recorded fixtures | `image_processing/python_bridge/tests/fog_lead_fixture.png`, `fog_cone_fixture.png` |
| New live verifier | `image_processing/gazebo_ws/tools/check_weather_safety.py` |
| Callback checks | `image_processing/gazebo_ws/tools/check_scenario_callback.py` |
| Existing desktop button checks | `image_processing/gazebo_ws/tools/check_gui_weather.py` |
| Documentation / evidence | `README.md`, `session.md`, `image_processing/gazebo_ws/WEATHER_CONTROLS.md`, `reports/WEATHER_SAFETY_VERIFICATION.md`, this document, and `reports/weather_safety_20261202/` |

The new fixtures, live checker and reports are untracked until explicitly added
to Git. Build/install/log directories are generated; startup rebuilds the ROS
workspace so stale installed files do not override source.

## How to resume and test later

These are instructions for the next session; they were **not executed while
preparing this handover**.

1. Read this document, inspect `git status`/`git diff`, and retain local changes.
2. Inspect the latest Night failure image, JSON samples and launch log
   (`stopped_latest_launch.log`). Reproduce/diagnose before making another fix.
3. Run the offline regressions after each meaningful change. With the project
   dependencies installed, the suite lives at
   `image_processing/python_bridge/tests`; inside the container its absolute
   path is `/workspace/image_processing/python_bridge/tests`.
4. Use the canonical startup on an awake Linux desktop / working WSLg session:

   ```bash
   ./start.sh
   ```

   Use `DASH_GUI_CAPTURE=1 ./start.sh` for native GUI capture tests.
   `./start.sh --rebuild-image` rebuilds image dependencies when required.
   Do not select obsolete launchers or run a second independent controller.
5. In a second terminal, attach early to the fresh run, before its first FOLLOW
   section. Run only one weather-driving checker at a time:

   ```bash
   docker exec -it dash-oval bash
   source /opt/ros/jazzy/setup.bash
   source /workspace/image_processing/gazebo_ws/install/setup.bash
   export GZ_PARTITION=autonomous_dash_tracker
   python3 /workspace/image_processing/gazebo_ws/tools/check_weather_safety.py \
     --late-weather night \
     --output /workspace/reports/weather_safety_next/night
   ```

   The checker enters Night during FOLLOW, then Foggy, then Night for the later
   mission. It pauses on failure. Start a **separate fresh scenario** for
   `--late-weather fog` and a different output directory; that option keeps
   Foggy through the cone and finish. Never overwrite the failure evidence.
6. Rerun the current callback and shutdown checks using their documented setup.
   Run `check_gui_weather.py --output <new-directory>` separately from the live
   mission checker. Verify buttons with the actual visible GUI, including active
   mode toggles, Reset weather, Pause/Resume and right-side BEV/window placement.
7. Stop the project after testing:

   ```bash
   docker stop dash-oval
   ```

   `start.sh` uses an automatically removed container. If an abnormal exit leaves
   a stopped container of that name, inspect it before removing it; do not remove
   unrelated containers. A fresh run rebuilds package artifacts.

## Acceptance checklist before claiming completion

- Latest unchanged source passes offline, ROS callback and shutdown checks.
- Fresh Night-late and Foggy-late scenarios both finish all nine states and stop
  before the actual final crossing, without road departure or an extra lap.
- No false remote cone detections; the real cone is detected early and avoided.
- No lead-car/cone footprint intersections, no solid-divider overtake, and safe
  following/return clearance throughout the run.
- Weather changes hold simulation time and exact pose while paused; resume
  reacquires imagery without resetting FSM/pose or restarting Gazebo.
- Actual desktop buttons and split-screen/right-BEV behavior pass on current code.
- Launch logs contain no unexpected ERROR, exception, traceback or rendering crash;
  child processes stop cleanly.
- Record the exact source revision/diff, environment, FPS/latency and safety
  metrics for each run. Keep failed runs alongside successful ones.
- Review the complete diff, then commit/push to **`yakup`** after validation, or
  explicitly label any requested intermediate delivery as WIP.

Do not disable obstacle detection, weaken the collision checker, authorize by map
pose, alter Mehmet's camera to conceal a failure, or report a historical pass as
current acceptance. The immediate development priority is the latest Night
final-approach failure, followed by a complete newest-source Foggy verification.
