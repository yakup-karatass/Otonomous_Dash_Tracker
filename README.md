# Autonomous Dash Tracker

A ROS 2 / Gazebo vehicle follows a two-lane oval using classical OpenCV image
processing. The integrated scenario launches over a zebra crossing, follows a
slow vehicle behind a solid divider, overtakes in a dashed section, avoids an
orange cone, returns to the original lane, and stops before the finish crossing.
It exports frame metrics and shuts down the launch after the final stop.

The controller uses camera-derived lane geometry and detections. No neural
networks, YOLO, MATLAB, or MATLAB Engine are used. The closed-course lane-change
mode assumes the supplied isolated scene, with one slow vehicle and no rear
traffic. Its forward-camera corridor check is not a general traffic clearance
system.

The Night and Foggy driving problems (road tracking, collisions, cone
handling, missed crosswalk) are fixed: full missions in continuous Night,
continuous Fog, Day and mixed weather complete all nine states without collision
or road departure. The experiments and results are described in the report.

## CENG471 project information

- Course: CENG471 Introduction to Image Processing, 2026-2027 Fall Semester,
  Gazi University Computer Engineering Department.
- Group: Mehmet Köksal (23118080060) and Yakup Karataş (22118080059).
- Repository: https://github.com/yakup-karatass/Otonomous_Dash_Tracker
- Report: `report/CENG471_Autonomous_Dash_Tracker_Project.pdf` in the
  submission package. Section 8 states each member's contributions.
- Slides: `presentation/Autonomous_Dash_Tracker_Presentation_EN_Light_Updated.pptx`
  in the submission package.
- Dependencies: Docker runs ROS 2, Gazebo and all system packages (see
  [Dockerfile](image_processing/gazebo_ws/Dockerfile)). Python packages are listed
  in [requirements.txt](requirements.txt).
- Dataset: [datasets/README.md](datasets/README.md).

## Runtime weather and split-screen GUI

The weather tests cover pause/resume transitions while following, depth-correct
fog, Night exposure, false-cone rejection and conservative dash authorization.
A lost followed vehicle causes braking; it never grants permission to accelerate or overtake.

The Qt HUD now has **Sisli · Foggy**, **Akşam · Night**, **Reset weather**, and
**Pause / Resume** buttons. A weather click pauses Gazebo first, updates both
render scenes, and leaves physics paused at the current pose. Resume to refresh
the native camera/HUD. Night clears fog and turns on the attached headlights;
clicking an active mode or Reset weather restores daytime. No weather action
restarts Gazebo or resets the vehicle/FSM.

Raw BEV and Enhanced BEV are stacked on the right of the camera view, with
perception status above them, leaving the left-turn view unobstructed.

The HUD and Gazebo automatically occupy the left/right halves of the active
screen work area. See [weather controls and test guide](image_processing/gazebo_ws/WEATHER_CONTROLS.md)
for renderer details, modified files, service APIs, limitations and tests.
After pulling this update, use `./start.sh --rebuild-image` once for its Qt/C++
dependencies. The normal startup command remains `./start.sh`.

## Components

| Owner | Component | Source |
| --- | --- | --- |
| Yakup | BEV warp, LAB-CLAHE, distance-weighted sharpening | `image_processing/python_bridge/preprocessing.py` |
| Mehmet | Segmentation, three-line road-model tracking, divider classification | `image_processing/python_bridge/lane_perception.py` |
| Mehmet | Vehicle, cone, lane-aligned zebra detection | `image_processing/python_bridge/obstacle_perception.py` |
| Mehmet | Perception orchestrator | `image_processing/python_bridge/perception_pipeline.py` |
| Yakup | Nine-state FSM, following, lane-change control, braking | `image_processing/python_bridge/fsm_controller.py` |
| Yakup | Visible destination-lane checks and coordinate transfer | `image_processing/python_bridge/lane_change_support.py` |
| Yakup | Inverse-BEV HUD and metrics | `image_processing/python_bridge/hud_logger.py` |
| Yakup | Qt weather controls and paired render plugins | `image_processing/gazebo_ws/src/dash_environment/` and `environment_gui.py` |
| Yakup | ROS wiring, world, slow vehicle | `image_processing/gazebo_ws/src/dash_lane_tracker/` |

```text
Gazebo camera -> ros_gz_image -> BGR camera frame
  -> calibrated cubic BEV warp -> LAB enhancement + far-field sharpening
  -> lane and hazard perception -> nine-state controller -> /cmd_vel
  -> ros_gz_bridge -> Gazebo Ackermann car
```

The oval has a seamless collision foundation, continuous outside borders, a
solid divider from course distance 20 to 90 m and dashes elsewhere. The slow
vehicle starts at course distance 30 m; the cone is in the inner lane at 170 m.
`generate_oval.py` regenerates road geometry in `worlds/oval_world.sdf` while
preserving its current vehicle and camera. This is the only supported world.

## Tested environment

ROS 2 Jazzy, Gazebo Harmonic, colcon, Python, OpenCV and NumPy run inside the
supplied Ubuntu ROS Docker image. Mehmet's latest runtime settings use 250 Hz
physics and a 640x360 camera at 15 Hz; wall-clock throughput depends on rendering. `cv_bridge`, `ros_gz_image`, `ros_gz_bridge`,
and `ros_gz_interfaces` connect vision, commands and simulation services. The
host desktop in this project uses Linux / Xwayland.

Run all simulator and ROS processes in the same container. Use Docker's normal
bridge network; do not add `--net=host`. All processes must share the configured
Gazebo Transport partition. A desktop-only viewer may share the server
container's network namespace; it must not start another server/controller.

## Start the project — Linux and WSL

From the repository root, use the same entry point on both computers:

```bash
./start.sh
```

This builds the Docker image if missing, cleans stale ROS build/install products,
rebuilds the package, and opens **Gazebo plus the camera / Raw BEV / Enhanced BEV
HUD** on the oval. There is one launch file: `oval.launch.py`. The bridge starts
after a 12-second renderer-discovery delay. Default cruise/slow speeds are
3.2/1.45 m/s, matching Mehmet's latest presentation update. To use the slower
speeds from the earlier completed scenario tests:

```bash
./start.sh -- cruise_speed_mps:=1.5 slow_speed_mps:=.675
```

Stop with Ctrl+C or `docker stop dash-oval`. The launch also stops automatically
after the final crosswalk halt and metrics export. To rebuild the Docker image
after changing system dependencies, use `./start.sh --rebuild-image`.

### Mehmet's WSL setup

1. Use a WSL 2 distribution and Docker Desktop's Linux/WSL backend. Enable the
   distribution under **Settings > Resources > WSL Integration**, as described
   in [Docker's WSL setup](https://docs.docker.com/desktop/features/wsl/).
2. For windows, enable/update WSLg following
   [Microsoft's GUI prerequisites](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps).
   Check `echo "$DISPLAY"`; do not hard-code Yakup's display `:1` on Mehmet's PC.
3. In the WSL terminal, clone/update `main`, enter this repository and run
   `./start.sh`. Docker integration and a GUI display are checked by the script.

The WSLg mount handling is included in `start.sh`. This checkout was tested on
Yakup's Linux/Xwayland computer; an actual Windows/WSLg desktop run still needs
to be confirmed on Mehmet's machine. Headless mode requires no GUI setup:

```bash
./start.sh --headless -- cruise_speed_mps:=1.5 slow_speed_mps:=.675
```

### Build manually (optional)

```bash
docker build -t autonomous-dash-sim image_processing/gazebo_ws
docker run --rm -v "$PWD:/workspace" autonomous-dash-sim bash -lc \
  'source /opt/ros/jazzy/setup.bash && cd /workspace/image_processing/gazebo_ws && colcon build --symlink-install'
```

The source workspace must stay mounted: ROS nodes locate the shared Python
modules in this tree. `start.sh` cleans only generated `build`, `install`, and
`log` directories in `image_processing/gazebo_ws`, so deleted old executables
cannot remain installed.

Metrics normally go to `/tmp/dash_metrics` inside the run container. To keep a
new run's CSV/JSON after the container exits, override `metrics_directory` with
a writable directory under `/workspace`; ensure the GUI user can write there.
CTE in the export is a perception lane-center offset, including deliberate lane
changes and crosswalk distortion, rather than ground-truth chassis error.

## Interfaces and calibration

- `/camera/image`: RGB Gazebo images bridged as ROS `sensor_msgs/Image`.
- `/vehicle/odometry`: Ackermann wheel-derived ROS odometry. Use Gazebo world
  pose as a separate check for actual chassis motion.
- `/cmd_vel`: linear speed in m/s and yaw rate in rad/s; positive yaw turns left.
- `/scenario/status`: JSON state, detection type, offset, polynomials and reason.
- `/safety/clearance_ok`: external Bool clearance when `closed_course:=false`.
- `/scenario/current_lane`: external LEFT/RIGHT identity in external integration.

`closed_course:=true` enables automatic lane identity transfer and visible
adjacent-corridor checks for the supplied isolated scene. The check rejects
missing valid-image coverage within its visible ROI; it does not establish
clearance outside the camera view. In external mode those inputs must be supplied
by a suitable clearance/lane-identity system.

The packaged calibration projects a nominal planar road using the current
640x360 windshield camera, HFOV 1.5 rad, and the supplied mounting geometry.
It spans 16 m laterally and camera-forward distances 5..25 m. Changing camera
pose, resolution or lens requires a matching calibration and metric scale check.
Pixels are BGR in the new pipeline, x right / y down; polynomial coefficients
fit `x = a*y*y + b*y + c`. Positive lane-center offset means the lane center is
to the camera's right. Configuration fields match `BevCalibration`.

## Tests and diagnostics

```bash
docker run --rm -v "$PWD:/workspace" autonomous-dash-sim bash -lc \
  'source /opt/ros/jazzy/setup.bash && cd /workspace/image_processing/python_bridge && python3 -m unittest discover -s tests -v && cd ../gazebo_ws && python3 tools/test_oval_motion.py && gz sdf -k src/dash_lane_tracker/worlds/oval_world.sdf'
```

Inside a running simulator container, source `/opt/ros/jazzy/setup.bash` and
`image_processing/gazebo_ws/install/setup.bash`, then use:

```bash
ros2 topic echo /scenario/status
ros2 topic hz /camera/image
python3 /workspace/image_processing/gazebo_ws/tools/system_probe.py 8
```

### Weather perception: how it works and how to measure it

Lane geometry comes from a structured road model: the inner line, divider and
outer line are fitted together as concentric arcs in metric BEV coordinates
(comb Hough vote, Gauss-Newton refinement, Kalman filter), so a dashed, unlit,
foggy or vehicle-hidden line no longer loses the road. The red car's camera
silhouette is warped into BEV as an occlusion mask. Zebra crossings are found
in a lane-aligned rectified image with a morphological top-hat. Overtaking
legality integrates divider paint/gap observations along odometry distance.

To measure perception against ground truth in Day/Fog/Night (diagnostic only;
it teleports cars, so never run it alongside a scenario):

```bash
# capture ~3,300 labelled frames in a throw-away headless container (~11 min)
image_processing/gazebo_ws/tools/capture_dataset.sh datasets/weather_groundtruth
# score the current pipeline
docker run --rm -v "$PWD:/workspace" autonomous-dash-sim bash -lc \
  'cd /workspace && python3 image_processing/gazebo_ws/tools/evaluate_dataset.py datasets/weather_groundtruth'
```

The dataset recorded for the 2 December fixes is included in
`datasets/weather_groundtruth_20261202` (3,480 PNG frames with `index.json`
labels; see [datasets/README.md](datasets/README.md)). The full mission checker
accepts `--initial-weather night|fog|day` to keep one weather for the whole run.

The recorded empty-curve fixture tests the false-vehicle stop that previously
blocked the lap. `tests/test_real_frame_regressions.py` replays real Night/Fog/Day
Gazebo frames (night zebra, left-lane cone, divider hidden by the red car, tight
curve, red car on the zebra) against their ground truth. Tests also cover solid/dashed boundaries, tracking fallback,
vehicle/cone/crosswalk detection, all nine FSM states, clearance gating, stale
inputs, final-stop latching, HUD projection and CSV/JSON export.

## Results

The results below describe the code and settings used at the time of each run.
The final results for Day, Fog and Night are in the report.

The first complete nine-state Gazebo scenario processed 7,423 frames over
324.23 s, averaging 22.89 valid-frame FPS and 42.72 ms callback latency. It
followed, overtook, avoided the cone and stopped at the crosswalk. That run exposed a shutdown cleanup error
and crosswalk-induced steering noise, which were fixed before a repeat test.
The repeat also completed all nine states: 6,783 frames over 352.54 s,
averaging 19.24 valid-frame FPS and 50.92 ms callback latency under GUI/video
recording load. The final pending-service shutdown fix passed three targeted
checks. One completed run is not evidence
of long-duration reliability or general-road safety.

Each member's responsibilities are in the Components table above and in
Section 8 of the report. Vehicle geometry and friction limitations are described in
[VEHICLE_PHYSICS.md](image_processing/gazebo_ws/VEHICLE_PHYSICS.md).
The obsolete straight-road world, launch, combined PID pipeline, standalone
policy node and their old tests/tools have been removed. Git history retains
the earlier implementation; current startup never needs those files.
