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

## Components

| Owner | Component | Source |
| --- | --- | --- |
| Yakup | BEV warp, LAB-CLAHE, distance-weighted sharpening | `image_processing/python_bridge/preprocessing.py` |
| Mehmet | Segmentation, curved tracking, divider classification | `image_processing/python_bridge/lane_perception.py` |
| Mehmet | Vehicle, cone, crosswalk detection | `image_processing/python_bridge/obstacle_perception.py` |
| Mehmet | Perception orchestrator | `image_processing/python_bridge/perception_pipeline.py` |
| Yakup | Nine-state FSM, following, lane-change control, braking | `image_processing/python_bridge/fsm_controller.py` |
| Yakup | Visible destination-lane checks and coordinate transfer | `image_processing/python_bridge/lane_change_support.py` |
| Yakup | Inverse-BEV HUD and metrics | `image_processing/python_bridge/hud_logger.py` |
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
`generate_oval.py` creates the oval using the existing car/camera in
`worlds/dashed_lane_world.sdf`. Regenerate it after changing that source model.

## Tested environment

ROS 2 Jazzy, Gazebo Harmonic, colcon, Python, OpenCV and NumPy run inside the
supplied Ubuntu ROS Docker image. `cv_bridge`, `ros_gz_image`, `ros_gz_bridge`,
and `ros_gz_interfaces` connect vision, commands and simulation services. The
host desktop in this project uses Linux / Xwayland.

Run all simulator and ROS processes in the same container. Use Docker's normal
bridge network; do not add `--net=host`. All processes must share the configured
Gazebo Transport partition. A desktop-only viewer may share the server
container's network namespace; it must not start another server/controller.

## Build

From the repository root:

```bash
docker build -t autonomous-dash-sim image_processing/gazebo_ws
docker run --rm -v "$PWD:/workspace" autonomous-dash-sim bash -lc \
  'source /opt/ros/jazzy/setup.bash && cd /workspace/image_processing/gazebo_ws && colcon build --symlink-install'
```

The workspace mount is required: ROS nodes locate the shared Python image
processing modules in this tree. Rebuild after adding executables, launch files,
worlds or configuration files. Existing symlinked Python sources update directly.

## Start the complete oval on the desktop

After building, run as your desktop user so Xwayland accepts the connection:

```bash
docker run --rm -it --name dash-oval-gui \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace" -v /tmp/.X11-unix:/tmp/.X11-unix \
  -e DISPLAY="$DISPLAY" -e QT_QPA_PLATFORM=xcb \
  -e LIBGL_ALWAYS_SOFTWARE=1 -e HOME=/tmp \
  autonomous-dash-sim bash -lc \
  'source /opt/ros/jazzy/setup.bash && source /workspace/image_processing/gazebo_ws/install/setup.bash && ros2 launch dash_lane_tracker oval.launch.py show_debug:=true'
```

This opens Gazebo and the raw-camera / BEV enhancement HUD. The bridge and
controller start after a 12-second renderer-discovery delay. The nominal
calibration is installed with the package; `calibration_file:=/absolute/path.json`
overrides it. Default speed is 0.5 m/s with a 0.225 m/s slow vehicle. The first
full-scenario validation used `cruise_speed_mps:=1.5 slow_speed_mps:=.675`.

To stop a run, press Ctrl+C or use `docker stop dash-oval-gui`. Do not run the
legacy controller alongside the oval controller: there must be one `/cmd_vel`
publisher.

## Run without desktop windows

```bash
docker run --rm -it --name dash-oval-test -v "$PWD:/workspace" \
  autonomous-dash-sim bash -lc \
  'source /opt/ros/jazzy/setup.bash && source /workspace/image_processing/gazebo_ws/install/setup.bash && ros2 launch dash_lane_tracker oval.launch.py headless:=true show_debug:=false cruise_speed_mps:=1.5 slow_speed_mps:=.675 metrics_directory:=/workspace/reports/latest_run'
```

The completed run writes `summary.json` and `frames.csv`. Summary CTE is the
perception lane-center offset, not a ground-truth vehicle position error; it
includes deliberate lane changes and can be distorted by crosswalk markings.
The final braking controller retains the preceding road curvature to avoid
steering toward zebra stripes. Latency measures preprocessing, perception and
control inside the callback, excluding HUD rendering and camera transport.
FPS in the export counts frames with valid lane geometry over elapsed wall time.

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
320x180 windshield camera, HFOV 1.5 rad, and the supplied mounting geometry.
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

The recorded empty-curve fixture tests the false-vehicle stop that previously
blocked the lap. Tests also cover solid/dashed boundaries, tracking fallback,
vehicle/cone/crosswalk detection, all nine FSM states, clearance gating, stale
inputs, final-stop latching, HUD projection and CSV/JSON export.

## Results and project records

The first complete nine-state Gazebo scenario processed 7,423 frames over
324.23 s, averaging 22.89 valid-frame FPS and 42.72 ms callback latency. It
followed, overtook, avoided the cone and stopped at the crosswalk; exported
results are in `reports/full_lap/`. That run exposed a shutdown cleanup error
and crosswalk-induced steering noise, which were fixed before a repeat test.
The repeat also completed all nine states: 6,783 frames over 352.54 s,
averaging 19.24 valid-frame FPS and 50.92 ms callback latency under GUI/video
recording load. The final pending-service shutdown fix passed three targeted
checks. Watch the [40-second processing recording](reports/processing_demo.mp4).
See [integration verification](reports/INTEGRATION_VERIFICATION.md) for the
latest measured results and their limits. One completed run is not evidence
of long-duration reliability or general-road safety.

Responsibility and project history:
[Task_Handover.md](Task_Handover.md), [Mehmet_Handover.md](Mehmet_Handover.md),
[Yakup_Handover.md](Yakup_Handover.md), [session.md](session.md).
Vehicle geometry and friction limitations are described in
[VEHICLE_PHYSICS.md](image_processing/gazebo_ws/VEHICLE_PHYSICS.md).
The earlier straight-road demo remains available through
`dashed_lane.launch.py`; use `oval.launch.py` for the integrated scenario.
