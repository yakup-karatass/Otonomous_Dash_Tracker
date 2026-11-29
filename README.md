# Autonomous Dash Tracker

Autonomous Dash Tracker uses a Gazebo vehicle camera to follow road lanes. The
simulator provides a straight road with solid edges and dashed boundaries; ROS
2 transports images and vehicle commands; OpenCV enhances the image and turns
lane measurements into steering and velocity commands.

## Outcome

- Gazebo road and a four-wheel Ackermann-steered car.
- ROS 2 camera, odometry, and `/cmd_vel` interfaces.
- Day/night/fog image enhancement, polynomial lane fitting, PID steering, and
  a fail-stop when lane-marking evidence is absent.
- A foundation for future marking semantics: solid lines prohibit overtaking;
  dashed lines may permit it after a separate safety check.

The project does not perform overtaking yet. That requires Mehmet's marking
segmentation and a later traffic-safety policy.

## Architecture

```text
Gazebo camera -> /camera/image (Gazebo Transport)
  -> ros_gz_image -> /camera/image (ROS Image)
  -> OpenCV pipeline -> /cmd_vel (ROS Twist)
  -> ros_gz_bridge -> Gazebo Ackermann vehicle
```

## Technology

| Area | Technology |
| --- | --- |
| Middleware | ROS 2 Jazzy |
| Simulator | Gazebo Harmonic |
| Integration | `ros_gz_sim`, `ros_gz_bridge`, `ros_gz_image` |
| Vision | Python, OpenCV, NumPy, `cv_bridge` |
| Build | colcon |
| Host setup | Docker / Ubuntu 24.04 ROS image |

## Setup on CachyOS / Arch

Build the supplied ROS/Gazebo environment once from the repository root:

```bash
docker build -t autonomous-dash-sim image_processing/gazebo_ws
docker run --rm -it -v "$PWD:/workspace" autonomous-dash-sim bash
```

Inside the container:

```bash
source /opt/ros/jazzy/setup.bash
cd /workspace/image_processing/gazebo_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch dash_lane_tracker dashed_lane.launch.py
```

Use `headless:=true` after the launch command for a server-only run. Keep all
Gazebo and ROS processes in the same Docker container and do not use
`--net=host`: Gazebo Transport advertises the container address to its bridges.
The Docker
image provides ROS 2, Gazebo, colcon, OpenCV, `cv_bridge`, and `ros_gz`.

## Verification and observability

```bash
ros2 topic list
ros2 topic hz /camera/image
ros2 topic echo /cmd_vel
ros2 topic echo /vehicle/odometry
```

For offline Python verification:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r image_processing/python_bridge/requirements.txt
.venv/bin/python -m unittest discover -s image_processing/python_bridge/tests -v
.venv/bin/python image_processing/python_bridge/bench_pipeline.py --n 200
```

Further simulator details are in [image_processing/gazebo_ws](image_processing/gazebo_ws/README.md).
Vehicle wheel-axis correction, Ackermann steering, tire-friction model limits,
and ROS 2 alternatives are documented in
[VEHICLE_PHYSICS.md](image_processing/gazebo_ws/VEHICLE_PHYSICS.md).
Yakup/Mehmet responsibilities are in [Mehmet handover](Mehmet_Handover.md).

## Latest measured system validation

The headless full-system probe ran for 8.025 seconds on 28 October 2026. It
received 236 RGB frames at **29.41 FPS** (640 px wide), 238 controller commands
at **29.66 Hz**, and 233 odometry updates at **29.04 Hz**. All required streams
were present, so the probe passed. The camera is configured at 30 Hz; the small
difference is normal scheduling overhead in a Dockerised simulation.

### Current desktop run (1 November 2026)

After the four-wheel vehicle, raised camera, and straight test mode updates,
Gazebo was opened on the desktop using software rendering at 320x180. Over a
30.088-second ROS probe, the camera delivered 770 frames (**25.59 FPS**),
`/cmd_vel` delivered 590 messages (**19.61 Hz**), and odometry delivered 748
messages (**24.86 Hz**). All three streams passed. A separate 20-second motion
check measured the configured 0.6 m/s speed, zero commanded steering, and
maximum odometry yaw rate of 3.21e-7 rad/s while the vehicle travelled about
10.63 m forward. All 4 Yakup regression tests passed.

These are measurements from this GUI/software-rendered run, not a long-duration
durability or road-safety claim. Yakup made a preliminary IPM crop adjustment
for the current Gazebo scene. Mehmet still owns final IPM calibration and
validation, lane segmentation, and stable solid/dashed classification. Do not
assume the preliminary warp is verified for changed camera poses or
resolutions. See [Mehmet handover](Mehmet_Handover.md) for the work plan.

The current desktop scenario uses three equal 8 m road sections, two dashed
divider paths, two continuous outer borders, and a 100 m asphalt road. The
controller uses the dashed pair for lane centering, scales yaw rate with
forward speed, and stops after 0.45 s without supported paint evidence in the
camera or a plausible BEV lane pair. It resumes after three consecutive frames
detect markings again. Launch with `show_debug:=true` to open the camera,
bird's-eye, enhanced-image, and final-mask view.

### Lane-departure and road-end check (1 November 2026)

With the vehicle started 1 m off center, the revised steering moved it back to
within about 0.11 m of the lane center over a 30-second run. It then held within
about 0.02 m for the next 12 seconds. Peak yaw command was 0.03 rad/s. On a
separate near-end run at 0.5 m/s, the vehicle stopped at approximately x=43.27
m when its camera no longer had supported marking evidence; it remained at
zero speed for a further 8 seconds. Camera throughput during the approach was
25.8 FPS. A blank-background run beyond the road also produced zero-speed
commands. The 12 Python regression tests and SDF validation passed.

The end-stop coordinate depends on what the camera can see, so the car can
stop before the asphalt's geometric edge. The test measured that behavior for
the current camera pose and road. It does not establish long-run durability or
real-vehicle safety.

Yakup's chronological project log and current handoff point are in
[session.md](session.md).

## Oval scenario integration in progress

The `scenario_node` executable connects `BevPreprocessor`, Mehmet's
`PerceptionPipeline`, the nine-state `ScenarioController`, and the inverse-BEV
HUD. It is separate from the existing `gazebo_lane_node`; run only one command
publisher at a time. Start it with a measured calibration JSON:

```bash
ros2 run dash_lane_tracker scenario_node --ros-args \
  -p calibration_file:=/absolute/path/to/calibration.json \
  -p show_debug:=true -p metrics_directory:=/tmp/dash_metrics
```

The JSON fields match `BevCalibration` in `preprocessing.py`: image/BEV sizes
are `[width,height]`, camera/BEV points are four corresponding pixel pairs,
and metric scales are positive meters per pixel. Calibration must match the
camera pose and road plane. A valid synthetic calibration only tests the
interface; it is not a real camera calibration.

`/safety/clearance_ok` must provide fresh Bool permission before lane changes.
`/scenario/current_lane` supplies confirmed LEFT/RIGHT identity; it must not be
set to a desired lane before a maneuver actually completes. Automatic lane
identity coordination, measured new-camera calibration, and full closed-loop
oval verification are still pending. Metrics export creates `frames.csv` and
`summary.json` when the final stop completes. No full-lap success is claimed.
