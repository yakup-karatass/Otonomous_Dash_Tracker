# Gazebo lane-centering simulation

This ROS 2 package runs the existing OpenCV pipeline against a Gazebo Sim
world. The world contains a straight asphalt course with **two dashed lane
boundaries**, solid road edges, and a camera-equipped differential-drive test
vehicle. It deliberately contains no external simulator protocol.

## Prerequisites (CachyOS / Linux)

Install a matching ROS 2 distribution, Gazebo Sim, and the ROS-Gazebo bridge
for the same distro. The runtime uses `rclpy`, `cv_bridge`, `ros_gz_bridge`,
and `ros_gz_sim`; OpenCV and NumPy must be available to the ROS Python
environment.

For the offline OpenCV checks, create a project-local environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r ../python_bridge/requirements.txt
.venv/bin/python -m unittest discover -s ../python_bridge/tests -v
```

## Build and run

```bash
cd image_processing/gazebo_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch dash_lane_tracker dashed_lane.launch.py
```

### CachyOS / Arch host via Docker

The host distribution does not package a supported ROS 2 stack in its enabled
repositories. Build the supplied Ubuntu 24.04 environment once, then use the
working tree as the container workspace:

```bash
cd image_processing/gazebo_ws
docker build -t autonomous-dash-sim .
docker run --rm -it \
  -v "$PWD/../..:/workspace" autonomous-dash-sim bash
colcon build --symlink-install
source install/setup.bash
ros2 launch dash_lane_tracker dashed_lane.launch.py
```

Keep all simulation processes in this one container; do not add `--net=host`,
because Gazebo Transport advertises the container address to its ROS bridges.
The last command opens Gazebo's GUI when the container can access your display.
For a server-only validation run, append `headless:=true`. A graphical Docker
run additionally needs your normal X11/Wayland display-forwarding setup; the
headless option requires neither display forwarding nor a GPU.

Gazebo publishes its RGB camera at `/camera/image`; `ros_gz_image` bridges it
to the ROS topic of the same name. The controller publishes `geometry_msgs/Twist` to
`/cmd_vel`, which the bridge sends back to the vehicle. Reset the simulation
and the node resets the OpenCV controller state automatically if it sees a
large time jump.

## Component boundary and handover

This simulation calls the shared pipeline in `python_bridge/cv_pipeline.py`.
Yakup's current integration calibrates the IPM to this 24 m road, searches for
the two dashed center-lane boundaries, scales lateral measurements for the
8 m lane, and applies speed-scaled Ackermann yaw commands. The stop gate
requires a supported BEV lane pair or paint evidence from the source camera;
black warp padding is excluded so it cannot mimic lane lines. It stops after
0.45 seconds without evidence and resumes after three consecutive visible
frames. The camera watchdog also publishes zero velocity if frames stop
arriving. Mehmet's remaining work is stable marking-type semantics and
validation across lighting and occlusion conditions.

## Vehicle wheel motion

The wheel axes are expressed in the vehicle frame and the front wheels use
separate Ackermann steering joints. Gazebo's Ackermann system consumes the
existing `/cmd_vel` command. The root cause, geometry, tire-contact settings,
combined-slip friction-circle equations, and two ROS 2 integration alternatives
are documented in [VEHICLE_PHYSICS.md](VEHICLE_PHYSICS.md).

The test world is 24 m wide: the middle section and each side section are 8 m.
It has exactly two dashed lane-divider paths and two continuous outer-edge
lines. The car's default lane-following speed is 0.5 m/s and steering gain is
0.05; tune them with launch arguments if needed. Start with `show_debug:=true`
to display camera input, bird's-eye warp, enhanced image, and final marking
mask/status in one window.

## Tuning

`gazebo_lane_node` parameters include `cruise_speed_mps`, `steering_gain`,
and `steering_sign`. The camera mount and normalized trapezoid in
`python_bridge/cv_pipeline.py` are the two calibration points if you replace
the vehicle model or camera.
