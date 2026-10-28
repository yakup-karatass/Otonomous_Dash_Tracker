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

## Build and run

```bash
cd image_processing/gazebo_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch dash_lane_tracker dashed_lane.launch.py
```

Gazebo publishes its RGB camera at `/camera/image`; the launch file bridges it
to ROS `/camera/image_raw`. The controller publishes `geometry_msgs/Twist` to
`/cmd_vel`, which the bridge sends back to the vehicle. Reset the simulation
and the node resets the OpenCV controller state automatically if it sees a
large time jump.

## Tuning

`gazebo_lane_node` parameters include `cruise_speed_mps`, `steering_gain`,
and `steering_sign`. The camera mount and normalized trapezoid in
`python_bridge/cv_pipeline.py` are the two calibration points if you replace
the vehicle model or camera.
