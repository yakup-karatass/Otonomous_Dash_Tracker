# Vehicle Steering and Tire Physics

## Fix used by this project

The wheel links are rolled 90 degrees so a cylinder's axle is lateral. In SDF,
joint axes default to the joint frame, which here is the rolled child-wheel
frame. The previous `0 1 0` therefore became vertical in the car frame and
made each tire spin like a caster. All wheel spin axes now explicitly use the
vehicle frame's lateral axis. The two front tires are mounted on separate
vertical kingpin joints, and Gazebo Harmonic's built-in `AckermannSteering`
system controls those joints and the rear drive wheels from the existing
`/cmd_vel` Gazebo topic. The ROS topic and image/controller pipeline remain
unchanged.

Project geometry: wheelbase 2.56 m, front/rear track 1.82 m, wheel radius
0.34 m, steering limit 0.55 rad. For `left` and `right` turns, positive
`angular.z` denotes positive yaw about the vehicle's +Z axis.

## Geometry

Given body speed `v`, yaw rate `w`, wheelbase `L`, and front track `T`, the
instantaneous turn radius at the rear axle is `R = v / w`. The center front
wheel angle is `delta = atan(L / R)`. The separate front angles are:

```text
delta_left  = atan(L / (R - T/2))
delta_right = atan(L / (R + T/2))
```

For a left turn, the left tire is the inner tire and has the larger angle. For
reverse turns the signs reverse while the inner/outer relationship remains.
At near-zero yaw rate the target is straight ahead. The Gazebo system applies
the same Ackermann geometry and adjusts the inner/outer rear wheel speeds.

## Tire friction

Each tire collision in the world sets `mu1 = mu2 = 1.0` (SDF/ODE names these
`mu` and `mu2`) and small force-dependent slip values. These are contact
solver limits and compliance settings; by themselves they are **not** a full
combined-slip tire model. In particular, ODE's two-direction friction pyramid
does not guarantee a circular combined-force limit. A tire model that must
reduce lateral grip as drive/brake force rises needs to compute the combined
force explicitly.

For each tire, a simple combined-slip model is:

```text
kappa = (R_w * omega - Vx) / max(abs(Vx), V_epsilon)
alpha = atan2(Vy, max(abs(Vx), V_epsilon))
Fx_raw = Cx * kappa
Fy_raw = -Cy * alpha
Fmax = mu * Fz
s = min(1, Fmax / max(sqrt(Fx_raw^2 + Fy_raw^2), epsilon))
Fx = s * Fx_raw
Fy = s * Fy_raw
```

`Vx`/`Vy` are tire-ground velocities in the tire frame, `omega` is wheel spin,
`R_w` is radius, `Fz` is normal load, and `Cx`/`Cy` are calibrated stiffnesses.
The radial scale `s` enforces the friction circle `sqrt(Fx^2 + Fy^2) <= mu Fz`,
so using grip longitudinally leaves less available laterally. The scaled forces
must be applied at each wheel contact (with equal reaction on the ground) and
the longitudinal force must apply matching wheel torque. A Gazebo system
plugin or a physics backend with a calibrated tire model is needed for that
level; do not claim it from `mu1/mu2/slip1/slip2` alone. The current movement
fix uses Gazebo's rigid contact/friction solver, not this extra force model.

## Alternative ROS 2 integration paths

Both paths can preserve the project's `/cmd_vel` publisher. The current project
uses the Gazebo-native Ackermann system because it is already part of Gazebo
Harmonic and accepts Gazebo Transport `gz.msgs.Twist` on `/cmd_vel`; the
existing ROS bridge converts `geometry_msgs/msg/Twist` on that same topic.

### Path A: `ros2_control` Ackermann controller

Use this for joint-level ROS control, controller lifecycle management, and
hardware reuse. The official controller uses two traction joints and two
steering joints; `gz_ros2_control` supplies the simulated hardware interfaces.
The controller reference is `geometry_msgs/msg/TwistStamped` on
`/ackermann_steering_controller/reference`. To retain the project's unstamped
`/cmd_vel` type, add a small ROS adapter that subscribes to `/cmd_vel` and
publishes the same values as `TwistStamped` to that reference topic.

The URDF/xacro joints need these control interfaces:

```xml
<ros2_control name="GazeboSimSystem" type="system">
  <hardware><plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>
  <joint name="rear_right_wheel_joint">
    <command_interface name="velocity"/><state_interface name="velocity"/>
  </joint>
  <joint name="rear_left_wheel_joint">
    <command_interface name="velocity"/><state_interface name="velocity"/>
  </joint>
  <joint name="front_right_steering_joint">
    <command_interface name="position"/><state_interface name="position"/>
  </joint>
  <joint name="front_left_steering_joint">
    <command_interface name="position"/><state_interface name="position"/>
  </joint>
</ros2_control>

<gazebo>
  <plugin filename="libgz_ros2_control-system.so"
          name="gz_ros2_control::GazeboSimROS2ControlPlugin">
    <parameters>$(find dash_lane_tracker)/config/ackermann_controllers.yaml</parameters>
  </plugin>
</gazebo>
```

Controller YAML (joint order for both arrays is right, then left):

```yaml
controller_manager:
  ros__parameters:
    update_rate: 100
    ackermann_steering_controller:
      type: ackermann_steering_controller/AckermannSteeringController
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster

ackermann_steering_controller:
  ros__parameters:
    traction_joints_names: [rear_right_wheel_joint, rear_left_wheel_joint]
    steering_joints_names: [front_right_steering_joint, front_left_steering_joint]
    wheelbase: 2.56
    steering_track_width: 1.82
    traction_track_width: 1.82
    traction_wheels_radius: 0.34
    reference_timeout: 0.5
    position_feedback: false
    open_loop: false
    reduce_wheel_speed_until_steering_reached: true
    enable_odom_tf: false
```

Install the matching `gz_ros2_control` and `ros2_controllers` packages for the
selected ROS/Gazebo pairing. Jazzy pairs with Harmonic; newer distributions
may pair with newer Gazebo releases. Keep the controller geometry and joint
interfaces in the distro-specific controller package's documentation.

### Path B: standalone custom C++ Gazebo system plugin

Use a C++ Gazebo Sim `System` plugin when the simulator should own the
kinematics and tire forces directly. This alternative subscribes to ROS
`geometry_msgs/msg/Twist` on the existing `/cmd_vel`. The plugin owns an
`rclcpp::Node`, a `Twist` subscription, and a small executor thread; its
callback only copies the latest command into a mutex-protected buffer. The
Gazebo `PreUpdate` method reads that buffer and performs no blocking ROS work.
Remove the ROS-to-Gazebo `/cmd_vel` bridge when using this direct ROS plugin so
only one actuator system consumes the command.

In each `PreUpdate` it:

1. limits `linear.x` and `angular.z`, computes `R`, the two Ackermann angles,
   and the two rear wheel speeds;
2. reads wheel/link velocities and estimates or measures each normal load;
3. computes `Fx_raw`, `Fy_raw`, and the shared friction-circle scale `s` above;
4. applies the scaled tire forces and matching wheel torques.

Unlike the Gazebo-native plugin currently used by the project, this path embeds
ROS in the Gazebo process. It must be rebuilt against each compatible
ROS/Gazebo ABI, so it has more distro-specific build and lifecycle work.

```xml
<plugin filename="libdash_vehicle_dynamics.so"
        name="dash::VehicleDynamics">
  <ros_topic>/cmd_vel</ros_topic>
  <wheelbase>2.56</wheelbase>
  <front_track>1.82</front_track>
  <rear_track>1.82</rear_track>
  <wheel_radius>0.34</wheel_radius>
  <steering_limit>0.55</steering_limit>
  <tire_mu>1.0</tire_mu>
  <cornering_stiffness>45000</cornering_stiffness>
  <longitudinal_stiffness>30000</longitudinal_stiffness>
  <normal_load_model>measured_contact</normal_load_model>
</plugin>
```

The plugin class should implement Gazebo Sim's `ISystemConfigure` and
`ISystemPreUpdate`, and keep its ROS subscription/executor in plugin-owned
members:

```cpp
rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_sub_;
rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
rclcpp::Node::SharedPtr ros_node_;
std::mutex command_mutex_;
geometry_msgs::msg::Twist latest_cmd_;
std::thread executor_thread_;
```

The ROS callback locks `command_mutex_` and copies `*msg` to `latest_cmd_`;
`PreUpdate` takes a short snapshot of that value and uses the formulas above.

The stiffness and friction values above are starting points only; tune them
against measured reference behavior. Do not run this force-applying plugin and
another wheel velocity/drive system on the same joints simultaneously.
