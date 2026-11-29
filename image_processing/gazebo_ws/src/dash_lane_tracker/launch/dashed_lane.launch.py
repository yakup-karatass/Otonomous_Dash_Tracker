from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    share = Path(get_package_share_directory("dash_lane_tracker"))
    world = LaunchConfiguration("world")
    headless = LaunchConfiguration("headless")
    straight_test_mode = LaunchConfiguration("straight_test_mode")
    straight_speed_mps = LaunchConfiguration("straight_speed_mps")
    cruise_speed_mps = LaunchConfiguration("cruise_speed_mps")
    steering_gain = LaunchConfiguration("steering_gain")
    steering_sign = LaunchConfiguration("steering_sign")
    show_debug = LaunchConfiguration("show_debug")
    oval_scenario = LaunchConfiguration("oval_scenario")
    return LaunchDescription([
        # Gazebo Transport uses a partition in addition to ROS_DOMAIN_ID.  Set
        # it explicitly so the simulator and bridge processes always discover
        # the same camera and command topics (including inside Docker).
        SetEnvironmentVariable("GZ_PARTITION", "autonomous_dash_tracker"),
        DeclareLaunchArgument("oval_scenario", default_value="false",
                              description="Enable the oval slow vehicle controller."),
        DeclareLaunchArgument(
            "world", default_value=str(share / "worlds" / "dashed_lane_world.sdf"),
            description="Absolute path to the Gazebo world SDF."),
        DeclareLaunchArgument(
            "headless", default_value="false",
            description="Run only the Gazebo server; useful for automated checks."),
        DeclareLaunchArgument(
            "straight_test_mode", default_value="false",
            description="Ignore steering while testing, but still stop if markings are lost."),
        DeclareLaunchArgument(
            "straight_speed_mps", default_value="0.6",
            description="Forward speed in straight test mode, in metres per second."),
        DeclareLaunchArgument(
            "cruise_speed_mps", default_value="0.5",
            description="Lane-following speed, in metres per second."),
        DeclareLaunchArgument(
            "steering_gain", default_value="0.05",
            description="Scale the lane controller output to Ackermann yaw rate."),
        DeclareLaunchArgument(
            "steering_sign", default_value="-1.0",
            description="Sign mapping from image offset to vehicle yaw rate."),
        DeclareLaunchArgument(
            "show_debug", default_value="true",
            description="Open OpenCV debug windows; requires an accessible desktop."),
        ExecuteProcess(cmd=["gz", "sim", "-r", world], output="screen",
                       additional_env={"GZ_PARTITION": "autonomous_dash_tracker"},
                       condition=UnlessCondition(headless)),
        ExecuteProcess(cmd=["gz", "sim", "-r", "-s", "--headless-rendering", world],
                       output="screen", additional_env={"GZ_PARTITION": "autonomous_dash_tracker"},
                       condition=IfCondition(headless)),
        # The image bridge must start after the Gazebo renderer has advertised
        # the camera topic; otherwise it misses the initial transport discovery
        # in headless Docker runs.
        TimerAction(period=12.0, actions=[
            Node(package="ros_gz_bridge", executable="parameter_bridge",
                 # Commands originate in ROS; odometry originates in Gazebo.
                 # Bidirectional bridges create a feedback loop on these topics.
                 arguments=["/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                            "/vehicle/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry"],
                 additional_env={"GZ_PARTITION": "autonomous_dash_tracker"}),
            Node(package="ros_gz_bridge", executable="parameter_bridge",
                 arguments=["/world/oval_course/set_pose@ros_gz_interfaces/srv/SetEntityPose",
                            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
                 condition=IfCondition(oval_scenario)),
            Node(package="dash_lane_tracker", executable="slow_vehicle_controller",
                 condition=IfCondition(oval_scenario), output="screen",
                 parameters=[{"use_sim_time": True}]),
            Node(package="ros_gz_image", executable="image_bridge",
                 arguments=["/camera/image"],
                 additional_env={"GZ_PARTITION": "autonomous_dash_tracker"}),
            Node(package="dash_lane_tracker", executable="gazebo_lane_node", output="screen",
                 parameters=[{
                     "straight_test_mode": straight_test_mode,
                     "straight_speed_mps": straight_speed_mps,
                     "cruise_speed_mps": cruise_speed_mps,
                     "steering_gain": steering_gain,
                     "steering_sign": steering_sign,
                     "show_debug": show_debug,
                 }],
                 additional_env={"GZ_PARTITION": "autonomous_dash_tracker"}),
            Node(package="dash_lane_tracker", executable="overtaking_policy_node", output="screen",
                 additional_env={"GZ_PARTITION": "autonomous_dash_tracker"}),
        ]),
    ])
