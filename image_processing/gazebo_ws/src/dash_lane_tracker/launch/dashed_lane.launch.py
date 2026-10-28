from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    share = Path(get_package_share_directory("dash_lane_tracker"))
    world = share / "worlds" / "dashed_lane_world.sdf"
    headless = LaunchConfiguration("headless")
    return LaunchDescription([
        # Gazebo Transport uses a partition in addition to ROS_DOMAIN_ID.  Set
        # it explicitly so the simulator and bridge processes always discover
        # the same camera and command topics (including inside Docker).
        SetEnvironmentVariable("GZ_PARTITION", "autonomous_dash_tracker"),
        DeclareLaunchArgument(
            "headless", default_value="false",
            description="Run only the Gazebo server; useful for automated checks."),
        ExecuteProcess(cmd=["gz", "sim", "-r", str(world)], output="screen",
                       condition=UnlessCondition(headless)),
        ExecuteProcess(cmd=["gz", "sim", "-r", "-s", "--headless-rendering", str(world)],
                       output="screen", condition=IfCondition(headless)),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             arguments=["/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist",
                        "/vehicle/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry"]),
        # Camera transport is unidirectional.  ros_gz_image avoids an
        # unnecessary reverse image bridge and uses image_transport QoS.
        Node(package="ros_gz_image", executable="image_bridge",
             arguments=["/camera/image"]),
        Node(package="dash_lane_tracker", executable="gazebo_lane_node", output="screen"),
    ])
