from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    share = Path(get_package_share_directory("dash_lane_tracker"))
    gz_share = get_package_share_directory("ros_gz_sim")
    world = share / "worlds" / "dashed_lane_world.sdf"
    headless = LaunchConfiguration("headless")
    return LaunchDescription([
        DeclareLaunchArgument(
            "headless", default_value="false",
            description="Run only the Gazebo server; useful for automated checks."),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(gz_share) / "launch" / "gz_sim.launch.py")),
            launch_arguments={"gz_args": f"-r {world}"}.items(),
            condition=UnlessCondition(headless)),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(gz_share) / "launch" / "gz_sim.launch.py")),
            launch_arguments={"gz_args": f"-r -s --headless-rendering {world}"}.items(),
            condition=IfCondition(headless)),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             arguments=["/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist",
                        "/vehicle/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry"]),
        # Camera transport is unidirectional.  ros_gz_image avoids an
        # unnecessary reverse image bridge and uses image_transport QoS.
        Node(package="ros_gz_image", executable="image_bridge",
             arguments=["/camera/image"]),
        Node(package="dash_lane_tracker", executable="gazebo_lane_node", output="screen"),
    ])
