from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path


def generate_launch_description():
    share = Path(get_package_share_directory("dash_lane_tracker"))
    gz_share = get_package_share_directory("ros_gz_sim")
    world = share / "worlds" / "dashed_lane_world.sdf"
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(gz_share) / "launch" / "gz_sim.launch.py")),
            launch_arguments={"gz_args": f"-r {world}"}.items()),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             arguments=["/camera/image@sensor_msgs/msg/Image@gz.msgs.Image",
                        "/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist",
                        "/vehicle/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry"],
             remappings=[("/camera/image", "/camera/image_raw")]),
        Node(package="dash_lane_tracker", executable="gazebo_lane_node", output="screen"),
    ])
