"""Integrated oval scenario. Calibration path is required explicitly."""
from pathlib import Path
import os
from ament_index_python.packages import get_package_share_directory, get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable, TimerAction, RegisterEventHandler, EmitEvent
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share=Path(get_package_share_directory('dash_lane_tracker'))
    environment_lib=str(Path(get_package_prefix('dash_environment'))/'lib')
    world=str(share/'worlds/oval_world.sdf')
    headless=LaunchConfiguration('headless')
    controller=Node(package='dash_lane_tracker',executable='scenario_node',output='screen',
        parameters=[{'calibration_file':LaunchConfiguration('calibration_file'),
                     'show_debug':LaunchConfiguration('show_debug'),
                     'metrics_directory':LaunchConfiguration('metrics_directory'),
                     'closed_course':LaunchConfiguration('closed_course'),
                     'cruise_speed_mps':LaunchConfiguration('cruise_speed_mps')}])
    return LaunchDescription([
        DeclareLaunchArgument('calibration_file',default_value=str(share/'config/closed_course_wide.json'),description='Camera calibration JSON path; default is nominal geometry, pending final calibration'),
        DeclareLaunchArgument('closed_course',default_value='true',description='Isolated test course with no rear traffic'),
        DeclareLaunchArgument('cruise_speed_mps',default_value='3.2'),
        DeclareLaunchArgument('slow_speed_mps',default_value='1.45'),
        DeclareLaunchArgument('headless',default_value='false'),
        DeclareLaunchArgument('show_debug',default_value='true'),
        DeclareLaunchArgument('metrics_directory',default_value='/tmp/dash_metrics'),
        SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH',environment_lib+os.pathsep+os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH','')),
        SetEnvironmentVariable('GZ_GUI_PLUGIN_PATH',environment_lib+os.pathsep+os.environ.get('GZ_GUI_PLUGIN_PATH','')),
        SetEnvironmentVariable('GZ_PARTITION','autonomous_dash_tracker'),
        ExecuteProcess(cmd=['gz','sim','-r',world,'--gui-config',str(share/'config/environment_gui.config')],condition=UnlessCondition(headless)),
        ExecuteProcess(cmd=['gz','sim','-r','-s','--headless-rendering',world],condition=IfCondition(headless)),
        RegisterEventHandler(OnProcessExit(target_action=controller,on_exit=[EmitEvent(event=Shutdown(reason='Scenario controller exited'))])),
        TimerAction(period=12.,actions=[
            Node(package='ros_gz_bridge',executable='parameter_bridge',arguments=[
                '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                '/vehicle/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                '/environment/state@std_msgs/msg/String[gz.msgs.StringMsg',
                '/world/oval_course/set_pose@ros_gz_interfaces/srv/SetEntityPose']),
            Node(package='ros_gz_image',executable='image_bridge',arguments=['/camera/image']),
            Node(package='dash_lane_tracker',executable='slow_vehicle_controller',parameters=[{'use_sim_time':True,'speed_mps':LaunchConfiguration('slow_speed_mps')}]),
            controller]),
    ])
