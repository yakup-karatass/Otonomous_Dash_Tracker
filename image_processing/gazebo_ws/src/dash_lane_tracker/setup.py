from glob import glob
from setuptools import setup

package_name = "dash_lane_tracker"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/dash_lane_tracker"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
        (f"share/{package_name}/worlds", glob("worlds/*.sdf")),
        (f"share/{package_name}/config", glob("config/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={
        "console_scripts": [
            "scenario_node = dash_lane_tracker.scenario_node:main",
            "gazebo_lane_node = dash_lane_tracker.gazebo_lane_node:main",
            "slow_vehicle_controller = dash_lane_tracker.slow_vehicle_controller:main",
            "overtaking_policy_node = dash_lane_tracker.overtaking_policy_node:main",
        ]
    },
)
