#!/usr/bin/env bash
# Capture the ground-truth Day/Foggy/Night camera dataset in a throw-away
# headless container (no scenario_node, no slow-vehicle helper: the capture
# tool teleports both cars). Run from anywhere; output goes under the repo.
#   image_processing/gazebo_ws/tools/capture_dataset.sh [output-dir] [capture args...]
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
out="${1:-datasets/weather_groundtruth}"; shift || true
docker container inspect dash-capture >/dev/null 2>&1 && {
    echo 'A dash-capture container already exists; stop it first.' >&2; exit 1; }
docker run --rm --name dash-capture -v "$repo:/workspace" -e HOME=/tmp autonomous-dash-sim bash -lc '
    set -e
    source /opt/ros/jazzy/setup.bash
    cd /workspace/image_processing/gazebo_ws
    if [ ! -f install/setup.bash ]; then colcon build --symlink-install >/dev/null; fi
    source install/setup.bash
    export GZ_PARTITION=dash_capture
    lib=$(ros2 pkg prefix dash_environment)/lib
    export GZ_SIM_SYSTEM_PLUGIN_PATH=$lib:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}
    world=$(ros2 pkg prefix dash_lane_tracker)/share/dash_lane_tracker/worlds/oval_world.sdf
    gz sim -r -s --headless-rendering "$world" >/tmp/gz.log 2>&1 &
    sleep 10
    ros2 run ros_gz_image image_bridge /camera/image >/tmp/image_bridge.log 2>&1 &
    ros2 run ros_gz_bridge parameter_bridge \
        /world/oval_course/set_pose@ros_gz_interfaces/srv/SetEntityPose >/tmp/pose_bridge.log 2>&1 &
    sleep 3
    python3 tools/capture_dataset.py --output "/workspace/$0" "$@"
' "$out" "$@"
