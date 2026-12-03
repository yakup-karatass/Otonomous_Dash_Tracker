#!/usr/bin/env bash
# Run one complete headless scenario and the live safety checker against it.
#   image_processing/gazebo_ws/tools/run_headless_mission.sh <output-dir> [checker args...]
# Examples:
#   ... reports/run_night --late-weather night          (Night -> Fog -> Night)
#   ... reports/run_fog   --initial-weather fog          (Fog for the whole mission)
# Writes checker.log, launch.log, results.json and metrics/ to <output-dir>.
set -uo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
out="$1"; shift
name=dash-oval-test
cd "$repo"
docker container inspect "$name" >/dev/null 2>&1 && { echo "$name already exists; stop it first." >&2; exit 1; }
docker run --rm -v "$repo:/workspace" autonomous-dash-sim bash -lc \
    'source /opt/ros/jazzy/setup.bash && cd /workspace/image_processing/gazebo_ws && rm -rf build install log && colcon build --symlink-install >/dev/null'
mkdir -p "$out"
docker run -d --rm --name "$name" --stop-signal SIGINT -v "$repo:/workspace" -e HOME=/tmp autonomous-dash-sim bash -lc \
    "source /opt/ros/jazzy/setup.bash && source /workspace/image_processing/gazebo_ws/install/setup.bash && exec ros2 launch dash_lane_tracker oval.launch.py headless:=true show_debug:=false metrics_directory:=/workspace/$out/metrics" >/dev/null
sleep 14
docker exec "$name" bash -lc "source /opt/ros/jazzy/setup.bash && source /workspace/image_processing/gazebo_ws/install/setup.bash && export GZ_PARTITION=autonomous_dash_tracker && python3 /workspace/image_processing/gazebo_ws/tools/check_weather_safety.py --output /workspace/$out --timeout 1500 $*" >"$out/checker.log" 2>&1
status=$?
docker logs "$name" >"$out/launch.log" 2>&1
docker stop "$name" >/dev/null 2>&1
grep -v '^\[' "$out/checker.log" | tail -3
exit $status
