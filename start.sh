#!/usr/bin/env bash
# Canonical entry point: current oval simulation, using the project Docker image.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_image="autonomous-dash-sim"
project_container="dash-oval"
headless=false
rebuild=false
while (($#)); do
    case "$1" in
        --headless) headless=true; shift ;;
        --rebuild-image) rebuild=true; shift ;;
        --help|-h)
            cat <<'HELP'
Usage: ./start.sh [--headless] [--rebuild-image] [-- launch_argument:=value ...]
Opens the current oval scenario and processing HUD. No other launch selection
is needed. WSL users need Docker Desktop WSL integration and WSLg for GUI mode.
Stop with Ctrl+C or: docker stop dash-oval
HELP
            exit 0 ;;
        --) shift; break ;;
        *) printf 'Unknown option: %s\nUse ./start.sh --help\n' "$1" >&2; exit 2 ;;
    esac
done
command -v docker >/dev/null || { echo 'Install Docker and enable its WSL integration if using WSL.' >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo 'Docker is unavailable. Start Docker; in WSL enable Settings > Resources > WSL Integration.' >&2; exit 1; }
if docker container inspect "$project_container" >/dev/null 2>&1; then
    echo "Container $project_container already exists. Stop/remove that project container before starting another run." >&2
    exit 1
fi
if $rebuild || ! docker image inspect "$project_image" >/dev/null 2>&1; then
    docker build -t "$project_image" "$project_root/image_processing/gazebo_ws"
fi
# Clean generated products so removed launch files and entry points cannot linger.
docker run --rm -v "$project_root:/workspace" "$project_image" bash -lc '
    set -e
    source /opt/ros/jazzy/setup.bash
    cd /workspace/image_processing/gazebo_ws
    rm -rf build install log
    colcon build --symlink-install
'
run_args=(--rm --name "$project_container" --stop-signal SIGINT --stop-timeout 30 -v "$project_root:/workspace" -e HOME=/tmp -e "DASH_GUI_CAPTURE=${DASH_GUI_CAPTURE:-0}")
launch_args=()
if $headless; then
    launch_args+=(headless:=true show_debug:=false)
else
    [[ -n "${DISPLAY:-}" && -d /tmp/.X11-unix ]] || {
        echo 'GUI display unavailable. Enable WSLg / a Linux desktop, or use ./start.sh --headless.' >&2; exit 1;
    }
    run_args+=(--user "$(id -u):$(id -g)" -v /tmp/.X11-unix:/tmp/.X11-unix
        -e "DISPLAY=$DISPLAY" -e QT_QPA_PLATFORM=xcb -e LIBGL_ALWAYS_SOFTWARE=1)
    # WSLg exposes its display servers through this shared directory.
    if [[ -d /mnt/wslg ]]; then
        run_args+=(-v /mnt/wslg:/mnt/wslg)
    fi
    launch_args+=(show_debug:=true)
fi
if [[ -t 0 && -t 1 ]]; then run_args+=(-it); fi
exec docker run "${run_args[@]}" "$project_image" bash -lc '
    source /opt/ros/jazzy/setup.bash
    source /workspace/image_processing/gazebo_ws/install/setup.bash
    exec ros2 launch dash_lane_tracker oval.launch.py "$@"
' dash-oval "${launch_args[@]}" "$@"
