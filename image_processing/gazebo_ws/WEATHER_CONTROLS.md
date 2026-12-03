# Runtime weather controls and automatic window layout

## Inspected project stack

The project uses **Gazebo Sim Harmonic 8.11 / Ogre2**, not Gazebo Classic. The
vehicle is the Ackermann `dashbot` in `src/dash_lane_tracker/worlds/oval_world.sdf`.
The latest merged Mehmet baseline is `88f14a3`, including its 640x360 windshield
camera, 15 Hz sensor, 250 Hz physics, updated crosswalk tracking and presentation
speeds. The Qt weather GUI is retained when resolving the OpenCV layout conflict.
`start.sh` and `oval.launch.py` remain the only normal startup path.

The original HUD used OpenCV HighGUI. The numerical HUD renderer and vision
modules remain OpenCV/NumPy; its window is now a **PyQt5 widget** so it can host
real buttons and resize reliably. Gazebo's own window is Qt Quick.

## Start and use

If updating an existing Docker image, rebuild its declared GUI/build dependencies:

```bash
./start.sh --rebuild-image
```

Subsequent starts use `./start.sh`. Default speeds follow Mehmet's latest launch
(3.2 m/s ego, 1.45 m/s slow vehicle). Existing launch arguments still work:

```bash
./start.sh -- cruise_speed_mps:=1.5 slow_speed_mps:=.675
```

The left window contains the camera HUD, with Raw BEV and Enhanced BEV stacked
on the right and the status card above them. The left-turn road view stays clear.
Its buttons are:

- **Sisli · Foggy**: pause physics, enable global fog, keep paused.
- **Akşam · Night**: pause physics, clear fog, dim daylight/ambient/background,
  turn on both attached headlights, keep paused.
- **Reset weather**: pause and restore daytime lighting, fog off, headlights off.
  It does not reset the car, clock, or FSM.
- **Pause / Resume**: query the actual pause state and toggle it. The existing
  Gazebo play/pause control also remains usable. The Qt worker waits for the
  actual simulation pause state before completing a pause/resume action.

Clicking the currently active Foggy or Night button restores daytime and leaves
the world paused. The two modes are exclusive. Mode changes do not issue a world
reset, reload a world, restart Gazebo, or send a vehicle-pose command.

**Camera behavior while paused:** Gazebo does not publish normal sensor frames
while physics is paused. The viewport updates its lighting/fog in place; the HUD
holds the last valid sensor frame. Resume to see the new raw camera and enhanced
BEV. No synthetic camera timestamps or physics steps are generated for a preview.
Duplicate timestamps, if received, repaint the HUD without advancing/resetting
perception filters or the FSM.

Gazebo's separate **world reset** remains a real world reset if the user explicitly
requests it. The weather system's reset callback then restores daytime defaults.
This is different from the non-destructive **Reset weather** button.

## How rendering and transitions work

`dash_environment` builds three small C++ libraries:

| Library | Purpose |
| --- | --- |
| `DashWeatherServer` | Pause-first mode service, real vehicle-pose/time diagnostics, sensor-scene rendering hook |
| `DashWeatherGui` | Matching viewport rendering hook, right-half window layout, native debug capture |
| `DashWeatherClient` | Persistent Gazebo Transport client used by the Python controls; avoids per-poll CLI discovery |

Rendering calls run on Gazebo's render threads, following the
[official rendering-plugin approach](https://gazebosim.org/api/sim/8/rendering_plugins.html).
Transport threads update requested state only. The server waits for pause
confirmation before committing a mode. Versioned state messages prevent old
updates from overwriting a newer GUI mode. Only read-only status requests are
retried automatically; mode toggles are never blindly repeated.

Fog is a full-scene Ogre2 compositor pass attached to viewport and vehicle RGB
cameras. A native D32 depth scene pass measures opaque surfaces, including
vehicle bodies and roofs. The shader reconstructs camera-forward depth from
its projection coefficients, converts to ray distance and uses exponential
transmission `exp(-0.025 * distance)` with a gray-blue fog color. This replaces
the old ground-plane ray approximation that over-fogged elevated objects.
Transparent materials without depth writes inherit the depth behind them.
It is homogeneous depth fog, not volumetric multiple scattering.

Night sets ambient RGB to `(0.14, 0.16, 0.20)`, background to
`(0.012, 0.018, 0.035)`, and sun intensity to 0.025 of its daytime setting.
The two neutral LED-like spotlights `(0.95,0.97,1)` are attached at the front
bumper with a 50 m attenuation range. Intensity is 1.5 at Night and 0 in
Day/Foggy. The previous intensity 8 clipped road/car color after Mehmet's wider
headlight beams. Day restores the original scene ambient/background and sun.

The existing versioned `/environment/state` topic is bridged to ROS. The node
brakes and acquires four fresh frames after a mode change, clearing old dash
permission while preserving FSM state, maneuver progress and lane geometry.
Missing lead detections cause braking, never a blind return to cruising; a
briefly lost lead keeps its remembered gap for 2 s in every state.
Overtake authorization uses an odometry-integrated divider tape: the divider
from behind the rear bumper to the near field ahead must have been observed and
contain no paint run longer than a dash. Cells hidden by the red car are
unknown, never gaps. See [weather fix verification](../../reports/WEATHER_FIX_VERIFICATION.md)
for the Night/Foggy perception fixes and measured results, and the earlier
[weather safety verification](../../reports/WEATHER_SAFETY_VERIFICATION.md).

The first real night test found that a headlight pool could resemble a vehicle.
The bumper check now requires straight-edge evidence while allowing tilted
bumpers on curves. Recorded-night and rotated-vehicle regressions cover this.

## Automatic 50/50 layout

Both windows use Qt's active screen `availableGeometry()`, including its origin
and usable dimensions. The first visible window records the selected work area
in `/tmp/dash_active_screen.json`; both windows use that same area. They poll
until visible, compensate for frame margins, and retry during startup while the
window manager settles. The HUD occupies the left half and Gazebo the right half.
There are no hard-coded screen-resolution values or external `wmctrl` dependency.

The tested Linux/Xwayland work area was 1920x1080: left `(0,0,960,1080)`, right
`(960,0,960,1080)`. `start.sh` selects XCB/Xwayland so client positioning is
available. Actual WSLg/Windows placement still needs confirmation on Mehmet's PC;
window-manager policies can constrain placement. This is not native-Wayland
window-position control.

## Runtime APIs (same Gazebo partition as the simulator)

- `/environment/set_mode`: `gz.msgs.StringMsg` → `gz.msgs.Boolean`;
  request `data: "fog"`, `data: "night"`, or `data: "day"`.
- `/environment/status`: StringMsg → StringMsg JSON with mode 0/1/2,
  paused flag, simulation nanoseconds, actual chassis position/rotation,
  renderer camera count, and attached headlight count.
- `/environment/gui_status`: StringMsg → StringMsg JSON with GUI mode and
  measured window frame geometry.
- `/environment/gui_capture`: StringMsg → Boolean; saves the Gazebo window
  internally to `/tmp/dash_gazebo_capture.png` for debugging.
- `/world/oval_course/control`: existing WorldControl → Boolean pause/resume.

Existing `/camera/image`, `/cmd_vel`, and `/vehicle/odometry` topics are unchanged.
Environment controls do not create another vehicle-command publisher.

## Test commands

Source both ROS and the built workspace when running tools inside a container:

```bash
source /opt/ros/jazzy/setup.bash
source /workspace/image_processing/gazebo_ws/install/setup.bash
export GZ_PARTITION=autonomous_dash_tracker
```

For live pose/time, camera-color, lane-detection, toggle and resume checks:

```bash
python3 /workspace/image_processing/gazebo_ws/tools/check_weather_transitions.py --output /tmp/weather-check
```

`--check-world-reset` additionally performs an explicitly destructive world reset
and verifies daytime restoration. Do not use that flag during a run you want to
preserve.

For native button/window tests, start with diagnostic capture enabled:

```bash
DASH_GUI_CAPTURE=1 ./start.sh
# In another terminal, inside that container with the environment above sourced:
python3 /workspace/image_processing/gazebo_ws/tools/check_gui_weather.py
```

This sends real X11 button events, verifies both renderers, checks pause/pose
invariants and exact window bounds, and captures each application internally.
Foreign-window X11 screenshots were black under the compositor, so the test uses
Qt's native widget/QuickWindow capture. Diagnostic HUD captures are disabled by
default and only enabled with `DASH_GUI_CAPTURE=1`.

The full-scenario monitor switches to Foggy in `FINAL_APPROACH` after cone
avoidance, then to Night on the final curve, resuming after each held-pose check. It also rejects departure beyond the known
oval road and can save native camera images through the final curve:

```bash
python3 /workspace/image_processing/gazebo_ws/tools/check_weather_scenario.py --capture-approach --output /tmp/weather-scenario.json
```

Run the ordinary Python regressions and `tools/check_scenario_callback.py` too.
The latter checks that duplicate paused timestamps preserve FSM/control state.
Measured evidence is saved under root `reports/weather_test/`, `weather_gui/`
and `weather_full_run/`; see the root README for the latest results.

## Implementation files

- `src/dash_environment/`: native server/GUI/client, fog compositor,
  rendering-thread synchronization, Qt Quick resource and CMake package.
- `src/dash_lane_tracker/dash_lane_tracker/environment_gui.py`: Qt HUD window,
  asynchronous button worker, shared-screen layout and mode status.
- `src/dash_lane_tracker/dash_lane_tracker/scenario_node.py`: Qt/ROS event-loop
  integration and paused timestamp/state preservation.
- `src/dash_lane_tracker/worlds/oval_world.sdf`: two attached spotlights and the
  server plugin; the existing camera pose/calibration and vehicle physics remain.
- `src/dash_lane_tracker/config/environment_gui.config`: default Gazebo controls,
  overview camera and the viewport weather/layout plugin.
- `src/dash_lane_tracker/launch/oval.launch.py`, `setup.py`, `package.xml`,
  workspace `Dockerfile` and root `start.sh`: automatic resources, dependencies,
  plugin paths and optional diagnostic capture.
- `../python_bridge/obstacle_perception.py` and `tests/test_weather_sensor.py`:
  headlight-pool regression and tilted-bumper compatibility.
- `tools/check_gui_weather.py`, `check_weather_transitions.py`,
  `check_weather_scenario.py`, `check_scenario_callback.py`: live and regression
  checks. No production perception topic or launch entry point was replaced.
