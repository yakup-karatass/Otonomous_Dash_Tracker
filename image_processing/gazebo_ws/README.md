# Oval simulation workspace

From the **repository root**, run:

```bash
./start.sh
```

This is the same startup command on Yakup's Linux desktop and Mehmet's WSL
terminal. It rebuilds a clean ROS install and opens Gazebo plus the processing
HUD. Use `./start.sh --headless` for server-only checks. WSL/Docker/GUI setup,
parameters and diagnostics are in the [project README](../../README.md).

The only launch/world pair is `oval.launch.py` / `oval_world.sdf` in
`src/dash_lane_tracker/`. `scenario_node` owns camera-to-command processing;
`slow_vehicle_controller` is the moving scene vehicle helper. Both are started
by the launch, so there is no need to choose Python entry points manually.

`tools/generate_oval.py` regenerates the road in the checked-in oval world while
preserving its car and camera. Tests, calibration export, recording and live
stream probes remain in `tools/`. Run results are kept in the root `reports/`.

## Environment controls

`start.sh` also builds `src/dash_environment/`, the C++ server/GUI render plugins
and persistent client library. Weather buttons are embedded in the Qt HUD, so
there is no separate program to start. See [WEATHER_CONTROLS.md](WEATHER_CONTROLS.md).
After updating an older Docker image, use `./start.sh --rebuild-image` once.
