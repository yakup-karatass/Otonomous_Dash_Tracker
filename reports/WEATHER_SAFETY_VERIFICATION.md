# Weather safety fixes — Yakup, 2 December 2026

**DRAFT / incomplete validation:** latest Night integration failed during
`FINAL_APPROACH` (road departure); newest-source continuous Foggy verification
is pending. Earlier successful runs used an intermediate version. See the
[current handover](../handover.md) for evidence, exact status and remaining work.

Baseline: Mehmet `88f14a3`, ROS 2 Jazzy / Gazebo Harmonic 8.11 / Ogre2,
Docker and the actual Linux/Xwayland desktop. Camera mounting, road geometry,
mission states and existing driving topics are preserved.

## Reproduced problems and changes

The original native Foggy capture contains a visible lead car which the detector
misses. The old FOLLOW fallback could leave that state after eight misses and
accelerate. Intermediate tests also exposed a false zero-distance bumper and
loss of the lead on a curve. Those incomplete runs are not counted as passes.

- **Fog rendering:** replaced the ground-ray approximation with a native D32
  scene-depth pass for each viewport/RGB camera. It reconstructs view depth
  using the camera's actual projection coefficients, converts it to ray distance,
  and applies `exp(-0.025 * distance)`. Elevated vehicles no longer receive fog
  according to the much farther road behind/below them. This follows the
  [Gazebo Ogre2 depth-rendering API](https://github.com/gazebosim/gz-rendering/blob/gz-rendering8/ogre2/src/Ogre2DepthCamera.cc).
  It is homogeneous depth fog, not volumetric scattering. Transparent materials
  that do not write depth use the depth behind them. Both render scenes use it.
- **Night exposure:** neutral LED-like headlight color `(0.95,0.97,1)`, intensity
  1.5 instead of 8, ambient `(0.14,0.16,0.20)`. Dim sun and dark sky remain.
  Front-bumper positions and dipped-beam direction from Mehmet are retained.
- **Cone color:** evaluate orange pigment in raw BEV, before LAB enhancement
  and sharpening; tighten red/orange separation and reject car-sized warm areas.
  Real-cone detection remains enabled and is exercised at Night.
- **Lane segmentation:** use a bounded row-adaptive narrow-paint contrast floor,
  preserving dim/foggy paint while retaining the rejection of broad light pools.
- **Following:** losing the lead means braking and retaining FOLLOW, not proof
  of a clear road. Visible lead detections also limit speed outside active lane
  changes. The HUD labels a missing followed object as unknown/braking.
- **Camera-backed lead cue:** the supplied red actor is additionally detected
  in original camera pixels, avoiding warped elevated-body range. Pinhole range
  uses its narrower painted cabin dimensions (1.48 x 1.9m), camera HFOV and
  lane tangent for a conservative apparent-width estimate through bends. Generic
  bumper detection remains for other appearances. This cue is specific to this
  scene/camera/actor; it is not a general calibrated object-range sensor.
- **Overtaking:** missing or solid current evidence immediately revokes old
  DASHED permission. A continuous nearby divider blocks distant future dashes.
  After an observed nearby gap, wheel-motion evidence must cover the near blind
  distance plus camera offset and vehicle half-length: `5 + .88 + 2 = 7.88m`.
  No map pose or simulator ground truth is used to authorize driving.
- **Transitions:** bridge the existing versioned native `/environment/state` to
  ROS. On a mode change, brake, clear previous visual divider votes, and acquire
  four fresh frames. Physical dashed-distance history is preserved, but fresh
  visual confirmation remains mandatory. Keep FSM state, maneuver distance, lane identity and lane
  geometry. Old weather revisions are ignored. Mode changes still pause first
  without a world reset, vehicle-pose write, or simulator restart.
- **Serialization:** convert camera ranges and command outputs to native float/
  bool types; a NumPy boolean during final braking must not break ROS status.

New world-status lead pose/yaw fields are diagnostics used by the tests, not
inputs to the perception/controller. Optional `camera_bgr` preprocessing metadata
provides original pixels to the color cue; required BEV fields remain available.

## Verification methods

`tools/check_weather_safety.py` changes Night while following on the solid
section, switches to Foggy after six simulation seconds, retains Foggy through
the legal pass authorization, and switches to Night for the real cone and finish.
It checks held pose/time/FSM during transitions, nearby-body footprints,
straight following gap/lane error, false distant cones, road departure and
completion. Physical divider legality is checked against the known oval only
by this verifier. Controller decisions remain image/odometry based.

The footprint test uses conservative oriented 4 x 2.1m rectangles, including
wheel width. It checks sampled poses, not a contact-force sensor. A small
geometry/replay check verifies same-lane overlap and legal side-by-side passing.
The initial center-distance-only checker was replaced because side-by-side
centers can legally be closer than a car length.

Fifty offline tests include the recorded missed-Foggy-lead frame, enhancement-only
orange highlights, real-orange retention, nearby solid/future dashes, stale dash
revocation, camera blind-distance clearance, missing-lead braking, curved lead
projection, and NumPy command serialization. Earlier ROS callback tests verified preservation of FSM/lane/geometry and rejection
of old revisions. The newest callback variant, which also checks retained spatial
dash history, still needs rerunning. Publishing smoke tests use separate ROS domains.

Reproduce inside a running freshly started GUI container:

```bash
source /opt/ros/jazzy/setup.bash
source /workspace/image_processing/gazebo_ws/install/setup.bash
export GZ_PARTITION=autonomous_dash_tracker
python3 /workspace/image_processing/gazebo_ws/tools/check_weather_safety.py --output /tmp/weather-safety
```

Start the checker early; it must catch the first FOLLOW on the solid section.
Run button tests separately, not concurrently with another weather driver:

```bash
python3 /workspace/image_processing/gazebo_ws/tools/check_gui_weather.py --output /tmp/weather-buttons
```

GUI capture tests require `DASH_GUI_CAPTURE=1 ./start.sh`. Ordinary startup remains
`./start.sh`. Native paused sensors retain their last frame until Resume.
