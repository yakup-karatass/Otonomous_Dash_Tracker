# Mehmet Handover

## Current integration status — 29 November 2026

Mehmet's Track B work and windshield-camera placement have been merged into
`yakup`. The new `PerceptionPipeline` is connected to Yakup's preprocessing,
nine-state controller, closed-course lane-change support, inverse-BEV HUD and
metrics exporter through `scenario_node`. A complete Gazebo scenario reached
the final crosswalk stop and exported its results. See
[the verification report](reports/INTEGRATION_VERIFICATION.md) and
[README](README.md) for the current commands and test scope.

Yakup added an actual empty-curve regression, fixed false vehicle contours,
and integrated visible destination-corridor checks and lane-reference transfer.
The packaged wide calibration is tied to the current scene and camera. Further
camera-pose/lighting/traffic generalization is a joint refinement, not a claim
that the older straight-road settings apply to other cameras.

The original handover below is retained as historical context; its remaining
work list predates the merged Track B and oval integration. The current agreed
task distribution is [Task_Handover.md](Task_Handover.md).

## Historical straight-road handover

## Goal

The vehicle must understand road markings from its Gazebo camera: solid lines
mean no overtaking; dashed lines can become candidates for overtaking after a
separate safety decision.

## Completed by Yakup

- Gazebo road, solid outer borders, two dashed lane-divider paths, RGB camera, and four-wheel Ackermann vehicle.
- ROS 2 launch, image/odometry/command transport, Docker development environment.
- Day/night/fog diagnosis, CLAHE enhancement, and lightweight fog dehazing.
- Polynomial lane fitting, five-frame memory, curvature estimation, PID steering, and speed scheduling.
- Safe fallback: short lane loss uses retained fit; sustained marking loss commands zero velocity.
- Python tests for enhancement, lane centering, marking visibility, steering geometry, and stop behavior.
- Four-stage debug window for camera, BEV, enhanced image, and final segmentation/status.

## Mehmet's remaining work

Yakup made a preliminary IPM crop adjustment and checked it against the current
straight Gazebo world. Treat that as an integration calibration for this
specific camera and scene, not as Mehmet's completed IPM deliverable. Mehmet
owns the final calibration and perception validation described below.

1. **IPM calibration:** review `ipm_transform` and its four source points using
   current Gazebo camera frames. Make sure the warp covers the intended road
   region, excludes sky and invalid borders, and maps both lane boundaries
   consistently into the 640x360 BEV image. Document the calibration and test
   it at the supported camera resolutions and after camera-pose changes.
2. **Lane segmentation:** verify and improve `lane_extraction` so its output
   follows both dashed center-lane boundaries through distance and dash gaps.
   Preserve the optional road-support and expected-lane-width inputs used by
   the current Gazebo integration, or coordinate an interface change first.
3. **Marking classification:** implement and validate stable `Solid` versus
   `Dashed` labels with temporal evidence. A single missing dash must not
   switch the classification. The current label heuristic is provisional.
4. **Processing visualization:** review the existing four-panel debug window
   (camera, BEV, enhanced image, final mask/status). Improve boundary overlays,
   marking labels, and confidence indicators if they help inspect segmentation.
5. **Perception test coverage:** add recorded-frame or synthetic tests for
   perspective calibration, both boundary detections, dash gaps, glare,
   low-light, fog, and partial occlusion. Confirm blank warp padding and bright
   sky cannot be classified as lane paint.
6. **Future overtaking policy:** keep this in a separate node. Require confirmed
   dashed markings plus clearance and safety evidence; marking type alone must
   never initiate a manoeuvre.

## Stable interfaces

| Input / output | Contract |
| --- | --- |
| Camera | RGB `sensor_msgs/Image` on `/camera/image` |
| Enhancement | `low_level_enhance(bev_rgb) -> enhanced_rgb, condition` |
| Segmentation | `lane_extraction(image, condition, road_support=None, expected_lane_width_px=None) -> lx, ly, rx, ry, lane_type, mask` |
| Controller input | Boundary pixels in the 640x360 BEV frame |
| Vehicle command | `geometry_msgs/Twist` on `/cmd_vel` |

## Acceptance test for Mehmet

Run the launch command in the main README and verify:

- `/camera/image` publishes near 30 Hz.
- IPM warp covers the road and keeps both boundaries stable in BEV over many frames.
- Mask and labels follow the actual road markings over many frames.
- Solid and dashed labels remain stable through night, fog, glare, and brief occlusion.
- Vehicle offset falls after a perturbation; `/cmd_vel` stays bounded.
- Camera/segmentation loss publishes zero velocity after the marking-loss debounce.

Avoid changing Yakup's `low_level_enhance`, lane-width controller geometry,
Docker setup, or `/cmd_vel` interface unless an interface change is agreed
first. IPM calibration and segmentation are Mehmet's tasks.

## Yakup validation record (28 October 2026)

### Full ROS 2 + Gazebo test

The complete headless data path was measured for 8.025 seconds in one Docker
network: Gazebo camera -> `ros_gz_image` -> OpenCV controller -> `/cmd_vel` ->
Gazebo vehicle, with odometry returning through `ros_gz_bridge`.

| Measurement | Result | Assessment |
| --- | ---: | --- |
| Camera frames | 236 | received |
| Camera rate | 29.41 FPS | meets the configured 30 Hz target within Docker scheduling overhead |
| Camera size | 640 px wide | expected resolution |
| `/cmd_vel` messages | 238 | controller active |
| `/cmd_vel` rate | 29.66 Hz | stable control cadence |
| Odometry messages | 233 | returned from vehicle |
| Odometry rate | 29.04 Hz | stable feedback cadence |
| Required-stream success | 100% (3/3) | pass |

### Yakup algorithm verification

The Python regression suite passed all 4/4 checks (100%): lighting
classification/image integrity, centred-lane control, one-boundary fit-memory
recovery, and full-boundary-loss safe fallback. Offline end-to-end throughput
was 158.4 FPS normal, 118.4 FPS night, 79.7 FPS fog, and 63.7 FPS glare. Each
condition exceeds the 30 FPS simulator-camera requirement.

### Durability boundaries

The system was verified for an eight-second live, steady-state simulation and
for synthetic night/fog/glare conditions. It is not yet a long-duration road
safety certification: Mehmet should add long-run, marking-classification,
occlusion, and overtaking-policy tests before interpreting dashed/solid labels
as a driving decision.

## Yakup implementation update (1 November 2026)

Mehmet's `e0e9894` IPM/HUD changes have been included. Yakup's follow-up
simulation work scales the vehicle to approximately passenger-car dimensions,
adds four wheels, raises the camera, and adds a low-speed straight test mode.
The launch exposes `straight_test_mode`, `straight_speed_mps`, and `show_debug`;
normal lane-controller output remains available by setting
`straight_test_mode:=false`. ROS/Gazebo command and odometry bridges now use
their correct one-way directions. A camera watchdog publishes a zero command
when frames stop arriving.

The simulator was run visibly on Yakup's desktop with software rendering at
320x180. During a 30.088-second live probe it delivered 770 camera frames
(25.59 FPS), 590 commands (19.61 Hz), and 748 odometry messages (24.86 Hz).
The separate 20-second motion check observed 0.6 m/s commanded and measured
speed, zero commanded angular velocity, maximum measured yaw rate of
3.21e-7 rad/s, and about 10.63 m forward travel. The four Yakup regression
tests passed. These figures describe this GUI/software-rendered run; they are
not a durability or road-safety certification.

The camera image and the preliminary BEV crop show the two dashed lane
boundaries for the current Gazebo world. Mehmet still owns the final IPM
calibration and must validate its boundaries and masks across supported views.
The implementation also rejects black warp padding, requires lane-pair
evidence or source-camera paint for motion, and uses a zero-speed stop after
marking loss. The near-end test stopped at about x=43.27 m and held zero speed
for 8 additional seconds. The desktop camera averaged 25.8 FPS in that run;
all 12 Python regressions and SDF validation passed. Mehmet should now focus on
stable `Solid`/`Dashed` classification, lighting/occlusion coverage, and
keeping any future overtaking behavior separate from this lane follower.

### Yakup lane-departure correction (1 November 2026)

The first controller pass drifted across the lane because its yaw command was
too aggressive and the BEV crop could confuse outer edges with lane dividers.
The current setup detects the two dashed center-lane boundaries, uses the
8 m simulated lane width, scales yaw rate by forward speed, and defaults to
0.5 m/s with a 0.05 steering gain. From a 1 m offset, it returned to within
about 0.11 m of center in 30 seconds and held within about 0.02 m for a further
12 seconds. Blank frames beyond the road now produce zero commands after the
marking-loss debounce.
