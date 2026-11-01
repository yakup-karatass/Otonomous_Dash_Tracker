# Mehmet Handover

## Goal

The vehicle must understand road markings from its Gazebo camera: solid lines
mean no overtaking; dashed lines can become candidates for overtaking after a
separate safety decision.

## Completed by Yakup

- Gazebo road, solid edges, dashed boundaries, RGB camera, and differential-drive vehicle.
- ROS 2 launch, image/odometry/command transport, Docker development environment.
- Day/night/fog diagnosis, CLAHE enhancement, and lightweight fog dehazing.
- Polynomial lane fitting, five-frame memory, curvature estimation, PID steering, and speed scheduling.
- Safe fallback: short lane loss uses retained fit; complete loss commands slow movement.
- Python tests for enhancement, centred control, one-boundary dropout, and total-loss fallback.

## Mehmet's remaining work

1. **IPM calibration:** own `ipm_transform` and calibrate its source trapezoid from real Gazebo camera frames.
2. **Segmentation and marking classification:** own `lane_extraction`. It must return `(lx, ly, rx, ry, lane_type, mask)` and classify `Solid` vs `Dashed` with temporal evidence—not a single missing segment.
3. **Debug visualization:** own `hud_overlay`; show the mask, boundaries, corridor, marking type, offset, and commands.
4. **Future overtaking policy:** make it a separate node. Require confirmed dashed markings plus clearance/safety evidence; marking type alone must never initiate a manoeuvre.

## Stable interfaces

| Input / output | Contract |
| --- | --- |
| Camera | RGB `sensor_msgs/Image` on `/camera/image` |
| Enhancement | `low_level_enhance(bev_rgb) -> enhanced_rgb, condition` |
| Segmentation | `lane_extraction(image, condition) -> lx, ly, rx, ry, lane_type, mask` |
| Controller input | Boundary pixels in the 640x360 BEV frame |
| Vehicle command | `geometry_msgs/Twist` on `/cmd_vel` |

## Acceptance test for Mehmet

Run the launch command in the main README and verify:

- `/camera/image` publishes near 30 Hz.
- Mask and labels follow the actual road markings over many frames.
- Solid and dashed labels remain stable through night, fog, glare, and brief occlusion.
- Vehicle offset falls after a perturbation; `/cmd_vel` stays bounded.
- Camera/segmentation loss produces the existing safe, slow fallback.

Avoid changing Yakup's `low_level_enhance`, `LaneController`, Docker setup, or
command mapping unless an interface change is agreed first.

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

The camera image visibly contains the lane markings, but the current normalized
IPM trapezoid still needs calibration against the raised camera view. In
particular, confirm the bird's-eye image covers the road rather than sky and
that the lane mask follows each marking before using segmentation labels for
driving decisions. This remains Mehmet's IPM/segmentation acceptance work.
