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
