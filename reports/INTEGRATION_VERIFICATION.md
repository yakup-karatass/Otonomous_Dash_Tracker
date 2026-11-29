# Integrated Gazebo scenario verification — 29 November 2026

**The supplied isolated-course scenario completed twice.** Both runs traversed
all nine states in order, stopped at the finish crossing, exported metrics,
and automatically ended the simulator launch. The first run exposed cleanup
errors; the repeat confirmed process exits, but exposed a pending-task warning.
The final cooperative-shutdown fix passed three targeted in-flight ROS service
shutdown tests without that warning. A third complete lap was not run after
this cleanup-only change.

## Measured runs

| Measurement | First completed scenario | Repeat, including video recording |
| --- | ---: | ---: |
| Processed valid-lane frames | 7,423 | 6,783 |
| Wall duration | 324.23 s | 352.54 s |
| Valid-frame throughput | 22.89 FPS | 19.24 FPS |
| Mean callback processing latency | 42.72 ms | 50.92 ms |
| Mean absolute perception lane offset | 36.45 cm | 34.78 cm |
| Maximum absolute perception lane offset | 371.82 cm | 262.59 cm |
| FSM transitions completed | 8 of 8 | 8 of 8 |
| Final stop / export | Completed | Completed |

CTE here is the fitted lane-center offset in the current perception reference.
It includes intentional lane changes and crosswalk-induced fit distortion; it
is **not** a ground-truth chassis tracking error. It must not be used to claim
that the vehicle physically deviated 3.7 m. During braking, the final controller
holds the preceding road curvature instead of following zebra-induced fits.

Observed scenario completion is 2/2 for these two integrated runs. That is not
a statistical reliability or durability estimate. The repeat had additional
video and GUI rendering load. FPS counts valid geometry frames over wall time;
callback latency excludes the HUD and transport. No end-to-end camera latency,
continuous ground-truth maximum error, minimum traffic clearance, or endurance
measurement is claimed.

## Verified sequence

`START_LAUNCH` → `LANE_KEEP_DASHED` → `LANE_KEEP_SOLID` →
`FOLLOW_SLOW_VEHICLE` → `OVERTAKE_LANE_CHANGE` → `CRUISE_ADJACENT_LANE` →
`AVOID_CONE_LANE_CHANGE` → `FINAL_APPROACH` → `STOP_AT_CROSSWALK`.

The car spawned at the start crossing, followed the actual moving slow vehicle
on the solid section, moved to the inner lane, detected and avoided the orange
cone, returned to the outer lane, negotiated the final curve and stopped before
the crossing. All decisions used the integrated camera/perception/controller;
no scripted state stepping or pose teleportation was used in either full run.
Earlier targeted curve diagnostics did use repositioning and are separate from
these full-run results.

## Problems found and fixed

- Overlapping road collision tiles obstructed chassis motion while wheel
  odometry appeared to advance. A seamless foundation restored actual motion.
- Bright surroundings obscured border contrast. Green ground and continuous
  border segments improved the camera image.
- Offset-only control was replaced with camera-polynomial lookahead steering.
- Grass and sloping road-edge contours produced false lead vehicles. A recorded
  Gazebo fixture now guards grass rejection, contour fill and bumper-edge checks.
- Same-brightness red vehicles required saturation edges as well as luminance
  edges. Destination-lane obstacle fixtures cover this case.
- Following mode could stay stopped after a false detection disappeared. It now
  returns to lane keeping after consecutive clear observations.
- The lane-change inputs were not wired. The isolated-course mode now assesses
  the visible destination corridor and transfers lane references as the divider
  crosses the camera center, then confirms settling before advancing the FSM.
- Crosswalk stripes distorted lane steering during braking. Last-road-curvature
  braking is now tested and exercised by the repeat run.
- Duplicate ROS shutdown and interrupted pending tasks caused cleanup errors.
  Cooperative signal handling cancels pending service work before context teardown.

## Physical checks and scope

World-pose diagnostics after the contact/steering fixes sampled approximately
13.16 m actual straight travel with 1.4 cm lateral displacement. Separate
initial-curve samples were about 0.36–0.45 m inside the outer lane center. During
the full run, sampled chassis positions confirmed travel in the adjacent lane
and return to the original lane beyond the cone. These are samples, not a
continuous clearance survey. `/vehicle/odometry` alone was insufficient for the
original contact diagnosis.

Tests use ROS 2 Jazzy, Gazebo Harmonic, Python 3.12.3, OpenCV 4.6.0 and NumPy
1.26.4 in `autonomous-dash-sim`. Ego cruise was 1.5 m/s and slow-vehicle speed
0.675 m/s. The supplied 320x180 windshield-camera pose was preserved. The
nominal wide planar calibration is packaged and exported; other camera poses,
lighting, traffic and resolutions require separate validation. Closed-course
clearance assumes no rear traffic; it is not a general-road safety system.

## Evidence and reproduction

- [First metrics](full_lap/summary.json), [first frames](full_lap/frames.csv),
  [first launch log](full_lap_launch.log).
- [Repeat metrics](repeat_lap/summary.json), [repeat frames](repeat_lap/frames.csv),
  [repeat launch log](repeat_lap_launch.log).
- [Acceptance summary](scenario_acceptance.json), [first state trace](lap_status.jsonl).
- [40-second camera / BEV processing video](processing_demo.mp4). This records
  the processing HUD; it is not a synchronized third-person portfolio film.
- [Exported M, M_inv and metric scales](calibration_export.json).

Build and launch commands are in [README](../README.md). Before the oval-only cleanup the suite passed
50 Python tests and two oval-trajectory tests. The cleaned workspace retains
26 tests for the current pipeline; 24 tests specific to the removed legacy
pipeline/policy were deleted with that implementation. `tools/check_pending_shutdown.py`
performs the three actual pending-service shutdown checks. Both simulator
containers finished; attached viewer containers were stopped after the runs.

Further work is validation beyond the supplied scenario, stronger ground-truth
metrics, and the joint third-person portfolio recording, rather than a missing
part of the demonstrated nine-state loop.
