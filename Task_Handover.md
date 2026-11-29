# Autonomous Dash Tracker — Task Distribution & Engineering Plan

## Project Goal & Core Constraint
Upgrade the existing Gazebo lane-keeping prototype into a closed-loop, rule-based autonomous driving system on an endless oval track.

* **Strict Technical Constraint:** Use **traditional computer vision algorithms only** (OpenCV / NumPy — e.g., IPM/BEV, Bicubic/Lanczos warping, CLAHE, Unsharp Masking, High-Boost/Laplacian sharpening, HLS/HSV/LAB thresholding, Sobel/Canny, morphological operations, Connected Components, Vertical Run-Length/Gap Analysis, Sliding Window polynomial fitting, Kalman filtering). **No YOLO, no neural networks, and no deep learning.**

---

## End-to-End Driving Scenario
1. **Launch:** The ego vehicle spawns on/just before a zebra crosswalk and starts driving (crosswalk detection is disarmed at launch).
2. **Dashed Section 1:** Normal cruising and lane centering.
3. **Solid-Line Section + Slow Vehicle:** Road divider transitions to a solid line. A slower moving vehicle is ahead in the same lane. The ego vehicle detects it, reduces speed to maintain a safe following gap, and **does not overtake** while the center line is solid.
4. **Dashed Section 2 + Overtake:** As soon as the center line becomes dashed again, the ego vehicle initiates a smooth lane change to overtake the slow vehicle and continues in the adjacent lane.
5. **Cone Avoidance:** Further down the new lane, an orange construction cone blocks the path. The ego vehicle detects the cone and changes lanes again to avoid it.
6. **Crosswalk Halt:** Approaching the start/finish zebra crosswalk, the vehicle detects the crosswalk, decelerates smoothly to `0.0 m/s`, exports performance metrics, and terminates the simulation.

---

## Architectural Split & Interface Contract

The work is divided into two domains. Separate ownership reduces merge conflicts; coordination and integration testing are still required:

* **Yakup:** Gazebo Simulation Environment, BEV Warping + Far-Field Image Enhancement/Sharpening, Decision-Making (FSM), Vehicle Control, and HUD/Metrics Logger.
* **Mehmet:** Complete Classical CV Perception Pipeline (Binary Lane Segmentation, Fault-Tolerant Curved Lane Tracking, Gap-Based Solid/Dashed Classifier Fix, Obstacle & Crosswalk Detection) operating directly on Yakup's sharpened BEV output.

### Repository baseline and planned modules

The shared baseline is commit `ee63716` (the latest `origin/mehmet` fetched into Yakup's branch). Both developers should start from this same commit or a later commit agreed by both. The existing implementation is in `image_processing/python_bridge/cv_pipeline.py`; the current ROS integration is `image_processing/gazebo_ws/src/dash_lane_tracker/dash_lane_tracker/gazebo_lane_node.py`, and the world is `image_processing/gazebo_ws/src/dash_lane_tracker/worlds/dashed_lane_world.sdf`. The launch file is `image_processing/gazebo_ws/src/dash_lane_tracker/launch/dashed_lane.launch.py`.

The `preprocessing.py`, `fsm_controller.py`, `hud_logger.py`, `lane_perception.py`, `obstacle_perception.py`, `perception_pipeline.py`, and `slow_vehicle_controller.py` paths below are **planned new files**, not files already present. Existing IPM, enhancement, lane perception, controller and HUD code currently share `cv_pipeline.py`; each owner should implement their assigned components in the planned modules and coordinate any necessary changes to that shared file. Existing `image_processing/python_bridge/overtaking_policy.py` and the ROS `overtaking_policy_node.py` provide an earlier policy implementation; review their behavior during integration.

### Data Flow & Shared Contracts

```text
Raw Gazebo Camera Frame
        │
        ▼
[Yakup] image_processing/python_bridge/preprocessing.py  ──► outputs (bev_raw, bev_enhanced)
        │
        ▼
[Mehmet] image_processing/python_bridge/perception_pipeline.py  ──► outputs PerceptionState
        │
        ▼
[Yakup] image_processing/python_bridge/fsm_controller.py + image_processing/python_bridge/hud_logger.py  ──► Vehicle Commands + HUD + Metrics
```

```python
# Contract 1: Yakup's Preprocessing Output (passed to Mehmet every frame)
PreprocessedFrame = {
    "bev_raw": np.ndarray,        # Raw warped Bird's-Eye View (for before/after comparison)
    "bev_enhanced": np.ndarray,   # Denoised, contrast-enhanced & far-field sharpened BEV (BGR)
}

# Contract 2: Mehmet's Perception Output (passed to Yakup's FSM & HUD every frame)
PerceptionState = {
    # Lane Tracking & Geometry
    "left_poly": [a, b, c],               # Kalman-filtered 2nd-order poly coefficients (or None)
    "right_poly": [a, b, c],              # Kalman-filtered 2nd-order poly coefficients (or None)
    "lane_center_offset_m": float,        # Cross-Track Error (CTE) in meters
    "curvature_radius_m": float,          # Instantaneous road curvature radius in meters
    "divider_type": "DASHED" | "SOLID",   # Center lane marking classification
    "current_lane": "RIGHT" | "LEFT",     # Detected active ego lane

    # Obstacle & Crosswalk Detection
    "lead_vehicle_detected": bool,        # True if slow vehicle is inside ego-lane ROI
    "lead_vehicle_dist_m": float | None,  # Estimated BEV distance to slow vehicle (m)
    "cone_detected": bool,                # True if orange cone is inside ego-lane ROI
    "cone_dist_m": float | None,          # Estimated BEV distance to cone (m)
    "crosswalk_detected": bool,           # True if zebra crosswalk is detected ahead
    "crosswalk_dist_m": float | None,     # Estimated BEV distance to crosswalk (m)

    # Visualization Payload (Mehmet -> Yakup HUD)
    "debug_overlays": dict                # Contours/bounding boxes in BEV coordinates
}
```

> **Early Handoff Rule:** As soon as Yakup finishes Tasks A1 and A2, he records one manual lap and shares the `bev_enhanced` video (plus `ym_per_pix`, `xm_per_pix`, and calibrated `lane_width_px`) with Mehmet. Mehmet can then build, fix, and test his entire perception pipeline offline without needing Gazebo.

---

## Track A: Yakup's Responsibilities
**Focus:** Gazebo Simulation World, BEV Warping & Far-Field Sharpening/Enhancement, Vision-Driven FSM, Vehicle Control, Inverse-BEV HUD & Metrics.

### Owned Files
* `image_processing/gazebo_ws/src/dash_lane_tracker/worlds/` (world SDF and associated road assets); `image_processing/gazebo_ws/src/dash_lane_tracker/launch/` (launch scripts)
* `image_processing/gazebo_ws/src/dash_lane_tracker/dash_lane_tracker/slow_vehicle_controller.py`
* `image_processing/python_bridge/preprocessing.py` (IPM/BEV warp, far-field sharpening & enhancement)
* `image_processing/python_bridge/fsm_controller.py`
* `image_processing/python_bridge/hud_logger.py`
* `image_processing/gazebo_ws/src/dash_lane_tracker/dash_lane_tracker/gazebo_lane_node.py` (simulation loop & wiring)

### Out of Scope for Yakup
* Do not write lane binary masking, Sliding Window polynomial fitting, Solid/Dashed classification, or obstacle/crosswalk detection logic. Consume `PerceptionState` as a black box (use a mock `PerceptionState` generator to test the FSM prior to integration).

### Detailed Tasks

#### A1. Gazebo Oval Track & Scenario Setup (`image_processing/gazebo_ws/src/dash_lane_tracker/worlds/`)
* **Endless Oval Road:** Replace the straight road with a closed-loop, two-lane oval track featuring uniform asphalt and crisp lane markings.
* **Track Layout (in driving order):**
  1. **Start/Finish Crosswalk:** High-contrast white zebra crosswalk spanning both lanes. Spawn the ego vehicle directly on or immediately before it.
  2. **Dashed Section 1:** Dashed center divider exiting the start zone.
  3. **Solid Section:** Continuous solid center divider along a defined segment.
  4. **Dashed Section 2:** Dashed center divider leading back to the start/finish crosswalk.
* **Dynamic Slow Vehicle (`image_processing/gazebo_ws/src/dash_lane_tracker/dash_lane_tracker/slow_vehicle_controller.py`):** Spawn a second vehicle in the ego vehicle's lane on the solid-line section. Implement a simple velocity/waypoint controller so it drives steadily along its lane at **40–50% of the ego vehicle's cruising speed**.
* **Static Orange Construction Cone:** Place a bright orange construction cone in the adjacent (overtaking) lane along Dashed Section 2, with enough longitudinal distance after the overtake zone for the ego vehicle to stabilize.
* **BEV Calibration:** Calibrate and export the static homography matrix (`M`), inverse matrix (`M_inv`), meters-per-pixel constants (`ym_per_pix`, `xm_per_pix`), and standard BEV lane width in pixels (`lane_width_px`).

#### A2. BEV Warping & Far-Field Sharpening / Enhancement (`image_processing/python_bridge/preprocessing.py`)
Distant pixels in Bird's-Eye View suffer from heavy perspective stretching blur. Build a dedicated classical image enhancement pipeline that visibly restores sharpness and edge clarity without distorting colors (preserving orange cone and white lane hues for Mehmet's detectors):
* **High-Quality Perspective Warp:** Use `cv2.warpPerspective` with `cv2.INTER_CUBIC` or `cv2.INTER_LANCZOS4` instead of basic bilinear interpolation to minimize initial far-field blur.
* **Edge-Preserving Pre-Denoising:** Apply a lightweight **Bilateral Filter** (or subtle Gaussian denoising) before sharpening so asphalt grain is not amplified into false edges.
* **Illumination & Contrast Enhancement (LAB-CLAHE):** Convert to **LAB** color space and apply **CLAHE** strictly on the `L` (lightness) channel, then convert back to BGR. This boosts faded far-field lane contrast and handles shadows without shifting color channels.
* **Distance-Weighted Far-Field Sharpening:**
  * Implement **Unsharp Masking** (`cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)`) or **High-Boost / Laplacian Sharpening**.
  * Apply a **vertical spatial weighting mask** (pre-computed once at startup): apply strong sharpening to the **upper/far-field rows** of the BEV image where stretching blur is severe, tapering smoothly to minimal sharpening in the **bottom/near-field rows** to avoid halos and ringing artifacts.
* **Output Both Views:** Return both `bev_raw` and `bev_enhanced` so the visual improvement is verifiable in the HUD and demo video.

#### A3. Vision-Driven Finite State Machine & Control (`image_processing/python_bridge/fsm_controller.py`)
Implement a 9-state deterministic FSM driving steering angle and linear velocity:
1. **`START_LAUNCH`:** Ignore `crosswalk_detected` during initial launch (via time/distance grace period or stage gating) so the vehicle does not stop at `t = 0`. Transition to `LANE_KEEP_DASHED` once clear.
2. **`LANE_KEEP_DASHED`:** Track lane center using PID/Stanley steering on `lane_center_offset_m`. Scale target speed dynamically based on `curvature_radius_m` (faster on straights, slower on oval curves). Transition to `LANE_KEEP_SOLID` when `divider_type == "SOLID"`.
3. **`LANE_KEEP_SOLID`:** Continue lane keeping. If `lead_vehicle_detected` is True and `lead_vehicle_dist_m` enters the safety threshold, transition to `FOLLOW_SLOW_VEHICLE`.
4. **`FOLLOW_SLOW_VEHICLE`:** **Overtaking locked.** Use proportional distance control (Adaptive Cruise Control) to slow down and maintain a safe gap behind the slow vehicle. As soon as `divider_type == "DASHED"` is confirmed, transition to `OVERTAKE_LANE_CHANGE`.
5. **`OVERTAKE_LANE_CHANGE`:** Execute a smooth lateral offset trajectory (ramp/sigmoid) into the adjacent lane while accelerating back to cruising speed. Transition to `CRUISE_ADJACENT_LANE` once stabilized.
6. **`CRUISE_ADJACENT_LANE`:** Track the new lane normally. When `cone_detected` is True and `cone_dist_m` enters the avoidance threshold, transition to `AVOID_CONE_LANE_CHANGE`.
7. **`AVOID_CONE_LANE_CHANGE`:** Execute a smooth lane change back to the original lane to bypass the cone. Once centered, transition to `FINAL_APPROACH` (arming the crosswalk stop trigger).
8. **`FINAL_APPROACH`:** Cruise in the original lane after cone avoidance with crosswalk detection armed. Transition to `STOP_AT_CROSSWALK` when `crosswalk_detected` is True and `crosswalk_dist_m` reaches the braking zone.
9. **`STOP_AT_CROSSWALK`:** Smoothly decelerate to `0.0 m/s`, hold brake, trigger metrics export, and cleanly stop the simulation.

#### A4. Inverse-BEV HUD & Quantitative Metrics Logger (`image_processing/python_bridge/hud_logger.py`)
* **Inverse Homography Projection:** Warp the drivable lane corridor polygon, fitted lane curves, and detected obstacle/crosswalk markers from BEV back onto the raw forward camera frame using `M_inv`.
* **Before/After BEV Enhancement Picture-in-Picture:** Include a compact split panel on the HUD showing `bev_raw` vs. `bev_enhanced` side-by-side to visually showcase the far-field sharpening improvement.
* **Live Telemetry Overlay:** Display real-time **FSM State**, **Divider Type (`SOLID`/`DASHED`)**, **Speed (m/s)**, **CTE (cm)**, **Curvature Radius (m)**, and **FPS**.
* **Automated Metrics Export:** On reaching `STOP_AT_CROSSWALK`, write a CSV/JSON summary containing **Mean CTE (cm)**, **Max CTE (cm)**, **Average FPS**, and **Mean Frame Latency (ms)** for the CV and GitHub README.

---

## Track B: Mehmet's Responsibilities
**Focus:** Complete Classical CV Perception Pipeline (Binary Lane Segmentation, Fault-Tolerant Curved Lane Tracking, Solid/Dashed Classifier Bug Fix, Obstacle & Crosswalk Detectors).

### Owned Files
* `image_processing/python_bridge/lane_perception.py` (binary lane masking, Sliding Window + fallback recovery, polynomial fit, Kalman filter, geometry, fixed Solid/Dashed classifier)
* `image_processing/python_bridge/obstacle_perception.py` (Dynamic Ego-Lane ROI, slow vehicle, orange cone, crosswalk detectors)
* `image_processing/python_bridge/perception_pipeline.py` (orchestrates perception modules and returns `PerceptionState`)

### Out of Scope for Mehmet
* Do not edit Gazebo world files, BEV homography/sharpening (`image_processing/python_bridge/preprocessing.py`), vehicle physics, FSM transition rules, PID/ACC controllers, or HUD rendering. Focus purely on producing accurate, low-latency, flicker-free `PerceptionState` outputs from `bev_enhanced`.

### Detailed Tasks

#### B1. Binary Lane Segmentation (`image_processing/python_bridge/lane_perception.py`)
* Consume `bev_enhanced` (already contrast-enhanced and far-field sharpened by Yakup).
* Combine **HLS/HSV white-lane thresholding** with **Sobel-X gradient magnitude thresholding** to produce a crisp binary lane mask.
* **Important:** Keep a **gap-preserving binary mask** (light noise removal only — avoid aggressive vertical morphological closing that can merge two consecutive dashes into a single solid line).

#### B2. Fault-Tolerant Curved Lane Tracking & Dropout Recovery (`image_processing/python_bridge/lane_perception.py`)
* **Fix Forward-Lane Tracking Dropout:** Diagnose and eliminate the failure mode where the tracker stops detecting the forward lane:
  * Use **search-around-previous-poly** for fast frame-to-frame tracking, but automatically fall back to a full **histogram-seeded Sliding Window** search whenever detected lane pixels drop below a minimum confidence threshold or polynomial sanity checks fail (e.g., lane width out of expected range).
  * Implement a **Single-Boundary Fallback:** If one boundary (commonly the dashed center divider during a long gap) temporarily drops out while the outer boundary is clearly visible, synthesize the missing boundary by shifting the valid polynomial horizontally by `lane_width_px` rather than losing lock.
* **2nd-Order Polynomial + Kalman Filter:** Fit $x = ay^2 + by + c$ to both lane boundaries and smooth `(a, b, c)` across frames with a Kalman Filter to eliminate steering jitter on curves and dashed gaps.
* **Geometric Computations:**
  * Compute `lane_center_offset_m` (Cross-Track Error) at the bottom of the BEV frame.
  * Compute `curvature_radius_m` using $R = \frac{(1 + (2ay + b)^2)^{3/2}}{|2a|}$ scaled with `ym_per_pix` and `xm_per_pix`.

#### B3. Bug Fix & Optimization: Solid vs. Dashed Center-Line Classifier (`image_processing/python_bridge/lane_perception.py`)
* **Known Bug to Fix:** The current system misclassifies dashed roads as `"SOLID"` whenever it sees two consecutive dashed segments steadily in view (or accidentally samples the solid outer road edge / merges dashes via morphological closing).
* **Required Redesign:**
  * **Strict Center-Divider Sampling:** Extract a narrow curved strip strictly along the **center divider polynomial** (left boundary when in the right lane; right boundary when in the left lane) — never inspect the outer road shoulder line.
  * **Longitudinal Window Spanning Multiple Cycles:** Ensure the sampled vertical span covers at least **2–3 full dash + gap periods** in BEV.
  * **1D Vertical Run-Length & Gap-Transition Analysis:** Project the narrow divider strip into a 1D binary vertical profile (using the gap-preserving mask from B1). Measure:
    1. **Dark-Gap Presence:** Detect explicit `white → black → white` transitions and measure the maximum continuous dark-gap length in pixels.
    2. **Vertical Duty Cycle (Fill Ratio):** Ratio of white rows to total sampled rows.
    3. **Connected Component Count:** Count distinct vertically separated white segments (`cv2.connectedComponentsWithStats`).
  * **Classification Rule:**
    * Classify as `"SOLID"` **only** when vertical duty cycle is very high (e.g., > 0.85) **and** no dark gap exceeds the minimum inter-dash gap threshold.
    * Classify as `"DASHED"` when distinct dark gaps above the gap threshold are detected (even if 2+ dashed segments remain stably visible in the frame) and duty cycle falls in the dashed range (e.g., 0.20–0.70).
  * **Temporal Hysteresis:** Apply a **majority voting buffer** (5–7 frames) to prevent flickering right at solid/dashed transition boundaries.

#### B4. Classical CV Hazard & Crosswalk Detectors (`image_processing/python_bridge/obstacle_perception.py`)
* **Dynamic Ego-Lane ROI:** Generate a polygon mask bounded by `left_poly` and `right_poly` (shrunk slightly inward to exclude lane lines themselves) so detectors only inspect the active driving corridor.
* **Slow Lead Vehicle Detector:**
  * Inside the ego-lane ROI of `bev_enhanced`, isolate non-asphalt regions by combining **HLS/HSV deviation from asphalt** with **Sobel/Canny edge density** (strong horizontal rear-bumper edges, made sharper by `preprocessing.py`).
  * Apply morphological closing, filter by minimum contour area and width-to-height aspect ratio, and compute `lead_vehicle_dist_m` from the bottom-most contour pixel (`y_max`) in BEV.
* **Orange Construction Cone Detector:**
  * Convert the ego-lane ROI of `bev_enhanced` to **HSV/LAB** and apply a tuned orange color mask.
  * Clean noise with morphological opening/closing, validate contour area and aspect ratio, and compute `cone_dist_m` in BEV.
* **Zebra Crosswalk Detector:**
  * On the white-thresholded BEV mask, apply morphological opening and compute a **horizontal intensity projection (column/row histogram peak counting)**.
  * Set `crosswalk_detected = True` only when at least 3–4 regularly spaced bright peaks appear within a longitudinal band, and compute `crosswalk_dist_m`.

---

## Phase C: Joint Integration & Optimization (Yakup & Mehmet Together)

Once Track A and Track B pass standalone tests, merge both branches and execute these steps together:

1. **End-to-End Dry Run:** Execute the complete loop (`START_LAUNCH` → `SOLID` + `FOLLOW_SLOW_VEHICLE` → `DASHED` + `OVERTAKE` → `AVOID_CONE` → `FINAL_APPROACH` → `STOP_AT_CROSSWALK`) and log every state transition and detection timestamp.
2. **Sharpening, Lane-Lock & Classifier Co-Tuning:**
   * Verify that Yakup's far-field sharpening strength improves distant lane visibility without creating edge halos or false Sobel/Canny noise in Mehmet's detectors.
   * Stress-test the fixed `SOLID`/`DASHED` classifier across dashed straights, curves, and solid transitions to confirm zero false `"SOLID"` triggers when multiple dashes are visible.
   * Tune HSV/HLS thresholds, dark-gap thresholds, and temporal voting buffers so `cone_detected` and `crosswalk_detected` never false-trigger mid-maneuver.
3. **Control & Trajectory Calibration:**
   * Tune steering PID/Stanley gains for smooth tracking with minimal CTE on oval turns.
   * Calibrate ACC following distance (no rear-ending, no excessive lag) and lane-change lateral rates so both the slow vehicle and orange cone are cleared with safe margins.
   * Calibrate crosswalk braking distance so the vehicle stops cleanly before the zebra stripes.
4. **Runtime & Latency Optimization:**
   * Profile per-module execution time (`preprocessing`, `lane_perception`, `obstacle_perception`, `fsm_controller`, `hud_logger`).
   * Pre-compute static homography matrices, vertical sharpening weight masks, and static ROI masks once at startup; eliminate redundant color-space conversions; optimize `cv2.bilateralFilter` / Unsharp Mask kernel sizes to maximize real-time FPS.
5. **Final Portfolio Deliverables:**
   * Record a 30–45 second split-screen demo video (Gazebo 3rd-person view + Inverse-BEV HUD with Raw vs. Sharpened BEV panel).
   * Add the FSM diagram, enhancement comparison screenshot, and final logged metrics (Mean CTE, Max CTE, FPS, Latency) to the GitHub `README.md`.

## Parallel development and integration agreement

The task descriptions and ownership above remain the source of truth. Use the following process to make their integration predictable:

1. **Common starting point:** Both developers fetch the remote and branch from the same agreed commit. Keep Yakup's work on `yakup` and Mehmet's on `mehmet`. Share the exact commit IDs and merge the finished work through a reviewed integration branch or pull request; do not overwrite either branch. Do not assume a clean merge proves the behavior is correct.
2. **Shared files:** Yakup owns world, launch, ROS wiring, and packaging changes. Mehmet owns the new perception modules. `cv_pipeline.py`, `README.md`, dependency files, launch/packaging and shared configuration can affect both tracks: announce intended changes before editing and coordinate their integration. Each developer may add tests for their own modules.
3. **Freeze an interface together before coding:** The dictionaries above are the proposed contract, not an existing API. Agree on function signatures, constructor/reset behavior, calibration file format and location, image sizes and BGR/RGB conventions, valid warp region, coordinate origin and axes, polynomial coefficient units, offset sign, distance reference point, and curvature conventions. Version the agreed contract and shared example fixtures; communicate any changes before either branch depends on them.
4. **Unknown and stale data:** Agree on explicit representations for unavailable or low-confidence lane geometry, divider classification, lane identity and distances, plus timestamps and freshness limits. The displayed `SOLID`/`DASHED` and `LEFT`/`RIGHT` fields alone do not express uncertainty. Define a conservative controller response to missing or stale inputs and ensure invalid numeric values cannot silently permit a lane change.
5. **State and command integration:** `FINAL_APPROACH` is state 8, with crosswalk detection armed; `STOP_AT_CROSSWALK` is state 9. Agree on velocity/yaw-rate units and signs, lane-change completion criteria, lane identity during a maneuver, and the source of adjacent-lane clearance. Dashed markings alone do not establish that the adjacent lane is clear. Use one authoritative publisher for `/cmd_vel`; the existing policy node publishes `/overtaking/decision`, not vehicle commands. Preserve or explicitly replace the existing camera watchdog and stop behavior when wiring the new controller.
6. **Early handoff and reproducibility:** Alongside the enhanced video, share raw camera frames, frame rate, image dimensions, calibration matrices and scale, lane width, camera pose, coordinate conventions, track version, and representative labeled frames for each scenario. Store bulky recordings outside Git and share their location and revision. A BEV scale for road-plane pixels must be validated before using it as an obstacle distance.
7. **Integration checks:** Each owner runs their module tests and shares commands, dependencies, results, and known limitations. Jointly check the contract using recorded frames and mock perception states, then build the ROS package and run the full Gazebo scenario, including missing/stale inputs, divider transitions, lane changes, and stopping. Resolve conflicts together and rerun affected checks on the merged commit; record the commit and measured results.


## Implementation verification — 29 November 2026

The assignments above are preserved. The integrated entry point is now
`ros2 launch dash_lane_tracker oval.launch.py`. Yakup's implementation adds
`image_processing/python_bridge/lane_change_support.py` for visible destination
corridor checks and lane-reference transfer in the isolated course. The ROS
adapter is `scenario_node.py`; `gazebo_lane_node.py` remains the legacy
straight-road adapter. The supplied camera is Mehmet's windshield placement.

The integrated Gazebo scenario has executed following, overtaking, cone
avoidance, return to the original lane, and the final crosswalk stop. The
run exports frame CSV and summary JSON. Current setup, reproducible commands,
recordings and measured acceptance results are in [README.md](README.md) and
[reports/INTEGRATION_VERIFICATION.md](reports/INTEGRATION_VERIFICATION.md).
The forward-camera clearance check assumes the supplied one-vehicle scene
without rear traffic; broader traffic and camera configurations need their
own validation.
