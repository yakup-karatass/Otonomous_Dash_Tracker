# Night / Foggy driving fixes — verification, 2 December 2026

Baseline: the uncommitted weather-safety working tree described in
[handover.md](../handover.md) (on top of `88f14a3`). Same ROS 2 Jazzy /
Gazebo Harmonic 8.11 Docker image, camera, calibration, road, vehicle, launch
interfaces and nine-state mission. Classical OpenCV/NumPy only.

## Summary

The reported problems — wrong road tracking, collisions and wrong orange-cone
handling in Night and Foggy mode — were reproduced and traced to five root
causes, all fixed. With the final code, **every full closed-loop mission run
completed all nine states with no collision, cone contact, road departure or
solid-line overtake** (table below), including whole missions in continuous
Night and continuous Fog and the previous Night-late failure scenario.

| Root cause (evidence) | Fix |
| --- | --- |
| Lane tracker lost the road on the 24 m bends and never recovered (vertical sliding windows; left-lane lateral error up to 4.6 m in every weather). The cone ROI follows the lane, so the real cone was never searched in the right place. | Structured three-line road model: comb Hough vote + Gauss-Newton fit of concentric arcs in metric BEV space, Kalman-filtered, geometric continuity gating and an anchored re-search. Steering/body offsets come from the exact arc, not an extrapolated pixel polynomial. |
| The red car's warped body/wheels look like lane lines; following closely, it pulled the lane fit by up to 3.5 m (the Night `FINAL_APPROACH` road departure) and hid the divider so its rows read as "dash gaps" (unsafe DASHED). | Camera-space vehicle silhouette warped into BEV as an occlusion mask: occluded pixels neither vote for lanes nor count as divider gaps. |
| Zebra not detected behind the lead car in Fog/Night (0/24) and dim at Night (8/24); a far zebra was reported as a "lead vehicle". | Lane-aligned rectified road image + morphological white top-hat (row-adaptive threshold) + metric stripe-pitch test; the whole crossing is masked from lane fitting and vehicle detection. |
| Following in the curve, each frame sees at most one dash, so "7 consecutive DASHED frames" never happened; the late overtake then met the cone in the destination lane and the car stopped astride the divider until the lapping car hit it. | Odometry-integrated *divider tape*: per-frame paint/gap/unknown cells keyed by travelled distance; overtaking is legal only when the divider from behind the rear bumper to the near field ahead was observed and has no paint run longer than a dash. An early overtake aborts back behind the lead if a cone blocks the destination lane. |
| A lead that disappeared for a moment (glitch, fog, occlusion) released the speed limit; stopping could re-accelerate when a car ahead cleared the crossing. | Lead memory (2 s, never assumes the gap grows); speed cap while geometry is only predicted; monotonic crosswalk stop. |

## Ground-truth perception evaluation (real Gazebo frames)

`tools/capture_dataset.py` teleports the ego car (and the red car) through the
course in Day, Foggy and Night and records 3,276 real rendered frames with true
poses; `tools/evaluate_dataset.py` replays each sequence through the production
pipeline (stateful, like driving) and scores it against the known oval
geometry. Labels are used for scoring only — never by the controller.

Sequences: full lap right lane (518 frames per weather), following on the solid
section (168), left lane towards the cone (152), final approach behind the red
car through the zebra (169), final approach with the zebra clear (85). Small
lateral/heading perturbations are applied throughout.

| Metric (Day / Fog / Night) | Before | After |
| --- | --- | --- |
| Lookahead lane-centre error, worst sequence p95 | 4.57 / 4.38 / 4.15 m | 0.15 / 0.15 / 0.13 m |
| Frames with lane error > 1 m (all sequences) | 122 / 126 / 147 | 0 / 0 / 0 |
| Real cone detected in its lane (0–14 m) | 0/30 / 0/30 / 0/30 | 30/30 / 30/30 / 28/30 |
| False cone detections | 0 / 0 / 0 | 0 / 0 / 0 |
| Zebra detected, clear approach (0–12 m) | 21/24 / 22/24 / 8/24 | 24/24 / 24/24 / 24/24 |
| Zebra detected behind the red car (0–12 m) | 12/24 / 0/24 / 0/24 | 24/24 / 24/24 / 24/24 |
| False crosswalk detections | 0 / 0 / 0 | 0 / 0 / 0 |
| False lead vehicle on an empty road | 15 / 16 / 26 | 0 / 0 / 2 |
| Lead car detected when present (−1–15 m) | 256/256 each | 256/256 each |

The two Night cone misses are at 0.3–0.8 m, where the cone leaves the bottom
of the view; the controller already latches cone distance by odometry. At
following ranges the camera reads the red car ~1 m *closer* than truth
(conservative). Full per-frame CSVs: `weather_fix_20261202/dataset_eval/`.

## Closed-loop missions (full scenario, `check_weather_safety.py`)

Headless `oval.launch.py` with default speeds (3.2 / 1.45 m/s). The checker
asserts held pose/time during weather changes, oriented 4×2.1 m footprints
against the red car and the cone, chassis road departure, no overtaking before
the solid section ends (course 90.1 m), and completion. New option
`--initial-weather night|fog|day` keeps one weather for the whole mission.

| Run | Weather | Result | Overtake start (course m) | Min cone clearance | Min straight bumper gap | Stop before zebra |
| --- | --- | --- | --- | --- | --- | --- |
| `night_run1` | Night→Fog→Night | **failed** (before divider tape): stopped astride divider, hit by lapping car | 157 | — | — | — |
| `night_run2` | Night→Fog→Night | completed | 92.8 | 2.75 m | 10.6 m | 5.6 m |
| `fog_run1` | Night→Fog (late Fog) | completed | 92.7 | 2.69 m | 10.58 m | 5.6 m |
| `all_night` | Night whole mission | completed | 92.4 | 3.00 m | 10.69 m | 5.6 m |
| `all_fog` | Fog whole mission | completed | 92.8 | 2.79 m | 10.32 m | 5.4 m |
| `all_day` | Day whole mission | completed | 93.2 | 2.78 m | 10.41 m | 5.6 m |
| `night_run3` | Night→Fog→Night | completed | 93.2 | 2.83 m | 10.52 m | 5.6 m |
| `final_*` (4 runs) | Night, Fog, Night-late, Fog-late | completed, but **rejected experiment**: heading damping raised straight following error to 0.6–0.8 m; reverted | 92.6–93.3 | 2.76–3.44 m | 9.4–10.1 m | 5.3–5.8 m |
| **`confirm_all_night`** | **Night whole mission, final code** | **completed** | 92.9 | 3.45 m | 10.38 m | 6.0 m |
| **`confirm_all_fog`** | **Fog whole mission, final code** | **completed** | 93.0 | 2.86 m | 10.25 m | 10.9 m |
| **`confirm_night_late`** | **Night→Fog→Night, final code** | **completed** | 93.3 | 2.92 m | 10.48 m | 5.8 m |

The `confirm_*` runs use the exact delivered source (identical runtime behaviour
to `all_*`, `night_run3`, `fog_run1`). Straight-road following lane error in
them was 0.05–0.08 m.

Every overtake started after the rear bumper had passed the end of the solid
divider (course 90 m + 2 m half length). `night_run2` reproduced the original
failure situation — following the lapping red car at ~5 m through the final
curve onto the zebra — and stopped correctly once the car cleared the crossing.
Launch logs of all completed runs contain no ERROR/exception/traceback.
Throughput 13.5–14.1 FPS, 66–73 ms mean processing latency (headless).

## Offline checks on the final source

- 64 Python tests pass (50 previous + real-frame regressions from the dataset,
  lead memory, divider tape, cone abort, monotonic stop, predicted-geometry cap).
- `tools/check_scenario_callback.py`: pass. `tools/check_pending_shutdown.py`: 3/3.

## Limits

- The vehicle-body lane offset (the arc extrapolated ~6 m behind the camera
  view) has ~1 m p95 error within ~15 m of a straight↔bend transition, where
  one arc cannot fit both. It is used only for lane-change completion and the
  HUD; steering uses the 10 m lookahead (p95 0.15 m). A near-field refit was
  tried and reverted (no clear gain); a compound-curve model would fix it.

- The red-car colour cue and the vehicle occlusion mask are specific to the
  supplied red vehicle; the generic BEV bumper detector remains as fallback.
- The road model assumes the oval's structure (three painted lines one lane
  width apart, locally circular). Other roads need their own validation.
- Runs were headless (software rendering without the Qt HUD window). The HUD
  renderer was checked offline on Night/Fog frames; the desktop GUI path itself
  was not re-run in this session.
- Completed missions are not a statistical reliability or durability estimate.

## Follow-up, 3 December 2026: no stops mid-mission, steadier steering

Manual GUI testing showed the car **stopping** after the solid section and at
the cone, and swaying after the cone return. Root causes and fixes:

| Problem (evidence) | Fix |
| --- | --- |
| Stopped mid-overtake: the adjacent lane was built by shifting the ego boundary sideways in pixels; on the bend it drifted into the red car's lane. | Destination lane from the tracked road model's lines (exact on bends). |
| Never actually passed the red car: the camera cue counted a car whose *edge* was near our lane as our lead, so it crawled behind a car in the other lane, then waited for it at the cone. | A vehicle is our lead / a destination obstacle only if its **centre** is inside that lane. |
| On the bend the red car was ranged ~2× too close (blob width assumes a rear view). | Ground-plane range from the painted body's bottom edge (known height, level camera); edge-cut blobs placed from their visible inner edge. Following-range error 1.15 m → 0.20 m. |
| Zebra paint / red-car BEV smear read as a vehicle in the destination check. | Paint, zebra and the red-car silhouette excluded from the generic detector there. |
| Inconclusive destination view, brief lane dropout and weather changes all braked to zero. | Inconclusive view keeps moving (70 % cruise); brief dropout brakes smoothly on the last path; weather change caps speed briefly instead of stopping. |
| Sway after the cone return (up to 1.8 m) in the GUI: the camera queue held 5 frames, so the slow GUI loop steered on stale images (~1 s effective delay). | Camera subscription depth 1 (newest frame); 70 % cruise for 20 m after a lane change; lane-change completion that cannot drag on (FINAL_APPROACH is armed in time). |

New real-frame sequence `overtake_alongside` (ego in the inner lane, red car
ahead in the outer lane on the bend): false "lead / destination blocked"
frames 17–18 → 0 of 68 in Day, Fog and Night.

| Run (final code) | Result | Overtake | Cone clearance | Worst lane-keeping error | Stops before zebra |
| --- | --- | --- | --- | --- | --- |
| `weather_fix_20261203/nostop3_night_late` (headless) | completed | 93.1 m | 3.40 m | 0.76 m | none |
| `manual_test_20261203/gui2_all_night` (desktop GUI) | completed | 92.7 m | 3.23 m | 0.62 m | none |
| `manual_test_20261203/gui2_all_fog` (desktop GUI) | completed | 92.8 m | 3.33 m | 0.68 m | none |

Before these fixes the same GUI scenarios stopped for up to 18 s mid-mission
and swayed up to 1.3–1.8 m after the cone. 70 offline tests pass. New helper
tools: `tools/run_headless_mission.sh` and `tools/summarize_mission.py`.
