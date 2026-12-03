# Ground-truth camera dataset — Day / Foggy / Night

Real frames rendered by the project's Gazebo simulator (640x360 windshield
camera), recorded with `image_processing/gazebo_ws/tools/capture_dataset.sh`.
The ego car and the red car are placed at known poses on the oval, so every
frame has exact ground truth. It is used only to **measure** the classical
OpenCV perception pipeline; the driving controller never sees these labels.

`weather_groundtruth_20261202/<weather>/<sequence>/`: `NNNN.png` frames and
`index.json` (course position, commanded and actual ego pose, red-car pose,
weather). Weathers: `day`, `fog`, `night`.

| Sequence | Frames per weather | Situation |
| --- | ---: | --- |
| `lap_right` | 518 | full lap in the right lane, small lateral/heading perturbations |
| `follow_solid` | 168 | following the red car on the solid-divider section |
| `left_lane_cone` | 152 | inner lane on the bend towards the orange cone |
| `overtake_alongside` | 68 | mid-overtake: ego in the inner lane, red car ahead in the outer lane |
| `final_with_lead` | 169 | final curve and zebra crossing behind the red car |
| `final_clear` | 85 | final curve and zebra crossing, no red car |

Score the current pipeline (inside the project Docker image):

```bash
python3 image_processing/gazebo_ws/tools/evaluate_dataset.py datasets/weather_groundtruth_20261202
```

Before/after results are in `reports/WEATHER_FIX_VERIFICATION.md` and
`reports/weather_fix_20261202/dataset_eval/`.
