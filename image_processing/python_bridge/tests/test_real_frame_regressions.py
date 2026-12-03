"""Regressions on real Gazebo frames with ground truth from the known oval.

Frames were captured with ``gazebo_ws/tools/capture_dataset.py`` (teleported
poses, Day/Foggy/Night renderer) and labelled from the course geometry; the
labels are used here only for scoring. Each frame is processed cold, i.e. the
lane tracker must initialise from that single image.
"""
import json
from pathlib import Path
import sys
import unittest

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import BevCalibration, BevPreprocessor  # noqa: E402
from perception_pipeline import PerceptionPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).with_name('fixtures')
CAL = BevCalibration(**json.loads(
    (ROOT / 'image_processing/gazebo_ws/src/dash_lane_tracker/config/closed_course_wide.json').read_text()))
TRUTH = json.loads((FIXTURES / 'ground_truth.json').read_text())


def run(name, frames=1):
    truth = TRUTH[name]
    pipeline = PerceptionPipeline(lane_width_px=CAL.lane_width_px, xm_per_pix=CAL.xm_per_pix,
                                  ym_per_pix=CAL.ym_per_pix, initial_lane=truth['lane'])
    processed = BevPreprocessor(CAL).process(cv2.imread(str(FIXTURES / name)))
    for _ in range(frames):
        state = pipeline.process(processed, valid_mask=processed['valid_mask'], current_lane=truth['lane'])
    return state, truth


class RealFrameRegressions(unittest.TestCase):
    def assertLateral(self, state, truth, tolerance=0.3):
        lateral = state['debug_overlays']['lookahead_lateral_m']
        self.assertIsNotNone(lateral)
        self.assertAlmostEqual(lateral, truth['lookahead_lateral_m'], delta=tolerance)

    def test_night_zebra_beyond_headlights_is_detected_at_true_distance(self):
        state, truth = run('night_final_clear_0060.png')
        self.assertTrue(state['crosswalk_detected'])
        self.assertAlmostEqual(state['crosswalk_dist_m'], truth['crosswalk_m'], delta=1.0)
        self.assertFalse(state['lead_vehicle_detected'])
        self.assertLateral(state, truth)

    def test_night_distant_zebra_is_not_a_lead_vehicle(self):
        state, truth = run('night_final_clear_0052.png')
        self.assertTrue(state['crosswalk_detected'])
        self.assertAlmostEqual(state['crosswalk_dist_m'], truth['crosswalk_m'], delta=1.2)
        self.assertFalse(state['lead_vehicle_detected'])

    def test_left_lane_cone_is_detected_with_correct_lane_corridor(self):
        for name in ('day_left_lane_cone_0110.png', 'fog_left_lane_cone_0130.png'):
            with self.subTest(name=name):
                state, truth = run(name)
                self.assertTrue(state['cone_detected'])
                self.assertAlmostEqual(state['cone_dist_m'], truth['cone_m'], delta=1.5)
                self.assertLateral(state, truth)
                self.assertFalse(state['crosswalk_detected'])

    def test_tight_night_curve_tracks_lane_from_a_cold_start(self):
        state, truth = run('night_lap_right_0180.png')
        self.assertLateral(state, truth)

    def test_lead_car_hiding_divider_never_reads_as_dash_gaps(self):
        state, truth = run('fog_follow_solid_0085.png', frames=8)
        self.assertNotEqual(state['debug_overlays']['divider_metrics'].get('frame_vote'), 'DASHED')
        self.assertNotEqual(state['divider_type'], 'DASHED')
        self.assertTrue(state['lead_vehicle_detected'])
        self.assertGreater(state['debug_overlays']['occlusion_pixels'], 0)
        self.assertLateral(state, truth)

    def test_lead_car_on_zebra_does_not_capture_lane_fit(self):
        state, truth = run('day_final_with_lead_0158.png')
        self.assertLateral(state, truth)
        self.assertTrue(state['lead_vehicle_detected'])

    def test_car_being_overtaken_in_the_next_lane_is_not_our_lead(self):
        # Mid-overtake on the bend: ego in the inner lane, red car ahead in the
        # outer lane. It must be neither our lead nor block the destination.
        from lane_change_support import destination_polys, destination_assessment
        for name in ('day_overtake_alongside_0004.png', 'night_overtake_alongside_0004.png'):
            with self.subTest(name=name):
                truth = TRUTH[name]
                pipeline = PerceptionPipeline(lane_width_px=CAL.lane_width_px, xm_per_pix=CAL.xm_per_pix,
                                              ym_per_pix=CAL.ym_per_pix, initial_lane='LEFT')
                frame = cv2.imread(str(FIXTURES / name))
                processed = BevPreprocessor(CAL).process(frame)
                state = pipeline.process(processed, valid_mask=processed['valid_mask'], current_lane='LEFT')
                self.assertFalse(state['lead_vehicle_detected'])
                left, right = destination_polys(state['left_poly'], state['right_poly'], 'LEFT', 'LEFT',
                                                CAL.lane_width_px,
                                                road_lines=state['debug_overlays']['road_line_polys'])
                result = destination_assessment(processed['bev_enhanced'], processed['valid_mask'], left, right,
                                                pipeline.obstacle_perception, color_frame=processed['bev_raw'],
                                                camera_frame=frame, vehicle_exclude=pipeline.vehicle_exclusion(),
                                                paint=pipeline.last_paint)
                self.assertFalse(result['blocked'])


if __name__ == '__main__':
    unittest.main()
