"""Comprehensive offline unit tests for Track B (Mehmet) Classical CV Perception:
  - lane_perception.py (B1, B2, B3)
  - obstacle_perception.py (B4)
  - perception_pipeline.py (Contract 1 -> Contract 2)
"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BRIDGE_DIR))

from lane_perception import LaneCalibration, LanePerception, segment_lanes  # noqa: E402
from obstacle_perception import ObstaclePerception  # noqa: E402
from perception_pipeline import PerceptionPipeline  # noqa: E402

H, W = 360, 640


def make_synthetic_bev(
    left_dashed=True,
    right_dashed=False,
    phase=0,
    curve_a=0.0,
    center_shift_px=0.0,
    lane_width_px=320.0,
    asphalt=65,
    drop_left=False,
    drop_right=False,
):
    """Generate a synthetic 640x360 BGR BEV road with configurable markings & curvature."""
    img = np.full((H, W, 3), asphalt, dtype=np.uint8)
    dash_len, period = 44, 96
    half_w = lane_width_px / 2.0
    line_half = 5

    for y in range(H):
        dy = y - (H - 1)
        cx = W / 2.0 + center_shift_px + curve_a * (dy ** 2)
        lx = int(round(cx - half_w))
        rx = int(round(cx + half_w))

        if not drop_left:
            draw_l = (not left_dashed) or (((y + phase) % period) < dash_len)
            if draw_l:
                x1, x2 = max(0, lx - line_half), min(W, lx + line_half)
                img[y, x1:x2] = (240, 240, 240)

        if not drop_right:
            draw_r = (not right_dashed) or (((y + phase) % period) < dash_len)
            if draw_r:
                x1, x2 = max(0, rx - line_half), min(W, rx + line_half)
                img[y, x1:x2] = (240, 240, 240)

    return img


class TestTrackBLanePerception(unittest.TestCase):
    def test_b1_segmentation_preserves_three_line_two_lane_road(self):
        # A normal two-lane oval road has 3 parallel white markings (inner border,
        # center divider, outer border). Crosswalk suppression must NEVER wipe them.
        bev = np.full((H, W, 3), 65, dtype=np.uint8)
        for cx in (160, 320, 480):
            bev[:, cx - 4:cx + 4] = (240, 240, 240)
        mask = segment_lanes(bev)
        for cx in (160, 320, 480):
            self.assertGreater(mask[20:, cx - 6:cx + 6].any(axis=1).mean(), 0.90)

    def test_b1_segmentation_preserves_inter_dash_gaps(self):
        bev = make_synthetic_bev(left_dashed=True, right_dashed=False, phase=10)
        mask = segment_lanes(bev)
        self.assertEqual(mask.shape, (H, W))
        self.assertEqual(mask.dtype, bool)
        # Check left divider column profile still has clear black gaps
        left_col_profile = mask[20:, 145:175].any(axis=1)
        self.assertGreater(left_col_profile.mean(), 0.25)
        self.assertLess(left_col_profile.mean(), 0.70)

    def test_b2_curved_tracking_geometry_and_kalman_smoothing(self):
        pipe = PerceptionPipeline(bev_width=W, bev_height=H, lane_width_px=320.0)
        for i in range(10):
            bev = make_synthetic_bev(
                left_dashed=True, right_dashed=False,
                phase=i * 6, curve_a=0.0005, center_shift_px=25.0,
            )
            state = pipe.process({"bev_raw": bev, "bev_enhanced": bev})

        self.assertIsNotNone(state["left_poly"])
        self.assertIsNotNone(state["right_poly"])
        self.assertEqual(len(state["left_poly"]), 3)
        self.assertEqual(len(state["right_poly"]), 3)
        self.assertEqual(state["debug_overlays"]["tracking_mode"], "poly")
        # Positive center shift (+25 px) -> positive offset in meters (~ +0.29 m)
        self.assertGreater(state["lane_center_offset_m"], 0.15)
        self.assertLess(state["lane_center_offset_m"], 0.45)
        # Analytical radius for curve_a=0.0005 with xm=3.7/320, ym=30/360 is ~600.6 m
        self.assertAlmostEqual(state["curvature_radius_m"], 600.6, delta=40.0)

    def test_b2_single_boundary_fallback_and_total_loss_recovery(self):
        lp = LanePerception(LaneCalibration(W, H, 320.0))
        # Establish lock
        for i in range(5):
            res = lp.process(make_synthetic_bev(left_dashed=True, right_dashed=False, phase=i * 5))
        self.assertIsNotNone(res.left_poly)

        # Left dashed divider drops out completely; right solid shoulder stays visible
        for _ in range(4):
            res_drop = lp.process(make_synthetic_bev(drop_left=True, right_dashed=False))
            self.assertIsNotNone(res_drop.left_poly)
            self.assertIsNotNone(res_drop.right_poly)
            self.assertEqual(res_drop.tracking_mode, "single_fallback")
            self.assertAlmostEqual(res_drop.lane_center_offset_m, 0.0, delta=0.25)

        # Sustained total blackout -> lost
        blank = np.full((H, W, 3), 65, dtype=np.uint8)
        for _ in range(8):
            res_lost = lp.process(blank)
        self.assertEqual(res_lost.tracking_mode, "lost")
        self.assertIsNone(res_lost.left_poly)
        self.assertIsNone(res_lost.right_poly)

        # Road returns -> automatic Sliding Window re-acquisition
        res_rec = lp.process(make_synthetic_bev(left_dashed=True, right_dashed=False))
        self.assertIsNotNone(res_rec.left_poly)
        self.assertIsNotNone(res_rec.right_poly)

    def test_b3_strict_center_divider_fixes_steady_two_dash_bug(self):
        # Right lane: left boundary is DASHED center divider (3+ dashes steadily in view),
        # right boundary is SOLID outer shoulder. Must NEVER misclassify as SOLID.
        lp = LanePerception(LaneCalibration(W, H, 320.0), initial_lane="RIGHT", vote_window=7)
        for i in range(15):
            bev = make_synthetic_bev(left_dashed=True, right_dashed=False, phase=i * 4)
            res = lp.process(bev)
            self.assertEqual(res.divider_type, "DASHED")
            self.assertGreaterEqual(res.divider_metrics["max_gap_px"], 12)
            self.assertGreaterEqual(res.divider_metrics["components"], 2)

    def test_single_visible_dash_with_solid_outer_boundary_keeps_center(self):
        # One isolated dash is visible on the divider, with a solid shoulder.
        # Check both possible travel lanes; the shoulder must not determine
        # the divider label or pull the fitted center toward itself.
        for lane in ("RIGHT", "LEFT"):
            with self.subTest(lane=lane):
                lp = LanePerception(LaneCalibration(W, H, 320.0), initial_lane=lane)
                frame = np.full((H, W, 3), 65, dtype=np.uint8)
                divider_x, shoulder_x = (160, 480) if lane == "RIGHT" else (480, 160)
                frame[150:200, divider_x-5:divider_x+5] = 240
                frame[:, shoulder_x-5:shoulder_x+5] = 240
                for _ in range(8):
                    result = lp.process(frame)
                self.assertEqual(result.divider_type, "DASHED")
                self.assertIsNotNone(result.left_poly)
                self.assertIsNotNone(result.right_poly)
                self.assertAlmostEqual(result.lane_center_offset_m, 0.0, delta=0.15)

    def test_b3_solid_and_dashed_transitions_and_left_lane_sampling(self):
        lp = LanePerception(LaneCalibration(W, H, 320.0), initial_lane="RIGHT", vote_window=5)
        # 1) Dashed section
        for i in range(6):
            res = lp.process(make_synthetic_bev(left_dashed=True, right_dashed=False, phase=i * 5))
        self.assertEqual(res.divider_type, "DASHED")

        # 2) Solid section (center divider becomes solid)
        for _ in range(6):
            res = lp.process(make_synthetic_bev(left_dashed=False, right_dashed=False))
        self.assertEqual(res.divider_type, "SOLID")

        # 3) Single glitch frame must not flip SOLID immediately
        res_glitch = lp.process(make_synthetic_bev(left_dashed=True, right_dashed=False))
        self.assertEqual(res_glitch.divider_type, "SOLID")

        # 4) Switch to LEFT lane: now RIGHT boundary is the center divider (dashed),
        #    while LEFT boundary is the solid outer shoulder.
        lp.set_current_lane("LEFT")
        for i in range(6):
            res = lp.process(make_synthetic_bev(left_dashed=False, right_dashed=True, phase=i * 5))
        self.assertEqual(res.current_lane, "LEFT")
        self.assertEqual(res.divider_type, "DASHED")

    def test_b3_solid_line_with_warp_padding_and_small_seam_never_flips_dashed(self):
        lp = LanePerception(LaneCalibration(W, H, 320.0), initial_lane="RIGHT", vote_window=9)
        # Simulate BEV warp padding covering bottom 40% of left divider + a 16 px seam break
        valid_mask = np.full((H, W), 255, dtype=np.uint8)
        valid_mask[220:, :220] = 0
        solid = make_synthetic_bev(left_dashed=False, right_dashed=False)
        solid[110:126, 150:170] = 65  # 16 px shadow/seam break (well below 4 m dash gap)
        solid[valid_mask == 0] = 0

        for _ in range(15):
            res = lp.process(solid, valid_mask=valid_mask)
            self.assertEqual(res.divider_type, "SOLID")


class TestTrackBObstacleAndCrosswalkPerception(unittest.TestCase):
    def setUp(self):
        self.pipe = PerceptionPipeline(bev_width=W, bev_height=H, lane_width_px=320.0)

    def test_b4_clear_road_has_no_false_hazards(self):
        bev = make_synthetic_bev(left_dashed=True, right_dashed=False)
        state = self.pipe.process({"bev_raw": bev, "bev_enhanced": bev})
        self.assertFalse(state["lead_vehicle_detected"])
        self.assertIsNone(state["lead_vehicle_dist_m"])
        self.assertFalse(state["cone_detected"])
        self.assertIsNone(state["cone_dist_m"])
        self.assertFalse(state["crosswalk_detected"])
        self.assertIsNone(state["crosswalk_dist_m"])

    def test_b4_slow_lead_vehicle_detected_in_ego_lane(self):
        bev = make_synthetic_bev(left_dashed=False, right_dashed=False)
        # Draw a blue lead vehicle inside the ego lane (x=270..370, y=100..210)
        cv2.rectangle(bev, (270, 100), (370, 210), (190, 70, 30), -1)   # BGR blue body
        cv2.rectangle(bev, (280, 120), (360, 155), (45, 55, 65), -1)    # rear window
        cv2.rectangle(bev, (272, 198), (368, 210), (35, 35, 220), -1)   # rear bumper / taillights

        state = self.pipe.process({"bev_raw": bev, "bev_enhanced": bev})
        self.assertTrue(state["lead_vehicle_detected"])
        self.assertIsNotNone(state["lead_vehicle_dist_m"])
        expected_dist = (H - 1 - 210) * (30.0 / 360.0)
        self.assertAlmostEqual(state["lead_vehicle_dist_m"], expected_dist, delta=1.5)
        self.assertFalse(state["cone_detected"])
        self.assertFalse(state["crosswalk_detected"])

    def test_b4_orange_cone_detected_only_inside_ego_lane(self):
        # 1) Cone inside ego lane (BGR bright orange: B=15, G=120, R=245)
        bev_in = make_synthetic_bev(left_dashed=True, right_dashed=False)
        cv2.circle(bev_in, (320, 180), 16, (15, 120, 245), -1)
        state_in = self.pipe.process({"bev_raw": bev_in, "bev_enhanced": bev_in})
        self.assertTrue(state_in["cone_detected"])
        self.assertIsNotNone(state_in["cone_dist_m"])
        self.assertFalse(state_in["lead_vehicle_detected"])

        # 2) Cone outside ego lane (adjacent lane at x=70) must be ignored
        bev_out = make_synthetic_bev(left_dashed=True, right_dashed=False)
        cv2.circle(bev_out, (70, 180), 16, (15, 120, 245), -1)
        state_out = self.pipe.process({"bev_raw": bev_out, "bev_enhanced": bev_out})
        self.assertFalse(state_out["cone_detected"])
        self.assertIsNone(state_out["cone_dist_m"])

    def test_b4_zebra_crosswalk_detected_and_not_confused_with_vehicle(self):
        bev = make_synthetic_bev(left_dashed=True, right_dashed=False)
        # Draw 5 evenly spaced white zebra stripes across the ego lane at y=160..205
        for sx in range(200, 440, 48):
            cv2.rectangle(bev, (sx, 160), (sx + 22, 205), (245, 245, 245), -1)

        state = self.pipe.process({"bev_raw": bev, "bev_enhanced": bev})
        self.assertTrue(state["crosswalk_detected"])
        self.assertIsNotNone(state["crosswalk_dist_m"])
        expected_dist = (H - 1 - 205) * (30.0 / 360.0)
        self.assertAlmostEqual(state["crosswalk_dist_m"], expected_dist, delta=1.5)
        self.assertFalse(state["lead_vehicle_detected"])
        # Zebra stripes must not corrupt lane centering
        self.assertAlmostEqual(state["lane_center_offset_m"], 0.0, delta=0.15)

    def test_orange_cone_does_not_contaminate_lane_segmentation_mask(self):
        bev = make_synthetic_bev(left_dashed=True, right_dashed=False)
        cv2.circle(bev, (320, 180), 18, (15, 120, 245), -1)
        mask = segment_lanes(bev)
        # No lane-mask pixels should appear on the orange cone itself
        self.assertEqual(int(mask[168:192, 308:332].sum()), 0)

    def test_contract_2_schema_exact_keys(self):
        bev = make_synthetic_bev()
        state = self.pipe.process({"bev_raw": bev, "bev_enhanced": bev})
        expected_keys = {
            "left_poly",
            "right_poly",
            "lane_center_offset_m",
            "curvature_radius_m",
            "divider_type",
            "current_lane",
            "lead_vehicle_detected",
            "lead_vehicle_dist_m",
            "cone_detected",
            "cone_dist_m",
            "crosswalk_detected",
            "crosswalk_dist_m",
            "debug_overlays",
        }
        self.assertEqual(set(state.keys()), expected_keys)
        self.assertIn(state["divider_type"], ("DASHED", "SOLID"))
        self.assertIn(state["current_lane"], ("RIGHT", "LEFT"))
        self.assertIsInstance(state["debug_overlays"], dict)


if __name__ == "__main__":
    unittest.main()

class TestCurveGrassRegression(unittest.TestCase):
    def test_recorded_empty_curve_is_not_a_vehicle(self):
        frame=cv2.imread(str(Path(__file__).with_name('curve_grass_fixture.png')))
        self.assertIsNotNone(frame)
        pipeline=PerceptionPipeline(lane_width_px=319.5,xm_per_pix=8/639,ym_per_pix=20/359)
        state=pipeline.process(frame)
        self.assertFalse(state['lead_vehicle_detected'])
