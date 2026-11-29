"""Tests for Mehmet-owned stages: segmentation, temporal marking classification,
HUD overlay, and the separate overtaking safety policy.
"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

BRIDGE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BRIDGE_DIR))

import cv_pipeline as cp  # noqa: E402
from overtaking_policy import OvertakingPolicy  # noqa: E402
from weather import VALID_MODES, apply_synthetic_weather  # noqa: E402

H, W = cp.BEV_H, cp.BEV_W
CALIB_IMG = BRIDGE_DIR / "tools" / "kalibrasyon.png"


def make_bev_road(dashed=False, phase=0, color=(240, 240, 240), asphalt=80,
                  left_x=160, right_x=480, width=10):
    """Create a synthetic 640x360 RGB BEV road with solid or dashed markings."""
    img = np.full((H, W, 3), asphalt, dtype=np.uint8)
    half = width // 2
    if not dashed:
        img[:, left_x - half:left_x + half] = color
        img[:, right_x - half:right_x + half] = color
    else:
        dash_len, period = 42, 90
        for y in range(H):
            if (y + phase) % period < dash_len:
                img[y, left_x - half:left_x + half] = color
                img[y, right_x - half:right_x + half] = color
    return img


class TestLaneExtractionAndMarkingClassification(unittest.TestCase):
    def setUp(self):
        cp.reset_lane_classifier()

    def test_contract_and_gazebo_calibration_frame_across_weather(self):
        self.assertTrue(CALIB_IMG.is_file(), f"Missing calibration frame: {CALIB_IMG}")
        bgr = cv2.imread(str(CALIB_IMG))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        for mode in VALID_MODES:
            with self.subTest(weather=mode):
                cp.reset_lane_classifier()
                wx = apply_synthetic_weather(rgb, mode)
                bev, _ = cp.ipm_transform(wx)
                enh, cond = cp.low_level_enhance(bev)
                lx, ly, rx, ry, lane_type, mask = cp.lane_extraction(enh, cond=cond)

                self.assertEqual(mask.shape, (H, W))
                self.assertEqual(mask.dtype, bool)
                if mode == "glare":
                    # Glare saturates the right-side blob; left boundary still tracks.
                    self.assertGreater(max(len(lx), len(rx)), 50)
                else:
                    self.assertGreater(len(lx), 50)
                    self.assertGreater(len(rx), 50)
                self.assertEqual(lane_type, "Dashed")

    def test_long_run_solid_and_yellow_markings_stay_solid(self):
        for color in ((240, 240, 240), (235, 200, 35)):
            cp.reset_lane_classifier()
            road = make_bev_road(dashed=False, color=color)
            labels = []
            for _ in range(60):
                _, _, _, _, lane_type, _ = cp.lane_extraction(road, cond="day")
                labels.append(lane_type)
            self.assertTrue(all(lbl == "Solid" for lbl in labels))

    def test_long_run_moving_dashed_markings_stay_dashed(self):
        labels = []
        for i in range(60):
            road = make_bev_road(dashed=True, phase=i * 7)
            _, _, _, _, lane_type, _ = cp.lane_extraction(road, cond="day")
            labels.append(lane_type)
        self.assertTrue(all(lbl == "Dashed" for lbl in labels))

    def test_brief_occlusion_does_not_flip_solid_to_dashed(self):
        solid = make_bev_road(dashed=False)
        for _ in range(15):
            _, _, _, _, lt, _ = cp.lane_extraction(solid, cond="day")
            self.assertEqual(lt, "Solid")

        # 3 frames with a severe mid-road occlusion band (missing segment)
        occluded = solid.copy()
        occluded[110:250, :] = 80
        for _ in range(3):
            _, _, _, _, lt, _ = cp.lane_extraction(occluded, cond="day")
            self.assertEqual(lt, "Solid")

        # 3 frames of complete blackout / sensor dropout
        blank = np.full((H, W, 3), 80, dtype=np.uint8)
        for _ in range(3):
            _, _, _, _, lt, _ = cp.lane_extraction(blank, cond="day")
            self.assertEqual(lt, "Solid")

    def test_temporal_transition_solid_to_dashed_and_back(self):
        solid = make_bev_road(dashed=False)
        for _ in range(12):
            _, _, _, _, lt, _ = cp.lane_extraction(solid, cond="day")
        self.assertEqual(lt, "Solid")

        # Sustained dashed zone eventually transitions to Dashed
        for i in range(15):
            dashed = make_bev_road(dashed=True, phase=i * 6)
            _, _, _, _, lt, _ = cp.lane_extraction(dashed, cond="day")
        self.assertEqual(lt, "Dashed")

        # Returning to sustained solid zone transitions back to Solid
        for _ in range(15):
            _, _, _, _, lt, _ = cp.lane_extraction(solid, cond="day")
        self.assertEqual(lt, "Solid")

    def test_sustained_total_loss_triggers_safe_fallback_and_never_dashed(self):
        pipe = cp.LanePipeline(show_debug=False)
        blank_cam = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(12):
            steer, thr, radius, offset, _, _, _ = pipe.process(blank_cam, 5.0, 0.05)
        self.assertEqual(pipe.last_lane_type, "Unknown")
        self.assertEqual(thr, 0.1)
        self.assertEqual(steer, 0.0)
        self.assertEqual(radius, 1e4)
        self.assertEqual(offset, 0.0)


class TestHudOverlay(unittest.TestCase):
    def test_hud_renders_with_full_partial_and_empty_detections(self):
        bgr = cv2.imread(str(CALIB_IMG))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bev, M = cp.ipm_transform(rgb)
        enh, cond = cp.low_level_enhance(bev)
        cp.reset_lane_classifier()
        lx, ly, rx, ry, lane_type, mask = cp.lane_extraction(enh, cond=cond)

        telem = dict(
            condition=cond,
            steer=0.15,
            throttle=0.45,
            radius=850.0,
            offset=-0.12,
            lane_type=lane_type,
            mask=mask,
            cmd_linear=1.8,
            cmd_angular=-0.18,
        )
        # Full detections
        vis_full = cp.hud_overlay(rgb, M, lx, ly, rx, ry, telem)
        self.assertEqual(vis_full.shape, rgb.shape)
        self.assertEqual(vis_full.dtype, np.uint8)
        self.assertFalse(np.array_equal(vis_full, rgb))

        # Single-side detection
        vis_one = cp.hud_overlay(rgb, M, lx, ly, np.array([]), np.array([]), telem)
        self.assertEqual(vis_one.shape, rgb.shape)

        # Empty / degenerate detections (must never raise)
        vis_empty = cp.hud_overlay(
            rgb, M, np.array([100] * 20), np.array([100] * 20),
            np.array([]), np.array([]), telem,
        )
        self.assertEqual(vis_empty.shape, rgb.shape)


class TestOvertakingPolicy(unittest.TestCase):
    def test_dashed_marking_alone_never_permits_overtaking(self):
        policy = OvertakingPolicy(min_dashed_frames=5)
        t = 10.0
        for i in range(20):
            policy.update_marking("Dashed", t + i * 0.05)
        decision = policy.evaluate(t + 19 * 0.05)
        self.assertFalse(decision.overtake_allowed)
        self.assertEqual(decision.state, "CANDIDATE_WAIT_CLEARANCE")
        self.assertIn("clearance", decision.reason)

    def test_solid_marking_blocks_even_with_clearance(self):
        policy = OvertakingPolicy(min_dashed_frames=5)
        t = 10.0
        policy.update_clearance(True, t)
        policy.update_marking("Solid", t)
        decision = policy.evaluate(t)
        self.assertFalse(decision.overtake_allowed)
        self.assertEqual(decision.state, "KEEP_LANE")

    def test_confirmed_dashed_plus_fresh_clearance_and_safety_permits(self):
        policy = OvertakingPolicy(min_dashed_frames=5)
        t = 10.0
        for i in range(6):
            now = t + i * 0.05
            policy.update_marking("Dashed", now, condition="day", radius=500.0, offset=0.05)
            policy.update_clearance(True, now)
        decision = policy.evaluate(t + 5 * 0.05)
        self.assertTrue(decision.overtake_allowed)
        self.assertEqual(decision.state, "OVERTAKE_PERMITTED")

    def test_stale_clearance_revokes_permission(self):
        policy = OvertakingPolicy(min_dashed_frames=3, max_clearance_age_s=0.4)
        t = 10.0
        policy.update_clearance(True, t)
        for i in range(4):
            policy.update_marking("Dashed", t + i * 0.05)
        self.assertTrue(policy.evaluate(t + 0.15).overtake_allowed)

        # Marking stays fresh, but clearance ages past 0.4 s
        policy.update_marking("Dashed", t + 0.60)
        decision = policy.evaluate(t + 0.60)
        self.assertFalse(decision.overtake_allowed)
        self.assertIn("stale", decision.reason)

    def test_unsafe_weather_curve_or_offset_blocks_overtaking(self):
        for kwargs, expected_tag in (
            (dict(condition="fog", radius=500.0, offset=0.0), "fog"),
            (dict(condition="day", radius=60.0, offset=0.0), "tight_curve"),
            (dict(condition="day", radius=500.0, offset=0.95), "high_lateral_offset"),
        ):
            with self.subTest(expected=expected_tag):
                policy = OvertakingPolicy(min_dashed_frames=3)
                t = 1.0
                for i in range(4):
                    now = t + i * 0.05
                    policy.update_marking("Dashed", now, **kwargs)
                    policy.update_clearance(True, now)
                decision = policy.evaluate(t + 0.15)
                self.assertFalse(decision.overtake_allowed)
                self.assertIn(expected_tag, decision.reason)


if __name__ == "__main__":
    unittest.main()
