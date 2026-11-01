"""Regression tests for Yakup-owned enhancement and control stages.

IPM, segmentation/lane extraction, and visual HUD rendering are deliberately
not tested here: they remain Mehmet's separately-owned integration stages.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv_pipeline as cp


H, W = cp.BEV_H, cp.BEV_W


def road_frame(level=100):
    """A simple RGB BEV road with two high-contrast lane markings."""
    image = np.full((H, W, 3), level, dtype=np.uint8)
    image[:, 145:153] = 255
    image[:, 487:495] = 255
    return image


class TestEnhancement(unittest.TestCase):
    def test_day_night_and_fog_are_classified_without_changing_shape(self):
        day = road_frame()
        night = (day.astype(np.float32) * 0.18).astype(np.uint8)
        # Low-contrast, bright image satisfies the fog detector criteria.
        fog = np.full((H, W, 3), 180, dtype=np.uint8)

        for frame, expected in ((day, "day"), (night, "night"), (fog, "fog")):
            enhanced, condition = cp.low_level_enhance(frame)
            self.assertEqual(condition, expected)
            self.assertEqual(enhanced.shape, frame.shape)
            self.assertEqual(enhanced.dtype, np.uint8)
            self.assertTrue(np.isfinite(enhanced).all())


class TestLaneController(unittest.TestCase):
    @staticmethod
    def lane_points(center_px=340.0, lane_width_px=350.0):
        y = np.arange(100, H, 3, dtype=np.float64)
        left = np.full_like(y, center_px - lane_width_px / 2)
        right = np.full_like(y, center_px + lane_width_px / 2)
        return left, y, right, y

    def test_centered_lane_has_near_zero_steering(self):
        controller = cp.LaneController()
        left, y, right, _ = self.lane_points(center_px=W / 2)
        steer, throttle, radius, offset, _ = controller.update(
            left, y, right, y, 0.05, (H, W), speed=10.0)
        self.assertAlmostEqual(offset, 0.0, places=2)
        self.assertAlmostEqual(steer, 0.0, places=2)
        self.assertGreaterEqual(throttle, 0.0)
        self.assertLessEqual(throttle, 1.0)
        self.assertGreater(radius, 0.0)

    def test_single_lane_dropout_uses_recent_fit_memory(self):
        controller = cp.LaneController()
        left, y, right, _ = self.lane_points(center_px=340.0)
        for _ in range(5):
            _, _, _, offset_before, _ = controller.update(
                left, y, right, y, 0.05, (H, W), speed=10.0)
        for _ in range(3):
            steer, throttle, radius, offset, _ = controller.update(
                np.array([]), np.array([]), right, y, 0.05, (H, W), speed=10.0)
            self.assertTrue(np.isfinite((steer, throttle, radius, offset)).all())
            self.assertAlmostEqual(offset, offset_before, delta=0.15)

    def test_empty_detections_fall_back_to_safe_slow_command(self):
        controller = cp.LaneController()
        steer, throttle, radius, offset, _ = controller.update(
            np.array([]), np.array([]), np.array([]), np.array([]),
            0.05, (H, W), speed=10.0)
        self.assertEqual(steer, 0.0)
        self.assertEqual(throttle, 0.1)
        self.assertEqual(radius, 1e4)
        self.assertEqual(offset, 0.0)


class TestMarkingStopGate(unittest.TestCase):
    def test_no_markings_stops_and_requires_reacquisition(self):
        gate = cp.MarkingStopGate(loss_timeout=0.45, reacquire_frames=3)
        self.assertTrue(gate.update(True, 0.00))
        self.assertTrue(gate.update(True, 0.05))
        self.assertFalse(gate.update(True, 0.10))
        self.assertFalse(gate.update(False, 0.11))
        self.assertFalse(gate.update(False, 0.40))
        self.assertTrue(gate.update(False, 0.56))
        self.assertTrue(gate.update(True, 0.60))
        self.assertTrue(gate.update(True, 0.65))
        self.assertFalse(gate.update(True, 0.70))

    def test_marking_visibility_requires_spatial_line_evidence(self):
        points = np.arange(60, dtype=np.float64)
        self.assertTrue(cp.has_trackable_markings(
            np.full_like(points, 150), points, np.array([]), np.array([])))
        self.assertFalse(cp.has_trackable_markings(
            np.full(20, 150), np.arange(20), np.array([]), np.array([])))

    def test_bev_evidence_requires_a_pair_with_expected_road_width(self):
        y = np.arange(60, dtype=np.float64)
        left = np.full_like(y, 160)
        right = np.full_like(y, 480)
        self.assertTrue(cp.has_trackable_lane_pair(
            left, y, right, y, expected_width_px=320))
        self.assertFalse(cp.has_trackable_lane_pair(
            left, y, np.array([]), np.array([]), expected_width_px=320))

    def test_bright_sky_is_not_lane_paint_without_asphalt_support(self):
        sky = np.full((H, W, 3), 218, dtype=np.uint8)
        support = cp.road_surface_support(sky, np.ones((H, W), dtype=bool))
        lx, ly, rx, ry, _, mask = cp.lane_extraction(
            sky, cond="day", road_support=support)
        self.assertFalse(mask.any())
        self.assertFalse(cp.has_trackable_markings(lx, ly, rx, ry))

    def test_warp_black_padding_does_not_create_asphalt_support(self):
        image = np.full((H, W, 3), 218, dtype=np.uint8)
        image[:, :40] = 0
        valid = np.zeros((H, W), dtype=bool)
        valid[:, 40:] = True
        support = cp.road_surface_support(image, valid)
        self.assertFalse(support.any())

        sky = np.full((180, 320, 3), 218, dtype=np.uint8)
        bev, matrix = cp.ipm_transform(sky)
        valid_bev = cv2.warpPerspective(
            np.full((180, 320), 255, dtype=np.uint8), matrix,
            (cp.BEV_W, cp.BEV_H), flags=cv2.INTER_NEAREST) > 0
        self.assertFalse(cp.road_surface_support(bev, valid_bev).any())

    def test_lane_detector_prefers_dashed_lane_dividers_over_outer_edges(self):
        image = np.full((H, W, 3), 90, dtype=np.uint8)
        image[:, 160:163] = 255
        image[:, 477:480] = 255
        for y in range(0, H, 48):
            image[y:y + 24, 265:269] = 255
            image[y:y + 24, 371:375] = 255
        lx, ly, rx, ry, _, _ = cp.lane_extraction(
            image, expected_lane_width_px=W / 6)
        self.assertGreater(len(lx), 30)
        self.assertGreater(len(rx), 30)
        self.assertAlmostEqual(float(np.mean(lx)), 267.0, delta=3.0)
        self.assertAlmostEqual(float(np.mean(rx)), 373.0, delta=3.0)

    def test_solid_outer_border_keeps_marking_watchdog_alive(self):
        mask = np.zeros((H, W), dtype=bool)
        mask[40:300, 80:83] = True
        mask[40:300, 557:560] = True
        self.assertTrue(cp.has_trackable_marking_pixels(mask))
        self.assertFalse(cp.has_trackable_marking_pixels(np.zeros_like(mask)))

    def test_camera_support_counts_solid_road_edges_but_not_sky(self):
        frame = np.full((180, 320, 3), 218, dtype=np.uint8)
        frame[60:, :] = 85
        for y in range(60, 180):
            frame[y, max(0, 105 - (y - 60)):max(0, 105 - (y - 60)) + 2] = 245
            x = min(318, 215 + (y - 60))
            frame[y, x:x + 2] = 245
        self.assertTrue(cp.camera_marking_evidence(frame))
        self.assertFalse(cp.camera_marking_evidence(
            np.full_like(frame, 218)))
