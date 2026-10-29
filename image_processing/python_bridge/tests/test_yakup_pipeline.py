"""Regression tests for Yakup-owned enhancement and control stages.

IPM, segmentation/lane extraction, and visual HUD rendering are deliberately
not tested here: they remain Mehmet's separately-owned integration stages.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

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
