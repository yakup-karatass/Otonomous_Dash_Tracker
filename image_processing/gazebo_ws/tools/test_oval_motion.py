#!/usr/bin/env python3
"""Check waypoint continuity and the moving car's lane geometry."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/dash_lane_tracker'))
from dash_lane_tracker.slow_vehicle_controller import oval_pose, LENGTH, STRAIGHT, RADIUS


class OvalMotionTests(unittest.TestCase):
    def test_segment_joins_are_continuous(self):
        for distance in (0, STRAIGHT, STRAIGHT + math.pi * RADIUS,
                         2 * STRAIGHT + math.pi * RADIUS, LENGTH):
            x1, y1, yaw1 = oval_pose(distance - 1e-5)
            x2, y2, yaw2 = oval_pose(distance + 1e-5)
            self.assertLess(math.hypot(x2 - x1, y2 - y1), 0.001)
            self.assertLess(abs(math.atan2(math.sin(yaw2-yaw1), math.cos(yaw2-yaw1))), .001)

    def test_outer_lane_start_and_solid_section(self):
        self.assertEqual(oval_pose(0), (-40.0, -26.0, 0.0))
        x, y, yaw = oval_pose(STRAIGHT + math.pi * RADIUS + 10)
        self.assertAlmostEqual(x, 30)
        self.assertAlmostEqual(y, 26)
        self.assertAlmostEqual(yaw, math.pi)


if __name__ == '__main__':
    unittest.main()
