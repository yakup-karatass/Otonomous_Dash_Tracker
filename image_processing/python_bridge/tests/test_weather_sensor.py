"""Regression for own-headlight illumination misclassified as a near vehicle."""
import json
from pathlib import Path
import sys
import unittest
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preprocessing import BevCalibration,BevPreprocessor
from perception_pipeline import PerceptionPipeline


class WeatherSensorTests(unittest.TestCase):
    def test_night_headlight_pool_is_not_a_zero_distance_vehicle(self):
        root=Path(__file__).resolve().parents[3]
        config=root/'image_processing/gazebo_ws/src/dash_lane_tracker/config/closed_course_wide.json'
        cal=BevCalibration(**json.loads(config.read_text()))
        frame=cv2.imread(str(Path(__file__).with_name('night_headlight_fixture.png')))
        self.assertIsNotNone(frame)
        processed=BevPreprocessor(cal).process(frame)
        pipeline=PerceptionPipeline(bev_width=cal.bev_size[0],bev_height=cal.bev_size[1],lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix)
        state=pipeline.process(processed,valid_mask=processed['valid_mask'])
        self.assertIsNotNone(state['left_poly'])
        self.assertIsNotNone(state['right_poly'])
        self.assertTrue(state['lead_vehicle_dist_m'] is None or state['lead_vehicle_dist_m']>2)

    def test_tilted_vehicle_bumper_remains_detectable(self):
        import numpy as np
        from obstacle_perception import ObstaclePerception
        for angle in (20,30):
            with self.subTest(angle=angle):
                frame=np.full((360,640,3),65,np.uint8)
                polygon=cv2.boxPoints(((320,230),(100,60),angle)).astype(np.int32)
                cv2.fillConvexPoly(frame,polygon,(160,160,160))
                result=ObstaclePerception().process(frame,[0,0,160],[0,0,480])
                self.assertTrue(result.lead_vehicle_detected)

    def test_first_crosswalk_frame_does_not_replace_lane_boundaries(self):
        import numpy as np
        for top in (230, 290):
            with self.subTest(top=top):
                pipeline = PerceptionPipeline()
                clean = np.full((360, 640, 3), 65, np.uint8)
                clean[:, 155:165] = 240
                clean[:, 475:485] = 240
                pipeline.process(clean)
                moved = np.full_like(clean, 65)
                moved[:, 163:173] = 240
                moved[:, 483:493] = 240
                for x in range(188, 478, 40):
                    moved[top:top+55, x:x+16] = 240
                state = pipeline.process(moved)
                self.assertTrue(state['crosswalk_detected'])
                center = sum(np.polyval(state[key], 359) for key in
                             ('left_poly', 'right_poly')) / 2
                self.assertAlmostEqual(center, 328.5, delta=8)
                self.assertGreater(center, 322.5)  # Still tracks road movement.

    def test_single_right_boundary_keeps_its_identity_across_image_center(self):
        import numpy as np
        from lane_perception import LanePerception
        tracker = LanePerception()
        for shift in range(0, -201, -8):
            image = np.full((360, 640, 3), 65, np.uint8)
            if shift == 0:
                image[:, 155:165] = 240
            image[:, 475+shift:485+shift] = 240
            result = tracker.process(image)
        center = sum(np.polyval(poly, 359) for poly in
                     (result.left_poly, result.right_poly)) / 2
        self.assertLess(center, 160)
        self.assertAlmostEqual(np.polyval(result.right_poly, 359) -
                               np.polyval(result.left_poly, 359), 320, delta=10)
