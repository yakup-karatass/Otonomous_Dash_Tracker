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
