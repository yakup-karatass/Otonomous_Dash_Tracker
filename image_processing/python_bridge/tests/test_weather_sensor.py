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

    def test_fog_frame_keeps_visible_lead_vehicle(self):
        root=Path(__file__).resolve().parents[3]
        cal=BevCalibration(**json.loads((root/'image_processing/gazebo_ws/src/dash_lane_tracker/config/closed_course_wide.json').read_text()))
        frame=cv2.imread(str(Path(__file__).with_name('fog_lead_fixture.png')))
        processed=BevPreprocessor(cal).process(frame)
        pipe=PerceptionPipeline(lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix)
        state=pipe.process(processed,valid_mask=processed['valid_mask'])
        self.assertTrue(state['lead_vehicle_detected'])
        self.assertGreater(state['lead_vehicle_dist_m'],2)
        self.assertEqual(state['debug_overlays']['lead_vehicle_method'],'camera_red_width')
        self.assertFalse(state['cone_detected'])
        self.assertEqual(state['divider_type'],'SOLID')

    def test_enhanced_orange_highlight_does_not_create_raw_cone(self):
        import numpy as np
        raw=np.full((360,640,3),65,np.uint8)
        raw[:,155:165]=240;raw[:,475:485]=240
        enhanced=raw.copy();cv2.circle(enhanced,(320,200),18,(15,120,245),-1)
        state=PerceptionPipeline().process({'bev_raw':raw,'bev_enhanced':enhanced})
        self.assertFalse(state['cone_detected'])
        state=PerceptionPipeline().process({'bev_raw':enhanced,'bev_enhanced':enhanced})
        self.assertTrue(state['cone_detected'])

    def test_near_solid_divider_blocks_far_future_dashes_and_unknown_revokes(self):
        import numpy as np
        from lane_perception import DividerClassifier
        mask=np.zeros((360,640),bool)
        for y in range(0,240,90):mask[y:y+40,157:164]=True
        mask[240:,157:164]=True
        classifier=DividerClassifier()
        for _ in range(10):label,_=classifier.update(mask,[0,0,160])
        self.assertEqual(label,'SOLID')
        mask[:]=False
        for y in range(0,360,90):mask[y:y+40,157:164]=True
        for _ in range(10):label,_=classifier.update(mask,[0,0,160])
        self.assertEqual(label,'DASHED')
        label,_=classifier.update(np.zeros_like(mask),[0,0,160])
        self.assertEqual(label,'SOLID')

    def test_camera_lead_width_and_turn_geometry_do_not_use_bev_body_stretch(self):
        import numpy as np
        from obstacle_perception import ObstaclePerception
        detector=ObstaclePerception()
        camera=np.full((360,640,3),65,np.uint8)
        camera[190:218,300:340]=(30,40,180)
        found,distance,_=detector.detect_camera_lead(camera,(360,640,3),[0,0,160],[0,0,480])
        self.assertTrue(found)
        focal=640/(2*np.tan(1.5/2))
        # Ground-plane range from the painted body's bottom edge (row 218).
        self.assertAlmostEqual(distance,(1.76-.665)*focal/(218-180)-5)
        # Independent of how the car is turned on a bend.
        _,turned,_=detector.detect_camera_lead(camera,(360,640,3),[0,.3,100],[0,.3,420])
        self.assertAlmostEqual(turned,distance)

    def test_destination_vehicle_is_blocking_even_if_warped_bev_is_empty(self):
        import numpy as np
        from lane_change_support import destination_clearance
        from obstacle_perception import ObstaclePerception
        bev=np.full((360,640,3),65,np.uint8)
        camera=bev.copy();camera[190:218,300:340]=(30,40,180)
        valid=np.full((360,640),255,np.uint8)
        clear,blocked=destination_clearance(bev,valid,[0,0,160],[0,0,480],ObstaclePerception(),camera_frame=camera)
        self.assertFalse(clear)
        self.assertTrue(blocked)

    def test_recorded_fog_cone_is_detected_before_near_blind_zone(self):
        root=Path(__file__).resolve().parents[3]
        cal=BevCalibration(**json.loads((root/'image_processing/gazebo_ws/src/dash_lane_tracker/config/closed_course_wide.json').read_text()))
        frame=cv2.imread(str(Path(__file__).with_name('fog_cone_fixture.png')))
        data=BevPreprocessor(cal).process(frame)
        state=PerceptionPipeline(initial_lane='LEFT',lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix).process(data,valid_mask=data['valid_mask'])
        self.assertTrue(state['cone_detected'])
        self.assertGreater(state['cone_dist_m'],5)
        self.assertLess(state['cone_dist_m'],18)

    def test_desaturated_fog_orange_is_not_lane_paint(self):
        import numpy as np
        from lane_perception import segment_lanes
        image=np.full((360,640,3),65,np.uint8)
        cv2.circle(image,(320,190),18,(150,175,210),-1)
        self.assertEqual(int(segment_lanes(image)[169:212,299:342].sum()),0)
