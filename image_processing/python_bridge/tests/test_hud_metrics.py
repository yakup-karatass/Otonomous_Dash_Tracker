import json
import tempfile
import unittest
import numpy as np
from fsm_controller import Command
from hud_logger import MetricsLogger, render_hud
from split_screen_layout import SplitScreenManager, compute_split_geometries


class HudMetricsTests(unittest.TestCase):
    def test_export_measured_absolute_error(self):
        logger=MetricsLogger()
        logger.record(-.1,10)
        logger.record(.3,20)
        with tempfile.TemporaryDirectory() as path:
            report=logger.export(path)
            self.assertAlmostEqual(report['mean_cte_cm'],20)
            self.assertAlmostEqual(report['max_cte_cm'],30)
            self.assertAlmostEqual(report['mean_frame_latency_ms'],15)
            self.assertEqual(report['frames'],2)
            with open(path+'/summary.json') as stream:
                self.assertEqual(json.load(stream)['frames'],2)

    def test_inverse_projection_and_empty_detections(self):
        frame=np.zeros((180,320,3),np.uint8)
        pre={'bev_raw':frame,'bev_enhanced':frame}
        for perception in ({}, {'left_poly':[0,0,80],'right_poly':[0,0,240]}):
            result=render_hud(frame,pre,perception,Command(),np.eye(3),.5,25)
            self.assertEqual(result.shape,(540,960,3))

    def test_hazard_boxes_project_to_camera(self):
        frame=np.zeros((180,320,3),np.uint8)
        pre={'bev_raw':frame,'bev_enhanced':frame}
        state={'debug_overlays':{'cone_bbox':[180,70,30,30]}}
        output=render_hud(frame,pre,state,Command(),np.eye(3),0,25)
        # Identity projection; x=180,y=70 maps to x=540,y=210 in enlarged HUD.
        self.assertGreater(int(output[210,540,2]),0)

    def test_split_screen_50_50_geometries_and_headless_safety(self):
        left, right = compute_split_geometries(1920, 1080)
        self.assertEqual(left, (0, 0, 960, 1040))
        self.assertEqual(right, (960, 0, 960, 1040))
        self.assertEqual(left[2] + right[2], 1920)
        self.assertEqual(right[0], left[2])
        # Headless step must never raise even without DISPLAY
        mgr = SplitScreenManager(max_attempts=2)
        mgr.step()
        mgr.step()
        self.assertTrue(mgr.done)
        mgr.close()
