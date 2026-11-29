import unittest

import cv2
import numpy as np

from preprocessing import BevCalibration, BevPreprocessor


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.points = ((0, 0), (63, 0), (63, 47), (0, 47))
        self.calibration = BevCalibration((64, 48), (64, 48), self.points,
                                          self.points, 0.02, 0.03, 32)

    def test_identity_warp_and_inverse(self):
        proc = BevPreprocessor(self.calibration)
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[15:30, 20:40] = (0, 130, 255)
        result = proc.process(frame)
        np.testing.assert_array_equal(result['bev_raw'], frame)
        np.testing.assert_allclose(proc.M @ proc.M_inv, np.eye(3), atol=1e-8)
        self.assertEqual(result['bev_enhanced'].shape, frame.shape)
        hsv = cv2.cvtColor(result['bev_enhanced'], cv2.COLOR_BGR2HSV)
        self.assertLess(hsv[22, 30, 0], 25)  # orange stays orange
        self.assertGreater(hsv[22, 30, 1], 100)

    def test_rejects_wrong_frame_size_and_degenerate_calibration(self):
        proc = BevPreprocessor(self.calibration)
        with self.assertRaises(ValueError):
            proc.process(np.zeros((24, 64, 3), np.uint8))
        invalid = BevCalibration((64, 48), (64, 48), ((0, 0),) * 4,
                                 self.points, 0.02, 0.03, 32)
        with self.assertRaises(ValueError):
            BevPreprocessor(invalid)

    def test_invalid_region_is_black(self):
        source = ((16, 12), (47, 12), (47, 35), (16, 35))
        calibration = BevCalibration((64, 48), (64, 48), source, source,
                                     0.02, 0.03, 32)
        result = BevPreprocessor(calibration).process(np.full((48, 64, 3), 100, np.uint8))
        self.assertEqual(int(result['valid_mask'][0, 0]), 0)
        self.assertTrue((result['bev_enhanced'][0, 0] == 0).all())
        self.assertEqual(int(result['valid_mask'][20, 20]), 255)


if __name__ == '__main__':
    unittest.main()
