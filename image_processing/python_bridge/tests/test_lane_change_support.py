import unittest
import numpy as np
from lane_change_support import destination_polys,visible_destination_clear
from obstacle_perception import ObstaclePerception


class LaneChangeSupportTests(unittest.TestCase):
    def test_target_corridor_and_unobserved_rejection(self):
        left,right=destination_polys([0,0,240],[0,0,400],'RIGHT','LEFT',160)
        self.assertEqual(list(left),[0,0,80])
        self.assertEqual(list(right),[0,0,240])
        frame=np.full((360,640,3),65,np.uint8)
        detector=ObstaclePerception()
        self.assertTrue(visible_destination_clear(frame,np.full((360,640),255,np.uint8),left,right,detector))
        self.assertFalse(visible_destination_clear(frame,np.zeros((360,640),np.uint8),left,right,detector))
        frame[180:220,110:170]=(0,0,210)
        self.assertFalse(visible_destination_clear(frame,np.full((360,640),255,np.uint8),left,right,detector))


class RoadModelDestinationTests(unittest.TestCase):
    def test_destination_lane_uses_tracked_road_lines_on_bends(self):
        import numpy as np
        from lane_change_support import destination_polys
        lines={'-1':[1e-3,-.5,10.],'0':[1e-3,-.4,170.],'1':[1e-3,-.3,330.]}
        left,right=destination_polys([0,0,170],[0,0,330],'RIGHT','LEFT',160,road_lines=lines)
        np.testing.assert_allclose(left,lines['-1'])
        np.testing.assert_allclose(right,lines['0'])
        left,right=destination_polys([0,0,10],[0,0,170],'LEFT','RIGHT',160,road_lines=lines)
        np.testing.assert_allclose(left,lines['0'])
        np.testing.assert_allclose(right,lines['1'])
