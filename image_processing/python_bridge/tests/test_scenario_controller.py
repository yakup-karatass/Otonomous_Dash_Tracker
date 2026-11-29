import unittest
from fsm_controller import ScenarioController, State


def perception(**changes):
    value = dict(left_poly=[0,0,160],right_poly=[0,0,480],lane_center_offset_m=0.,
                 curvature_radius_m=1000.,divider_type='DASHED',current_lane='RIGHT',
                 debug_overlays={'tracking_mode':'poly'})
    value.update(changes)
    return value


class ScenarioTests(unittest.TestCase):
    def test_stale_and_missing_lane_stop(self):
        controller = ScenarioController()
        self.assertEqual(controller.update(perception(),.5,.1,1,0).speed_mps,0)
        self.assertEqual(controller.update(perception(left_poly=None),.5,.1,1,1).speed_mps,0)

    def test_launch_ignores_crosswalk_and_clearance_gates_overtake(self):
        c = ScenarioController(launch_distance=0)
        c.update(perception(crosswalk_detected=True,crosswalk_dist_m=1),0,.1,1,1)
        self.assertEqual(c.state,State.LANE_KEEP_DASHED)
        c.update(perception(divider_type='SOLID'),.5,.1,2,2)
        c.update(perception(divider_type='SOLID',lead_vehicle_detected=True,lead_vehicle_dist_m=6),.5,.1,3,3)
        self.assertEqual(c.state,State.FOLLOW_SLOW_VEHICLE)
        for i in range(10):
            c.update(perception(lead_vehicle_dist_m=6),.5,.1,4+i,4+i,False)
        self.assertEqual(c.state,State.FOLLOW_SLOW_VEHICLE)
        c.update(perception(lead_vehicle_dist_m=6),.5,.1,20,20,True)
        self.assertEqual(c.state,State.OVERTAKE_LANE_CHANGE)

    def test_crosswalk_stop_latches(self):
        c=ScenarioController()
        c.state=State.FINAL_APPROACH
        cmd=c.update(perception(crosswalk_detected=True,crosswalk_dist_m=1),0,.1,1,1)
        self.assertTrue(cmd.finished)
        self.assertEqual(cmd.state,'STOP_AT_CROSSWALK')
