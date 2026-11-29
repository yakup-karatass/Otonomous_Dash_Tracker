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


class CompleteStateTests(unittest.TestCase):
    def test_all_nine_states_with_confirmed_lane_changes(self):
        c=ScenarioController(launch_distance=0)
        now=0.
        def step(p,clearance=True):
            nonlocal now
            now+=.1
            return c.update(p,.5,.1,now,now,clearance)
        step(perception())
        step(perception(divider_type='SOLID'))
        step(perception(divider_type='SOLID',lead_vehicle_detected=True,lead_vehicle_dist_m=6))
        for _ in range(7): step(perception(lead_vehicle_dist_m=6))
        self.assertEqual(c.state,State.OVERTAKE_LANE_CHANGE)
        for _ in range(370): step(perception(current_lane='LEFT'))
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        step(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=10))
        self.assertEqual(c.state,State.AVOID_CONE_LANE_CHANGE)
        for _ in range(370): step(perception(current_lane='RIGHT'))
        self.assertEqual(c.state,State.FINAL_APPROACH)
        step(perception(crosswalk_detected=True,crosswalk_dist_m=1))
        self.assertEqual(c.state,State.STOP_AT_CROSSWALK)
        for _ in range(20): step(perception(crosswalk_detected=True,crosswalk_dist_m=1))
        result=c.update(perception(crosswalk_detected=True,crosswalk_dist_m=1),0,.1,now,now)
        self.assertTrue(result.finished)
        self.assertEqual(len(c.transitions),8)
        result=c.update(perception(crosswalk_detected=True,crosswalk_dist_m=20),0,.1,now,now)
        self.assertEqual(result.speed_mps,0)

    def test_nonfinite_clock_stops(self):
        c=ScenarioController()
        result=c.update(perception(),.5,.1,float('nan'),0)
        self.assertEqual(result.speed_mps,0)
        self.assertTrue(result.reason)

    def test_follow_recovers_when_false_lead_disappears(self):
        c=ScenarioController()
        c.state=State.FOLLOW_SLOW_VEHICLE
        for i in range(8):
            c.update(perception(),0,.1,i,i)
        self.assertEqual(c.state,State.LANE_KEEP_DASHED)

    def test_crosswalk_stripes_do_not_steer_braking_vehicle(self):
        c=ScenarioController()
        c.state=State.FINAL_APPROACH
        c.speed=.5
        c.update(perception(path_curvature=.04),.5,.1,1,1)
        result=c.update(perception(path_curvature=-.8,crosswalk_detected=True,crosswalk_dist_m=5),.5,.1,2,2)
        self.assertEqual(result.state,'STOP_AT_CROSSWALK')
        self.assertGreater(result.yaw_rate,0)
        self.assertAlmostEqual(result.yaw_rate,result.speed_mps*.04)
