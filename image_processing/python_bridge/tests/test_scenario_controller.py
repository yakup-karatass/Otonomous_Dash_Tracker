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

    def test_follow_brakes_when_lead_disappears_without_proof_of_clearance(self):
        c=ScenarioController()
        c.state=State.FOLLOW_SLOW_VEHICLE
        c.speed=1.5
        for i in range(20):
            result=c.update(perception(),c.speed,.1,i,i)
        self.assertEqual(c.state,State.FOLLOW_SLOW_VEHICLE)
        self.assertEqual(result.speed_mps,0)
        result=c.update(perception(lead_vehicle_detected=True,lead_vehicle_dist_m=6),0,.1,21,21)
        self.assertGreater(result.speed_mps,0)

    def test_crosswalk_stripes_do_not_steer_braking_vehicle(self):
        c=ScenarioController()
        c.state=State.FINAL_APPROACH
        c.speed=.5
        c.update(perception(path_curvature=.04),.5,.1,1,1)
        result=c.update(perception(path_curvature=-.8,crosswalk_detected=True,crosswalk_dist_m=5),.5,.1,2,2)
        self.assertEqual(result.state,'STOP_AT_CROSSWALK')
        self.assertGreater(result.yaw_rate,0)
        self.assertAlmostEqual(result.yaw_rate,result.speed_mps*.04)

    def test_dash_permission_accounts_for_camera_near_blind_distance(self):
        c=ScenarioController(divider_evidence_offset_m=5.88)
        c.state=State.FOLLOW_SLOW_VEHICLE
        for i in range(55):
            c.update(perception(lead_vehicle_detected=True,lead_vehicle_dist_m=6),1,.1,i,i,True)
        self.assertEqual(c.state,State.FOLLOW_SLOW_VEHICLE)
        c.update(perception(divider_type='SOLID',lead_vehicle_detected=True,lead_vehicle_dist_m=6),1,.1,56,56,True)
        self.assertEqual(c.dashed_distance,0)
        for i in range(60):
            c.update(perception(lead_vehicle_detected=True,lead_vehicle_dist_m=6),1,.1,57+i,57+i,True)
        self.assertEqual(c.state,State.OVERTAKE_LANE_CHANGE)

    def test_cv_numeric_inputs_keep_command_json_serializable_during_braking(self):
        import json
        import numpy as np
        c=ScenarioController()
        c.state=State.STOP_AT_CROSSWALK
        c.speed=np.float64(.4)
        command=c.update(perception(crosswalk_detected=True,crosswalk_dist_m=np.float64(2.1)),np.float64(.4),.1,1,1)
        json.dumps(vars(command))
        self.assertIs(type(command.finished),bool)

    def test_confirmed_destination_vehicle_brakes_without_clearance_debounce(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.AVOID_CONE_LANE_CHANGE
        c.speed=1
        cmd=c.update(perception(destination_blocked=True),1,.1,1,1,False)
        self.assertLess(cmd.speed_mps,1)
        self.assertEqual(c.change_distance,0)

    def test_blocked_cone_return_waits_with_enough_lateral_maneuver_distance(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.CRUISE_ADJACENT_LANE
        for i in range(20):
            cmd=c.update(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=10),c.speed,.1,i,i,False)
        self.assertEqual(cmd.speed_mps,0)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)

    def test_confirmed_cone_dropout_cannot_restore_cruise_speed(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.CRUISE_ADJACENT_LANE
        c.speed=1
        c.update(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=10),1,.1,1,1,False)
        for i in range(20):
            result=c.update(perception(current_lane='LEFT'),c.speed,.1,2+i,2+i,False)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        self.assertEqual(result.speed_mps,0)
        self.assertIsNotNone(c.cone_distance)
        result=c.update(perception(current_lane='LEFT'),0,.1,23,23,True)
        self.assertEqual(c.state,State.AVOID_CONE_LANE_CHANGE)

    def test_lane_change_reference_uses_future_pursuit_point(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.AVOID_CONE_LANE_CHANGE
        c.speed=1
        result=c.update(perception(current_lane='LEFT',path_curvature=0),1,.1,1,1,True)
        self.assertLess(result.yaw_rate,-.03)

    def test_stationary_return_retains_spatial_dash_proof_but_needs_fresh_votes(self):
        c=ScenarioController(divider_evidence_offset_m=7.88)
        c.state=State.CRUISE_ADJACENT_LANE
        c.dashed_distance=20
        c.dashed_frames=0
        for i in range(4):
            c.update(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=10),0,.1,i,i,True)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        c.update(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=10),0,.1,5,5,True)
        self.assertEqual(c.state,State.AVOID_CONE_LANE_CHANGE)
        c=ScenarioController(divider_evidence_offset_m=7.88)
        c.state=State.CRUISE_ADJACENT_LANE
        c.dashed_distance=20
        for i in range(10):
            c.update(perception(current_lane='LEFT',divider_type='SOLID',cone_detected=True,cone_dist_m=10),0,.1,i,i,True)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        self.assertEqual(c.dashed_distance,0)

    def test_curved_lane_change_completion_uses_body_not_forward_plane_offset(self):
        c=ScenarioController()
        c.state=State.OVERTAKE_LANE_CHANGE
        c.change_distance=18
        for i in range(5):
            c.update(perception(current_lane='LEFT',lane_center_offset_m=.8,lane_body_offset_m=.1),.5,.1,i,i,True)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        c=ScenarioController()
        c.state=State.OVERTAKE_LANE_CHANGE
        c.change_distance=18
        for i in range(5):
            c.update(perception(current_lane='LEFT',lane_center_offset_m=0,lane_body_offset_m=1),.5,.1,i,i,True)
        self.assertEqual(c.state,State.OVERTAKE_LANE_CHANGE)

    def test_real_cone_can_abort_pass_once_vehicle_is_inside_left_lane(self):
        c=ScenarioController()
        c.state=State.OVERTAKE_LANE_CHANGE
        c.change_distance=10
        c.update(perception(current_lane='LEFT',cone_detected=True,cone_dist_m=12,lane_body_offset_m=.5),.5,.1,1,1,False)
        self.assertEqual(c.state,State.CRUISE_ADJACENT_LANE)
        self.assertEqual(c.cone_distance,12)
        c.update(perception(current_lane='LEFT'),0,.1,2,2,False)
        self.assertIsNotNone(c.cone_distance)


class LeadMemoryAndGeometryTests(unittest.TestCase):
    def test_final_approach_lead_dropout_does_not_accelerate_into_the_lead(self):
        # Reproduces the 2 Dec Night failure: following the lapping red car in
        # FINAL_APPROACH, its detection dropped out and the car sped to 3.2 m/s.
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.FINAL_APPROACH
        c.speed=1.4
        now=0.
        for _ in range(20):
            now+=.1
            cmd=c.update(perception(lead_vehicle_detected=True,lead_vehicle_dist_m=5.2),c.speed,.1,now,now)
        held=cmd.speed_mps
        for _ in range(15):
            now+=.1
            cmd=c.update(perception(),c.speed,.1,now,now)
            self.assertLessEqual(cmd.speed_mps,held+1e-6)
        self.assertIn('remembered',cmd.reason)

    def test_closing_lead_memory_predicts_a_shrinking_gap(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.FINAL_APPROACH
        c.speed=2.
        now=0.
        for d in (9.,8.5,8.,7.5,7.):
            now+=.1
            c.update(perception(lead_vehicle_detected=True,lead_vehicle_dist_m=d),c.speed,.1,now,now)
        distance,remembered=c.remembered_lead(None,False,c.speed,now+1.)
        self.assertTrue(remembered)
        self.assertLess(distance,7.)
        self.assertIsNone(c.remembered_lead(None,False,c.speed,now+5.)[0])

    def test_predicted_lane_geometry_limits_speed(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.LANE_KEEP_DASHED
        c.speed=3.2
        overlays={'tracking_mode':'single_fallback','geometry_predicted':True}
        cmd=c.update(perception(debug_overlays=overlays),3.2,.1,1,1)
        self.assertLess(cmd.speed_mps,3.2)


class DividerTapeTests(unittest.TestCase):
    @staticmethod
    def profile(start, pattern, step=.25, cells=40):
        # pattern(position_m) -> 1 paint, 0 gap, -1 unknown, for positions ahead
        return {'start_m': start, 'step_m': step,
                'values': [pattern(start + i * step) for i in range(cells)]}

    def drive(self, c, pattern, until, step=.5):
        while c.distance < until:
            c.integrate_divider(self.profile(5.88, lambda x, d=c.distance: pattern(d + x)))
            c.distance += step

    def test_solid_line_ending_beside_the_car_is_not_legal(self):
        solid_until = 90.
        # As in the world: the first dash after the solid section starts at 96 m.
        pattern = lambda s: 1 if s < solid_until else (1 if s >= 96 and (s - 96) % 8 < 4 else 0)
        c = ScenarioController()
        self.drive(c, pattern, 88.)
        self.assertFalse(c.tape_legal())      # rear bumper still beside solid paint
        self.drive(c, pattern, 93.)
        self.assertTrue(c.tape_legal())       # rear has passed the end of the solid

    def test_unobserved_divider_is_never_permission(self):
        c = ScenarioController()
        self.drive(c, lambda s: -1, 60.)
        self.assertFalse(c.tape_legal())

    def test_occluded_frames_accumulate_into_a_dashed_proof(self):
        # Each frame sees only 1.5 m of divider (lead car hides the rest).
        dashed = lambda s: 1 if s % 8 < 4 else 0
        c = ScenarioController()
        while c.distance < 40:
            def visible(i, d=c.distance):
                pos = d + 5.88 + i * .25
                return dashed(pos) if i < 6 else -1
            c.integrate_divider({'start_m': 5.88, 'step_m': .25, 'values': [visible(i) for i in range(40)]})
            c.distance += .5
        # The near field ahead is hidden, so legality must wait for coverage.
        self.assertFalse(c.tape_legal())
        c2 = ScenarioController()
        self.drive(c2, dashed, 40.)
        self.assertTrue(c2.tape_legal())

    def test_cone_in_destination_aborts_an_early_overtake(self):
        c = ScenarioController(cruise_speed=3.2)
        c.state = State.OVERTAKE_LANE_CHANGE
        c.change_distance = 4.
        c.update(perception(destination_blocked=True, destination_blocker='cone'), 1., .1, 1, 1, False)
        self.assertEqual(c.state, State.FOLLOW_SLOW_VEHICLE)


class CrosswalkStopTests(unittest.TestCase):
    def test_stop_never_accelerates_when_the_lead_moves_away(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.STOP_AT_CROSSWALK
        c.speed=1.4
        now=0.
        for lead in (6.,7.,8.,9.,10.):
            now+=.1
            cmd=c.update(perception(crosswalk_detected=True,crosswalk_dist_m=8.,lead_vehicle_detected=True,
                                    lead_vehicle_dist_m=lead),c.speed,.1,now,now)
            self.assertLessEqual(cmd.speed_mps,1.4)



class NoStopLaneChangeTests(unittest.TestCase):
    def test_inconclusive_destination_view_keeps_the_lane_change_moving(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.OVERTAKE_LANE_CHANGE
        c.speed=2.
        now=0.
        for _ in range(20):
            now+=.1
            cmd=c.update(perception(destination_blocked=False),c.speed,.1,now,now,False)
        self.assertGreater(cmd.speed_mps,1.)
        self.assertGreater(c.change_distance,0.)

    def test_confirmed_vehicle_in_destination_still_yields(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.OVERTAKE_LANE_CHANGE
        c.speed=1.
        cmd=c.update(perception(destination_blocked=True,destination_blocker='vehicle'),1.,.1,1,1,False)
        self.assertLess(cmd.speed_mps,1.)


class SmoothDrivingTests(unittest.TestCase):
    def test_brief_lane_dropout_brakes_smoothly_instead_of_stopping_dead(self):
        c=ScenarioController(cruise_speed=3.2)
        c.state=State.FINAL_APPROACH
        c.speed=3.
        c.update(perception(path_curvature=.02),3.,.1,1.,1.)
        cmd=c.update(perception(left_poly=None),3.,.1,1.1,1.1)
        self.assertGreater(cmd.speed_mps,2.5)
        self.assertGreater(cmd.yaw_rate,0)
        cmd=c.update(perception(left_poly=None),3.,.1,2.5,2.5)
        self.assertEqual(cmd.speed_mps,0)

    def test_lane_change_always_completes_once_established_in_target_lane(self):
        c=ScenarioController()
        c.state=State.AVOID_CONE_LANE_CHANGE
        c.change_distance=31.
        c.update(perception(current_lane='RIGHT',lane_body_offset_m=.9),.5,.1,1,1,True)
        self.assertEqual(c.state,State.FINAL_APPROACH)
