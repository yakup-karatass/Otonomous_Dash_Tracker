"""Nine-state scenario controller; all distances and speeds use SI units.

Input is Mehmet's PerceptionState plus explicit timestamp and clearance.
Positive image offset means the target lies to the vehicle's right; ROS yaw
is positive left. Lane changes need fresh external clearance permission.
"""
from enum import Enum
from dataclasses import dataclass
import math


class State(str, Enum):
    START_LAUNCH = 'START_LAUNCH'
    LANE_KEEP_DASHED = 'LANE_KEEP_DASHED'
    LANE_KEEP_SOLID = 'LANE_KEEP_SOLID'
    FOLLOW_SLOW_VEHICLE = 'FOLLOW_SLOW_VEHICLE'
    OVERTAKE_LANE_CHANGE = 'OVERTAKE_LANE_CHANGE'
    CRUISE_ADJACENT_LANE = 'CRUISE_ADJACENT_LANE'
    AVOID_CONE_LANE_CHANGE = 'AVOID_CONE_LANE_CHANGE'
    FINAL_APPROACH = 'FINAL_APPROACH'
    STOP_AT_CROSSWALK = 'STOP_AT_CROSSWALK'


@dataclass
class Command:
    speed_mps: float = 0.0
    yaw_rate: float = 0.0
    state: str = State.START_LAUNCH.value
    target_lane: str = 'RIGHT'
    finished: bool = False
    reason: str = ''


class ScenarioController:
    def __init__(self, cruise_speed=0.5, lane_width=4.0, launch_distance=5.0):
        self.cruise = float(cruise_speed)
        self.lane_width = float(lane_width)
        self.launch_distance = float(launch_distance)
        self.reset()

    def reset(self):
        self.state = State.START_LAUNCH
        self.speed = self.distance = self.change_distance = 0.0
        self.dashed_frames = self.centered_frames = 0
        self.transitions = []
        self.complete = False
        self.missing_lead_frames = 0
        self.change_blocked_frames = 0
        self.last_path_curvature = 0.0

    def transition(self, state, now):
        if state != self.state:
            self.transitions.append({'time_s': now, 'from': self.state.value, 'to': state.value})
            self.state = state
            self.centered_frames = 0
            self.change_distance = 0.0
            self.change_blocked_frames = 0
            if state in (State.LANE_KEEP_SOLID, State.FOLLOW_SLOW_VEHICLE):
                # Never carry stale dashed counts into solid/following states
                self.dashed_frames = 0

    def update(self, perception, speed, dt, now, stamp, clearance=False):
        cmd = Command(state=self.state.value)
        if self.complete:
            cmd.finished = True
            return cmd
        if (not math.isfinite(now) or not math.isfinite(stamp) or not math.isfinite(dt) or dt <= 0 or dt > .5 or
                not math.isfinite(speed) or now - stamp > .5 or stamp > now + .05):
            cmd.reason = 'stale or invalid input'
            self.speed = 0.0
            return cmd
        p = perception
        mode = p.get('debug_overlays', {}).get('tracking_mode', 'lost')
        off = p.get('lane_center_offset_m', float('nan'))
        radius = p.get('curvature_radius_m', float('nan'))
        if (p.get('left_poly') is None or p.get('right_poly') is None or mode == 'lost'
                or not math.isfinite(off) or not math.isfinite(radius) or radius <= 0):
            self.speed = 0.0
            cmd.reason = 'lane unavailable'
            return cmd
        self.distance += max(speed, 0) * dt
        self.dashed_frames = self.dashed_frames + 1 if p.get('divider_type') == 'DASHED' else 0
        def distance(name):
            value = p.get(name + '_dist_m')
            return value if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0 else None
        lead, cone, zebra = distance('lead_vehicle'), distance('cone'), distance('crosswalk')
        self.missing_lead_frames = self.missing_lead_frames + 1 if lead is None and not p.get('lead_vehicle_detected') else 0
        if self.state == State.START_LAUNCH and self.distance >= self.launch_distance:
            self.transition(State.LANE_KEEP_DASHED, now)
        elif self.state == State.LANE_KEEP_DASHED and p.get('divider_type') == 'SOLID':
            self.transition(State.LANE_KEEP_SOLID, now)
        elif self.state == State.LANE_KEEP_SOLID and p.get('lead_vehicle_detected') and lead is not None and lead < 10:
            self.transition(State.FOLLOW_SLOW_VEHICLE, now)
        elif self.state == State.FOLLOW_SLOW_VEHICLE and self.missing_lead_frames >= 8:
            self.transition(State.LANE_KEEP_DASHED if p.get('divider_type') == 'DASHED' else State.LANE_KEEP_SOLID, now)
        elif self.state == State.FOLLOW_SLOW_VEHICLE and self.dashed_frames >= 7 and clearance:
            self.transition(State.OVERTAKE_LANE_CHANGE, now)
        elif self.state == State.CRUISE_ADJACENT_LANE and p.get('cone_detected') and cone is not None and cone < 16:
            if clearance and self.dashed_frames >= 5:
                self.transition(State.AVOID_CONE_LANE_CHANGE, now)
        elif self.state == State.FINAL_APPROACH and p.get('crosswalk_detected') and zebra is not None and zebra < 10:
            self.transition(State.STOP_AT_CROSSWALK, now)
        changing = self.state in (State.OVERTAKE_LANE_CHANGE, State.AVOID_CONE_LANE_CHANGE)
        target_lane = 'LEFT' if self.state in (State.OVERTAKE_LANE_CHANGE, State.CRUISE_ADJACENT_LANE) else 'RIGHT'
        original_offset = off
        target = self.cruise * min(1., math.sqrt(radius / 30.))
        if self.state == State.FOLLOW_SLOW_VEHICLE:
            target = min(target, max(0., .55 * (lead - 2.6))) if lead is not None else 0.
        if self.state == State.CRUISE_ADJACENT_LANE and p.get('cone_detected') and cone is not None and cone < 10:
            target = min(target, max(0., .35 * (cone - 3.5)))
        if changing:
            if not clearance:
                self.change_blocked_frames += 1
                # Debounce brief 1-4 frame clearance flickers during an active lane change
                # so the vehicle does not hesitate/stall while bypassing a cone.
                if self.change_blocked_frames >= 5:
                    target = 0.
                else:
                    self.change_distance += max(speed, 0) * dt
            else:
                self.change_blocked_frames = 0
                self.change_distance += max(speed, 0) * dt
            u = min(1., self.change_distance / 18.)
            blend = u*u*(3-2*u)
            # The perception adapter must retain the source lane while changing;
            # target-lane confirmation is required before leaving this state.
            if p.get('current_lane') != target_lane:
                off += (-1 if target_lane == 'LEFT' else 1) * self.lane_width * blend
            self.centered_frames = self.centered_frames + 1 if u == 1 and p.get('current_lane') == target_lane and abs(off) < .3 else 0
            if self.centered_frames >= 5:
                self.transition(State.CRUISE_ADJACENT_LANE if target_lane == 'LEFT' else State.FINAL_APPROACH, now)
        if self.state == State.STOP_AT_CROSSWALK:
            target = min(target, math.sqrt(max(0., 2 * .65 * (zebra - 2)))) if zebra is not None else 0.
            if zebra is not None and zebra <= 2:
                target = 0.
        self.speed += max(-1.8*dt, min(1.0*dt, target - self.speed))
        if target == 0 and self.speed < .01:
            self.speed = 0.
        curvature=p.get('path_curvature')
        # Hold clean road curvature whenever a crosswalk is detected ahead (not just
        # after STOP_AT_CROSSWALK starts) so zebra stripes never make the car swerve.
        if self.state == State.STOP_AT_CROSSWALK or (
            self.state == State.FINAL_APPROACH and p.get('crosswalk_detected')
        ):
            curvature=self.last_path_curvature
        elif curvature is not None and math.isfinite(curvature):
            self.last_path_curvature=curvature
        if curvature is not None and math.isfinite(curvature):
            yaw=self.speed*(curvature-2*(off-original_offset)/100.)
        else:
            yaw = -self.speed * .18 * off
        cmd = Command(self.speed, max(-.35, min(.35, yaw)), self.state.value, target_lane)
        cmd.finished = self.state == State.STOP_AT_CROSSWALK and self.speed == 0 and abs(speed) < .02
        self.complete = cmd.finished
        return cmd
