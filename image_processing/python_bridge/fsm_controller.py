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
    TAPE_CELL_M = 0.25

    def __init__(self, cruise_speed=0.5, lane_width=4.0, launch_distance=5.0, divider_evidence_offset_m=0.0,
                 lead_memory_s=2.0, vehicle_rear_m=2.0, tape_ahead_m=10.5, max_dash_m=5.0):
        self.cruise = float(cruise_speed)
        self.lead_memory_s = float(lead_memory_s)
        self.vehicle_rear_m = float(vehicle_rear_m)
        self.tape_ahead_m = float(tape_ahead_m)
        self.max_dash_m = float(max_dash_m)
        self.lane_width = float(lane_width)
        self.launch_distance = float(launch_distance)
        self.divider_evidence_offset_m = float(divider_evidence_offset_m)
        self.reset()

    def reset(self):
        self.state = State.START_LAUNCH
        self.speed = self.distance = self.change_distance = 0.0
        self.dashed_frames = self.centered_frames = 0
        self.dashed_distance = 0.0
        self.transitions = []
        self.complete = False
        self.missing_lead_frames = 0
        self.change_blocked_frames = 0
        self.last_path_curvature = 0.0
        self.cone_distance = None
        self.lead_track = None
        self.tape = {}
        self.tape_used = False
        self.last_lane_time = None
        self.settle_until = None

    # ---- divider tape: odometry-integrated divider observations -------------
    def integrate_divider(self, profile):
        """Accumulate per-frame divider paint/gap/unknown cells by travel distance.

        Following closely, the lead car hides most of the divider and a single
        frame cannot see two dash periods. The tape remembers every cell that
        was actually seen, so legality covers the road beside and behind the
        car, not only the visible field.
        """
        if not profile or not profile.get('values'):
            return
        self.tape_used = True
        step = float(profile['step_m'])
        base = self.distance + float(profile['start_m'])
        for i, value in enumerate(profile['values']):
            if value < 0:
                continue
            cell = int(math.floor((base + i * step) / self.TAPE_CELL_M))
            paint, gap = self.tape.get(cell, (0, 0))
            self.tape[cell] = (paint + (value == 1), gap + (value == 0))
        floor_cell = int(math.floor((self.distance - 30.0) / self.TAPE_CELL_M))
        for cell in [c for c in self.tape if c < floor_cell]:
            del self.tape[cell]

    def tape_legal(self):
        """True when the divider from behind the rear bumper to the near field
        ahead was observed and contains no paint run longer than a dash."""
        lo = int(math.floor((self.distance - self.vehicle_rear_m) / self.TAPE_CELL_M))
        hi = int(math.ceil((self.distance + self.tape_ahead_m) / self.TAPE_CELL_M))
        # Runs are measured over their full length (a solid line ending just
        # inside the window is still a solid line), so scan from further back.
        back = lo - int(math.ceil((self.max_dash_m + 1.0) / self.TAPE_CELL_M))
        run = longest = gaps = observed = 0
        for cell in range(back, hi):
            paint, gap = self.tape.get(cell, (0, 0))
            inside = cell >= lo
            if inside and paint + gap:
                observed += 1
            if gap > paint:
                gaps += inside
                run = 0
            else:                       # paint or unobserved counts against legality
                run += 1
                if inside:
                    longest = max(longest, run)
        total = max(1, hi - lo)
        cell = self.TAPE_CELL_M
        return observed / total >= .80 and longest * cell <= self.max_dash_m and gaps * cell >= 2.0

    def remembered_lead(self, lead, detected, speed, now):
        """Lead range for speed limiting, bridging short detection dropouts.

        A vehicle that vanishes (fog, night, occlusion, a perception glitch)
        is not proof of a clear road. For ``lead_memory_s`` the last range is
        propagated with the measured closing rate, never assuming it grows.
        """
        if lead is not None and detected:
            track = self.lead_track
            rate = 0.0
            if track is not None and 0 < now - track['time'] <= 1.0:
                measured = (lead - track['dist']) / (now - track['time'])
                rate = .6 * track['rate'] + .4 * max(-6.0, min(6.0, measured))
            self.lead_track = dict(dist=float(lead), time=float(now), rate=rate)
            return float(lead), False
        track = self.lead_track
        if track is None or now - track['time'] > self.lead_memory_s:
            self.lead_track = None
            return None, False
        age = now - track['time']
        closing = min(track['rate'], 0.0)
        return max(0.0, track['dist'] + closing * age), True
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
            cmd.reason = 'lane unavailable'
            if self.last_lane_time is not None and now - self.last_lane_time <= .7 and self.state != State.STOP_AT_CROSSWALK:
                # A brief dropout (fog, glare): brake smoothly on the last
                # measured path instead of stopping dead; a longer loss stops.
                self.speed = max(0., self.speed - 1.8 * dt)
                cmd.speed_mps = float(self.speed)
                cmd.yaw_rate = float(max(-.35, min(.35, self.speed * self.last_path_curvature)))
                return cmd
            self.speed = 0.0
            return cmd
        self.last_lane_time = now
        self.distance += max(speed, 0) * dt
        dashed = p.get('divider_type') == 'DASHED'
        self.dashed_frames = self.dashed_frames + 1 if dashed else 0
        near_gap = p.get('debug_overlays',{}).get('divider_metrics',{}).get('near_gap_visible',True)
        anchored = near_gap or self.dashed_distance > 0
        self.dashed_distance = self.dashed_distance + max(speed, 0)*dt if dashed and anchored else 0.0
        self.integrate_divider(p.get('debug_overlays', {}).get('divider_profile'))
        if self.tape_used:
            # Spatial proof from observed cells replaces consecutive-frame votes.
            crossing_legal = self.tape_legal()
            votes_ok = lambda needed: True
        else:
            crossing_legal = dashed and self.dashed_distance >= self.divider_evidence_offset_m
            votes_ok = lambda needed: self.dashed_frames >= needed
        def distance(name):
            value = p.get(name + '_dist_m')
            return value if isinstance(value, (float, int)) and math.isfinite(value) and value >= 0 else None
        lead, cone, zebra = distance('lead_vehicle'), distance('cone'), distance('crosswalk')
        if self.state in (State.OVERTAKE_LANE_CHANGE, State.CRUISE_ADJACENT_LANE, State.AVOID_CONE_LANE_CHANGE):
            if self.cone_distance is not None:
                self.cone_distance=max(0., self.cone_distance-max(speed,0)*dt)
            if cone is not None and p.get('cone_detected'):
                self.cone_distance=cone if self.cone_distance is None else min(cone,self.cone_distance)
            cone=self.cone_distance
        else:
            self.cone_distance=None
        self.missing_lead_frames = self.missing_lead_frames + 1 if lead is None and not p.get('lead_vehicle_detected') else 0
        lead_limit, lead_remembered = self.remembered_lead(lead, bool(p.get('lead_vehicle_detected')), speed, now)
        if self.state == State.START_LAUNCH and self.distance >= self.launch_distance:
            self.transition(State.LANE_KEEP_DASHED, now)
        elif self.state == State.LANE_KEEP_DASHED and p.get('divider_type') == 'SOLID':
            self.transition(State.LANE_KEEP_SOLID, now)
        elif self.state == State.LANE_KEEP_SOLID and p.get('lead_vehicle_detected') and lead is not None and lead < 10:
            self.transition(State.FOLLOW_SLOW_VEHICLE, now)
        elif self.state == State.FOLLOW_SLOW_VEHICLE and votes_ok(5) and crossing_legal and clearance:
            self.transition(State.OVERTAKE_LANE_CHANGE, now)
        elif (self.state == State.OVERTAKE_LANE_CHANGE and p.get('destination_blocker') == 'cone'
              and p.get('current_lane') != 'LEFT' and self.change_distance < 9.0):
            # A static cone in the destination lane early in the pass: return
            # behind the lead instead of stopping astride the divider.
            self.transition(State.FOLLOW_SLOW_VEHICLE, now)
        elif (self.state == State.OVERTAKE_LANE_CHANGE and p.get('current_lane') == 'LEFT'
              and cone is not None and cone < 16 and abs(p.get('lane_body_offset_m',off)) < .8):
            # Once inside the left lane, a real cone takes priority over exact
            # centering/finishing the pass. Plan the guarded return next frame.
            self.transition(State.CRUISE_ADJACENT_LANE, now)
        elif self.state == State.CRUISE_ADJACENT_LANE and cone is not None and cone < 16:
            if clearance and votes_ok(5) and crossing_legal:
                self.transition(State.AVOID_CONE_LANE_CHANGE, now)
        elif self.state == State.FINAL_APPROACH and p.get('crosswalk_detected') and zebra is not None and zebra < 10:
            self.transition(State.STOP_AT_CROSSWALK, now)
        changing = self.state in (State.OVERTAKE_LANE_CHANGE, State.AVOID_CONE_LANE_CHANGE)
        target_lane = 'LEFT' if self.state in (State.OVERTAKE_LANE_CHANGE, State.CRUISE_ADJACENT_LANE) else 'RIGHT'
        original_offset = off
        target = self.cruise * min(1., math.sqrt(radius / 30.))
        if p.get('debug_overlays', {}).get('geometry_predicted'):
            # Lane geometry is being held/predicted, not measured this frame.
            target = min(target, .5 * self.cruise)
        if not changing and lead_limit is not None:
            target = min(target, max(0., .55*(lead_limit-2.6)))
        if self.state == State.FOLLOW_SLOW_VEHICLE:
            # A lead disappearing in fog is not proof that the road became clear.
            target = min(target, max(0., .55 * (lead_limit - 2.6))) if lead_limit is not None else 0.
        if self.state == State.OVERTAKE_LANE_CHANGE and cone is not None:
            # Never close on a static cone while still changing lanes.
            target = min(target, max(0., .35 * (cone - 3.0)))
        if self.state == State.CRUISE_ADJACENT_LANE and cone is not None and cone < 16:
            # Leave enough approach distance to shift laterally after yielding
            # to a vehicle in the destination lane.
            target = min(target, max(0., .35 * (cone - 10.0)))
        if changing:
            if not clearance:
                self.change_blocked_frames += 1
                cone_only = p.get('destination_blocker') == 'cone'
                if p.get('destination_blocked') and not cone_only:
                    # A vehicle confirmed in the destination lane: yield.
                    target = 0.
                elif not p.get('destination_blocked'):
                    # Inconclusive view (e.g. the lane bends out of the image)
                    # is not an obstacle: keep moving, a little slower.
                    target = min(target, .7 * self.cruise)
                    self.change_distance += max(speed, 0) * dt
                elif cone_only:
                    # Committed past half-way: finish into the lane slowly; the
                    # static cone stand-off below keeps a stopping distance.
                    target = min(target, .4 * self.cruise)
                    self.change_distance += max(speed, 0) * dt
                else:
                    self.change_distance += max(speed, 0) * dt
            else:
                self.change_blocked_frames = 0
                self.change_distance += max(speed, 0) * dt
            u = min(1., self.change_distance / 18.)
            # Pure pursuit follows a point 10m ahead. Blend the lane-change
            # reference at that future point, not at the rear axle; otherwise
            # an 18m blend acquires an extra lookahead-length lateral delay.
            # Lead slightly more during overtaking so lateral pull-out starts
            # decisively without hesitating behind the slower vehicle.
            lead_ahead = 12.0 if self.state == State.OVERTAKE_LANE_CHANGE else 10.0
            reference_u=min(1.,(self.change_distance+lead_ahead)/18.)
            blend = reference_u*reference_u*(3-2*reference_u)
            # The perception adapter must retain the source lane while changing;
            # target-lane confirmation is required before leaving this state.
            if p.get('current_lane') != target_lane:
                off += (-1 if target_lane == 'LEFT' else 1) * self.lane_width * blend
            in_target = u == 1 and p.get('current_lane') == target_lane
            self.centered_frames = self.centered_frames + 1 if in_target and abs(p.get('lane_body_offset_m',off)) < .45 else 0
            # Settled for 3 frames, or clearly established in the target lane
            # well past the maneuver: never stay in a lane-change state for
            # long (the crosswalk is only armed in FINAL_APPROACH).
            if self.centered_frames >= 3 or (in_target and self.change_distance >= 30.):
                self.settle_until = self.distance + 20.
                self.transition(State.CRUISE_ADJACENT_LANE if target_lane == 'LEFT' else State.FINAL_APPROACH, now)
        if self.state == State.STOP_AT_CROSSWALK:
            target = min(target, math.sqrt(max(0., 2 * .65 * (zebra - 2)))) if zebra is not None else 0.
            if zebra is not None and zebra <= 2:
                target = 0.
            # Once stopping has begun the commanded speed never increases,
            # e.g. when a vehicle ahead clears the crossing and moves away.
            target = min(target, self.speed)
        if self.settle_until is not None and self.distance < self.settle_until and not changing:
            # Let steering settle after a lane change before full speed.
            target = min(target, .7 * self.cruise)
        max_accel = 1.5 if self.state == State.OVERTAKE_LANE_CHANGE else 1.0
        self.speed += max(-1.8*dt, min(max_accel*dt, target - self.speed))
        if target == 0 and self.speed < .01:
            self.speed = 0.
        curvature=p.get('path_curvature')
        # Freeze curvature only once STOP_AT_CROSSWALK braking has begun (on the
        # straight), keeping closed-loop tracking active through curve exit.
        if self.state == State.STOP_AT_CROSSWALK:
            curvature=self.last_path_curvature
        elif curvature is not None and math.isfinite(curvature):
            self.last_path_curvature=curvature
        if curvature is not None and math.isfinite(curvature):
            yaw=self.speed*(curvature-2*(off-original_offset)/100.)
        else:
            yaw = -self.speed * .18 * off
        cmd = Command(float(self.speed), float(max(-.35, min(.35, yaw))), self.state.value, target_lane)
        if self.state == State.FOLLOW_SLOW_VEHICLE and lead is None:
            cmd.reason = 'lead visibility lost; braking'
        elif lead_remembered:
            cmd.reason = 'lead briefly not visible; holding remembered gap'
        cmd.finished = bool(self.state == State.STOP_AT_CROSSWALK and self.speed == 0 and abs(speed) < .02)
        self.complete = cmd.finished
        return cmd
