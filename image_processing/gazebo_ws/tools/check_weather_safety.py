#!/usr/bin/env python3
"""Live early-weather scenario: following safety, lawful pass, cones and finish."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/dash_lane_tracker'))
from dash_lane_tracker.environment_gui import environment_status, gz_request


def course_position(position):
    x, y, _ = position
    if x > 40:
        return 80 + (math.atan2(y, x-40) + math.pi/2)*24
    if x < -40:
        angle = math.atan2(y, x+40)
        if angle < 0:
            angle += 2*math.pi
        return 160 + math.pi*24 + (angle-math.pi/2)*24
    return x+40 if y < 0 else 120+math.pi*24-x


def vehicle_footprints_separated(world):
    """SAT on conservative 4m x 2.1m footprints (including ego wheels)."""
    x,y,_=world['position']
    lx,ly,_=world['lead_position']
    lead_yaw=world.get('lead_yaw')
    if lead_yaw is None:  # Replay older recorded oval fixtures.
        lead_yaw=(math.atan2(ly,lx-40)+math.pi/2 if lx>40 else
                  math.atan2(ly,lx+40)+math.pi/2 if lx < -40 else
                  0 if ly<0 else math.pi)
    def axes(yaw):
        return ((math.cos(yaw),math.sin(yaw)),(-math.sin(yaw),math.cos(yaw)))
    a=axes(world['rotation'][2]);b=axes(lead_yaw)
    def corners(cx,cy,basis):
        return [(cx+i*2*basis[0][0]+j*1.05*basis[1][0],
                 cy+i*2*basis[0][1]+j*1.05*basis[1][1])
                for i in (-1,1) for j in (-1,1)]
    first=corners(x,y,a);second=corners(lx,ly,b)
    for axis in (*a,*b):
        p=[px*axis[0]+py*axis[1] for px,py in first]
        q=[px*axis[0]+py*axis[1] for px,py in second]
        if max(p)<min(q) or max(q)<min(p):
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--late-weather',choices=('night','fog'),default='night')
    parser.add_argument('--timeout', type=float, default=1200)
    parser.add_argument('--initial-weather', choices=('day', 'night', 'fog'), default=None,
                        help='set this weather at launch and keep it for the whole mission '
                             '(disables the scheduled Night/Foggy/Night changes)')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rclpy.init(args=[])
    node = rclpy.create_node('weather_following_safety_check')
    state = None
    frame = None
    trace = []
    samples = []
    changes = []
    phase = 0
    phase_time = 0
    minimum_center_distance = float('inf')
    minimum_straight_bumper_gap = float('inf')
    max_straight_lane_error = 0
    completed = False
    error = None

    def status(msg):
        nonlocal state
        new = json.loads(msg.data)
        if state is None or new['state'] != state['state'] or new.get('finished'):
            trace.append(new)
            print(new['state'], new.get('reason', ''), flush=True)
        state = new

    def camera(msg):
        nonlocal frame
        frame = CvBridge().imgmsg_to_cv2(msg, 'bgr8')

    node.create_subscription(String, '/scenario/status', status, 10)
    node.create_subscription(Image, '/camera/image', camera, qos_profile_sensor_data)

    def spin(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.03)

    def change(mode):
        previous = state['state']
        reply = gz_request('/environment/set_mode', 'gz.msgs.StringMsg',
                           'gz.msgs.Boolean', 'data: '+json.dumps(mode))
        assert 'data: true' in reply, reply
        anchor = environment_status()
        spin(.6)
        held = environment_status()
        assert held['paused'] and held['position'] == anchor['position']
        assert held['sim_time_ns'] == anchor['sim_time_ns']
        assert state['state'] == previous, 'Weather reset maneuver state'
        expected = {'day': 0, 'fog': 1, 'night': 2}[mode]
        assert held['mode'] == expected, held
        changes.append(dict(mode=mode, world=held, controller=state))
        print('Weather:', mode, 'course:', course_position(held['position']), flush=True)
        gz_request('/world/oval_course/control', 'gz.msgs.WorldControl',
                   'gz.msgs.Boolean', 'pause: false')
        deadline=time.monotonic()+8
        while state.get('environment_mode')!=expected and time.monotonic()<deadline:
            spin(.05)
        assert state.get('environment_mode')==expected, state
        return held['sim_time_ns']

    try:
        deadline = time.monotonic() + args.timeout
        captured = set()
        while time.monotonic() < deadline:
            spin(.15)
            if state is None:
                continue
            if state.get('finished'):
                completed = True
                break
            world = environment_status()
            samples.append(dict(world=world, perception=state))
            x, y, _ = world['position']
            s = course_position(world['position'])
            deviation = (abs(math.hypot(abs(x)-40, y)-24) if abs(x)>40
                         else min(abs(y-24), abs(y+24)))
            assert deviation < 4.0, 'Road departure: '+str(world)
            lead = world['lead_position']
            separation = math.hypot(lead[0]-x, lead[1]-y)
            minimum_center_distance = min(minimum_center_distance, separation)
            assert vehicle_footprints_separated(world), 'Vehicle footprints overlap: '+str(world)
            if -35 < x < 35 and y < -20 and abs(lead[1]-y) < 1.6 and lead[0] > x:
                gap = lead[0]-x-4.0
                minimum_straight_bumper_gap = min(minimum_straight_bumper_gap, gap)
                assert gap > .3, 'Rear-end clearance violated: '+str(world)
                if state['state'] in ('FOLLOW_SLOW_VEHICLE', 'LANE_KEEP_SOLID'):
                    max_straight_lane_error = max(max_straight_lane_error, abs(y+26))
                    assert abs(y+26) < .8, 'Straight-lane tracking degraded'
            if state['state'] == 'OVERTAKE_LANE_CHANGE':
                assert s >= 90.1, 'Overtaking on solid divider: '+str(world)
            cone_distance = math.hypot(x-25.398223686155035, y-22)
            yaw=world['rotation'][2]
            dx,dy=25.398223686155035-x,22-y
            forward=math.cos(yaw)*dx+math.sin(yaw)*dy
            sideways=-math.sin(yaw)*dx+math.cos(yaw)*dy
            cone_clearance=math.hypot(max(abs(forward)-2,0),max(abs(sideways)-1.05,0))-.3
            assert cone_clearance > 0, 'Vehicle footprint intersects cone: '+str(world)
            assert not (state.get('cone_detected') and cone_distance > 35), 'False distant cone'
            if args.initial_weather and phase == 0:
                if args.initial_weather != 'day':
                    phase_time = change(args.initial_weather)
                phase = 3
            elif phase == 0 and state['state'] == 'FOLLOW_SLOW_VEHICLE':
                assert s < 75, 'Start checker early in the solid-road following section'
                phase_time = change('night')
                phase = 1
            elif phase == 1 and world['sim_time_ns']-phase_time > 6e9:
                assert state['state'] == 'FOLLOW_SLOW_VEHICLE', state
                phase_time = change('fog')
                phase = 2
            elif phase == 2 and state['state'] == 'CRUISE_ADJACENT_LANE':
                phase_time = (change('night') if args.late_weather=='night'
                              else world['sim_time_ns'])
                phase = 3
            if phase and phase not in captured and world['sim_time_ns']-phase_time > 2e9 and frame is not None:
                cv2.imwrite(str(output/('phase_'+str(phase)+'.png')), frame)
                captured.add(phase)
        assert completed, 'Full scenario did not finish'
        assert phase == 3, 'Early Night, Foggy follow, and late Night phases required'
        assert any(s['state'] == 'AVOID_CONE_LANE_CHANGE' for s in trace), 'Real cone was not avoided'
    except Exception as exc:
        error = str(exc)
        if frame is not None:
            cv2.imwrite(str(output/'failure.png'), frame)
        try:
            gz_request('/world/oval_course/control', 'gz.msgs.WorldControl', 'gz.msgs.Boolean', 'pause: true')
        except Exception:
            pass
        raise
    finally:
        result = dict(completed=completed, error=error, changes=changes, trace=trace,
                      minimum_vehicle_center_distance_m=minimum_center_distance,
                      minimum_straight_bumper_gap_m=minimum_straight_bumper_gap,
                      max_straight_lane_error_m=max_straight_lane_error, samples=samples)
        (output/'results.json').write_text(json.dumps(result, indent=2))
        print('Completed:', completed, 'error:', error, flush=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
