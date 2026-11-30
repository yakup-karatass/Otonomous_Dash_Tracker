#!/usr/bin/env python3
"""Watch an actual run: fog after cone avoidance, night on the final curve."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

import rclpy
from std_msgs.msg import String
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/dash_lane_tracker'))
from dash_lane_tracker.environment_gui import gz_request,environment_status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='/tmp/weather-scenario.json')
    parser.add_argument('--timeout',type=float,default=1800,help='Wall seconds; software rendering can run far below real time')
    parser.add_argument('--capture-approach',action='store_true',help='Save native frames and world poses on the final curve for diagnosis')
    args=parser.parse_args();Path(args.output).parent.mkdir(parents=True,exist_ok=True);rclpy.init(args=[])
    node=rclpy.create_node('weather_scenario_verification');state=None;trace=[]
    def status(msg):
        nonlocal state
        value=json.loads(msg.data)
        if state is None or state['state']!=value['state'] or value.get('finished'):
            trace.append(dict(wall_time=time.monotonic(),**value));print(value['state'],value['reason'],flush=True)
        state=value
    node.create_subscription(String,'/scenario/status',status,10)
    frame=None
    def camera(msg):
        nonlocal frame
        frame=CvBridge().imgmsg_to_cv2(msg,'bgr8')
    if args.capture_approach:
        node.create_subscription(Image,'/camera/image',camera,qos_profile_sensor_data)
    trajectory=[];last_capture=0
    def spin(seconds):
        until=time.monotonic()+seconds
        while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.05)
    changes=[];fog=False;night=False;deadline=time.monotonic()+args.timeout;last_position=None;last_progress=time.monotonic()
    def change(mode):
        previous=state['state']
        reply=gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: '+json.dumps(mode))
        assert 'data: true' in reply,reply
        anchor=environment_status();assert anchor['paused']
        spin(1)
        held=environment_status()
        assert held['position']==anchor['position'] and held['rotation']==anchor['rotation']
        assert held['sim_time_ns']==anchor['sim_time_ns']
        assert state['state']==previous,'Weather reset the FSM'
        changes.append(dict(mode=mode,state=previous,paused_status=held))
        assert 'data: true' in gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: false')
    while time.monotonic()<deadline:
        spin(.3)
        if state and state.get('finished'):
            break
        position=environment_status()
        x, y, _ = position['position']
        deviation = (abs(math.hypot(abs(x)-40, y)-24) if abs(x)>40
                     else min(abs(y-24),abs(y+24)))
        if state and state['state']=='FINAL_APPROACH':
            trajectory.append(dict(world=position,perception=state))
            if args.capture_approach and frame is not None and x < -40 and y < 10 and position['sim_time_ns']-last_capture > 1000000000:
                folder=Path(args.output).parent/'approach';folder.mkdir(exist_ok=True)
                cv2.imwrite(str(folder/(str(position['sim_time_ns'])+'.png')),frame)
                last_capture=position['sim_time_ns']
        if deviation >= 4.3:
            gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: true')
            Path(args.output).write_text(json.dumps(dict(completed=False,failure='road departure',trajectory=trajectory),indent=2))
            raise AssertionError('Vehicle departed the oval road: '+str(position))
        if last_position is None or sum((a-b)**2 for a,b in zip(position['position'],last_position))>.01:
            last_position=position['position'];last_progress=time.monotonic()
        if time.monotonic()-last_progress>45:
            raise AssertionError('Vehicle stopped progressing: '+str(state))
        if state and state['state']=='FINAL_APPROACH' and not fog:
            change('fog');fog=True
        if fog and not night and state['state']=='FINAL_APPROACH' and position['position'][0]<-58 and position['position'][1]<8:
            change('night');night=True
    assert state and state.get('finished'),'Scenario did not complete'
    assert fog and night,'Weather phases did not both execute'
    result=dict(completed=True,changes=changes,state_trace=trace,final_approach_trajectory=trajectory)
    Path(args.output).write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(completed=True,weather_changes=len(changes),output=args.output)));node.destroy_node();rclpy.try_shutdown()


if __name__=='__main__':main()
