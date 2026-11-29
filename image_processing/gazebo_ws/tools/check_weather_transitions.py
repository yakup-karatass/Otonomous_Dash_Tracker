#!/usr/bin/env python3
"""Live test: pause-first weather, fixed pose/time, real RGB changes and resume."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/dash_lane_tracker'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python_bridge'))
from dash_lane_tracker.environment_gui import gz_request,environment_status
from preprocessing import BevCalibration,BevPreprocessor
from perception_pipeline import PerceptionPipeline


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='/tmp/weather-check')
    parser.add_argument('--check-world-reset',action='store_true',help='Also issue an explicit Gazebo world reset at the end')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    rclpy.init(args=[]);node=rclpy.create_node('weather_transition_check')
    frame=None;state=None;bridge=CvBridge();frames=0
    def image(msg):
        nonlocal frame,frames
        frame=bridge.imgmsg_to_cv2(msg,'bgr8');frames+=1
    def status(msg):
        nonlocal state
        state=json.loads(msg.data)
    node.create_subscription(Image,'/camera/image',image,qos_profile_sensor_data)
    node.create_subscription(String,'/scenario/status',status,10)
    def spin(seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.05)
    deadline=time.monotonic()+30
    while (frame is None or state is None or state['state']=='START_LAUNCH') and time.monotonic()<deadline:spin(.1)
    assert frame is not None and state is not None,'No camera/controller data'
    # Establish a baseline on exactly the same frozen pose as all following modes.
    assert 'true' in gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: "day"')
    spin(1)
    anchor=environment_status();assert anchor['paused']
    initial_state=state['state'];results={};pictures={}
    calibration_path=Path(__file__).resolve().parents[1]/'src/dash_lane_tracker/config/closed_course_wide.json'
    pre=BevPreprocessor(BevCalibration(**json.loads(calibration_path.read_text())))
    for request,expected,label in [('day',0,'day'),('fog',1,'fog'),('night',2,'night'),('night',0,'night_toggle_day'),('fog',1,'fog_again'),('fog',0,'fog_toggle_day')]:
        reply=gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: '+json.dumps(request))
        assert 'data: true' in reply,reply
        spin(.15)
        observed=environment_status()
        assert observed['mode']==expected and observed['paused'],observed
        assert observed['sim_time_ns']==anchor['sim_time_ns'],observed
        np.testing.assert_allclose(observed['position'],anchor['position'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(observed['rotation'],anchor['rotation'],atol=1e-8,rtol=0)
        results[label]=dict(status=observed)
    assert state['state']==initial_state,'Paused mode transition changed FSM state'
    # Capture native sensor images after each resume. Physics remains paused
    # during the mode application itself; no fake sensor timestamps are used.
    for request,expected,label in [('day',0,'day'),('fog',1,'fog'),('night',2,'night'),('day',0,'restored_day')]:
        reply=gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: '+json.dumps(request))
        assert 'data: true' in reply
        assert environment_status()['mode']==expected
        before=frames
        gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: false')
        limit=time.monotonic()+5
        while frames<before+4 and time.monotonic()<limit:spin(.05)
        assert frames>=before+4, 'Camera did not resume'
        gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: true')
        pictures[label]=frame.copy();cv2.imwrite(str(output/(label+'.png')),frame)
        processed=pre.process(frame)
        cal=pre.calibration
        perception=PerceptionPipeline(bev_width=cal.bev_size[0],bev_height=cal.bev_size[1],lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix)
        measured=perception.process(processed,valid_mask=processed['valid_mask'])
        assert measured['left_poly'] is not None and measured['right_poly'] is not None, label+' lane loss'
        results[label+'_camera']=dict(mean_rgb=float(frame.mean()),lane_tracking=measured['debug_overlays']['tracking_mode'])
    day=pictures['day'].astype(float)
    assert np.abs(pictures['fog'].astype(float)-day).mean()>5,'Fog not visible in camera'
    assert pictures['night'].mean()<day.mean()*.8,'Night did not darken camera scene'
    assert abs(float(pictures['restored_day'].mean())-float(day.mean()))<10,'Day lighting did not restore'
    assert 'true' in gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: false')
    spin(2)
    resumed=environment_status()
    assert resumed['sim_time_ns']>anchor['sim_time_ns'] and not resumed['paused']
    assert state['state']!='START_LAUNCH','Resume reset FSM'
    results['resumed']=resumed
    if args.check_world_reset:
        assert 'data: true' in gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: "night"')
        assert environment_status()['mode']==2
        assert 'data: true' in gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: true reset: {all: true}')
        deadline=time.monotonic()+8
        reset=environment_status()
        while (reset['mode']!=0 or reset['sim_time_ns']>=resumed['sim_time_ns']) and time.monotonic()<deadline:
            spin(.1);reset=environment_status()
        assert reset['mode']==0,reset
        assert abs(reset['position'][0]+38)<.01 and abs(reset['position'][1]+26)<.01,reset
        results['explicit_world_reset']=reset
    (output/'results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2));node.destroy_node();rclpy.try_shutdown()


if __name__=='__main__':main()
