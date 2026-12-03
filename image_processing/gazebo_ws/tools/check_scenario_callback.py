import json, os, sys
# A callback smoke test must never publish commands/status into a live scenario.
os.environ["ROS_DOMAIN_ID"] = "79"
from pathlib import Path
import numpy as np
import rclpy
from sensor_msgs.msg import Image
from dash_lane_tracker.scenario_node import ScenarioNode
path=Path('/tmp/scenario-calibration.json')
points=[[0,0],[639,0],[639,359],[0,359]]
path.write_text(json.dumps(dict(image_size=[640,360],bev_size=[640,360],camera_points=points,bev_points=points,xm_per_pix=.0125,ym_per_pix=.06,lane_width_px=320)))
rclpy.init(args=['--ros-args','-p','calibration_file:='+str(path),'-p','show_debug:=false'])
node=ScenarioNode()
assert node.controller.divider_evidence_offset_m==7.88
frame=np.full((360,640,3),65,np.uint8)
frame[:,475:485]=240
for y in range(0,360,96): frame[y:y+44,155:165]=240
for i in range(10):
    msg=node.bridge.cv2_to_imgmsg(frame,'bgr8')
    msg.header.stamp.sec=1
    msg.header.stamp.nanosec=i*50000000
    node.image(msg)
assert node.controller.speed>0, 'controller did not command forward motion'
from fsm_controller import State
node.controller.state=State.FINAL_APPROACH
saved_speed=node.controller.speed
node.image(msg)
assert node.controller.state==State.FINAL_APPROACH, 'duplicate paused frame reset FSM'
assert node.controller.speed==saved_speed, 'duplicate paused frame advanced control'
from std_msgs.msg import String
node.on_environment_state(String(data='4'))
node.controller.dashed_frames=20
node.controller.dashed_distance=20
saved_distance=node.controller.distance
saved_lane=node.current_lane
saved_left=node.perception.lane_perception.prev_left.copy()
node.on_environment_state(String(data='10'))
assert node.controller.state==State.FINAL_APPROACH
assert node.current_lane==saved_lane and node.controller.distance==saved_distance
np.testing.assert_array_equal(node.perception.lane_perception.prev_left,saved_left)
assert node.reacquire_frames==4 and node.controller.speed<=saved_speed, "weather change must ease off, never accelerate"
assert node.controller.dashed_frames==0 and node.controller.dashed_distance==20
node.on_environment_state(String(data='4'))
assert node.environment_mode==2, 'old weather heartbeat overwrote new mode'
print('Weather braking/reacquisition preserves FSM, lane and geometry')
print('ROS callback and duplicate-timestamp state preservation passed, speed',node.controller.speed)
node.destroy_node()
rclpy.shutdown()
