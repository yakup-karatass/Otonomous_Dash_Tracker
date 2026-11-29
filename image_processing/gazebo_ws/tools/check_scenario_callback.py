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
print('ROS callback and duplicate-timestamp state preservation passed, speed',node.controller.speed)
node.destroy_node()
rclpy.shutdown()
