import rclpy,cv2,json,time,subprocess,sys
from pathlib import Path
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from dash_lane_tracker.environment_gui import gz_request
sys.path.insert(0,'/workspace/image_processing/python_bridge')
from preprocessing import BevCalibration,BevPreprocessor
from perception_pipeline import PerceptionPipeline
out=Path('/workspace/reports/mehmet_merge_20261130/finish_fixture');out.mkdir(exist_ok=True)
rclpy.init();n=rclpy.create_node('finish_fixture');frame=None;count=0
def receive(m):
 global frame,count
 frame=CvBridge().imgmsg_to_cv2(m,'bgr8');count+=1
n.create_subscription(Image,'/camera/image',receive,qos_profile_sensor_data)
cal=BevCalibration(**json.loads(Path('/workspace/image_processing/gazebo_ws/src/dash_lane_tracker/config/closed_course_wide.json').read_text()));pre=BevPreprocessor(cal);report={}
for mode in ('day','night'):
 print(gz_request('/environment/set_mode','gz.msgs.StringMsg','gz.msgs.Boolean','data: '+json.dumps(mode)))
 subprocess.run(['gz','service','-s','/world/oval_course/set_pose','--reqtype','gz.msgs.Pose','--reptype','gz.msgs.Boolean','--timeout','5000','--req','name: "dashbot" position {x: -52 y: -26 z: 0.04} orientation {w: 1}'],check=True)
 before=count;gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: false');deadline=time.monotonic()+10
 while count<before+5 and time.monotonic()<deadline:rclpy.spin_once(n,timeout_sec=.1)
 gz_request('/world/oval_course/control','gz.msgs.WorldControl','gz.msgs.Boolean','pause: true')
 cv2.imwrite(str(out/(mode+'.png')),frame);processed=pre.process(frame);cv2.imwrite(str(out/(mode+'_bev.png')),processed['bev_enhanced'])
 p=PerceptionPipeline(bev_width=640,bev_height=360,lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix);s=p.process(processed,valid_mask=processed['valid_mask']);s.pop('debug_overlays');report[mode]=s
 print(mode,s)
(out/'results.json').write_text(json.dumps(report,indent=2));n.destroy_node();rclpy.shutdown()
