"""ROS adapter for Track A preprocessing/controller and Track B perception.

Calibration JSON must describe the actual camera; no calibration is guessed.
Lane identity and clearance are external inputs during integration.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

pipeline_dir = next(p/'python_bridge' for p in Path(__file__).resolve().parents
                    if (p/'python_bridge'/'preprocessing.py').exists())
sys.path.insert(0,str(pipeline_dir))
from preprocessing import BevCalibration, BevPreprocessor
from perception_pipeline import PerceptionPipeline
from fsm_controller import ScenarioController
from hud_logger import MetricsLogger, render_hud
from lane_change_support import destination_polys, visible_destination_clear


class ScenarioNode(Node):
    def __init__(self):
        super().__init__('oval_scenario_controller')
        self.declare_parameter('calibration_file','')
        self.declare_parameter('show_debug',True)
        self.declare_parameter('closed_course',False)
        self.declare_parameter('cruise_speed_mps',3.2)
        self.declare_parameter('bev_near_m',5.0)
        self.declare_parameter('camera_forward_m',.88)
        self.declare_parameter('metrics_directory','/tmp/dash_metrics')
        calibration_path=self.get_parameter('calibration_file').value
        data=json.loads(Path(calibration_path).read_text())
        cal=BevCalibration(**data)
        self.preprocessor=BevPreprocessor(cal)
        self.perception=PerceptionPipeline(bev_width=cal.bev_size[0],bev_height=cal.bev_size[1],
            lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix)
        self.controller=ScenarioController(cruise_speed=float(self.get_parameter("cruise_speed_mps").value),lane_width=cal.lane_width_px*cal.xm_per_pix)
        self.metrics=MetricsLogger()
        self.bridge=CvBridge()
        self.speed=0.
        self.current_lane='RIGHT'
        self.last_image=time.monotonic()
        self.last_stamp=None
        self.clearance=False
        self.clearance_stamp=0.
        self.exported=False
        self.display=None
        self.environment_paused=False
        self.last_visual_state=None
        self.last_visual_command=None
        self.cmd=self.create_publisher(Twist,'/cmd_vel',10)
        self.status=self.create_publisher(String,'/scenario/status',10)
        self.create_subscription(Image,'/camera/image',self.image,qos_profile_sensor_data)
        self.create_subscription(Odometry,'/vehicle/odometry',self.odom,10)
        self.create_subscription(Bool,'/safety/clearance_ok',self.on_clearance,10)
        self.create_subscription(String,'/scenario/current_lane',self.on_lane,10)
        self.create_timer(.1,self.watchdog)

    def finish(self):
        self.cmd.publish(Twist())
        if self.display is not None:
            from PyQt5.QtWidgets import QApplication
            QApplication.instance().quit()
        else:
            raise SystemExit(0)

    def odom(self,msg):
        self.speed=msg.twist.twist.linear.x

    def on_clearance(self,msg):
        self.clearance=msg.data
        self.clearance_stamp=time.monotonic()

    def on_lane(self,msg):
        if msg.data in ('LEFT','RIGHT'):
            self.current_lane=msg.data

    def watchdog(self):
        if time.monotonic()-self.last_image>1.5:
            self.cmd.publish(Twist())

    def image(self,msg):
        start=time.monotonic()
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        dt=stamp-self.last_stamp if self.last_stamp is not None else .05
        self.last_image=start
        # A paused renderer can publish the same timestamp to preview weather.
        # Repaint without advancing filters/FSM or resetting lane-change state.
        if dt==0:
            if self.display is not None and self.last_visual_state is not None:
                try:
                    frame=self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
                    processed=self.preprocessor.process(frame)
                    self.display.set_frame(render_hud(frame,processed,self.last_visual_state,self.last_visual_command,self.preprocessor.M_inv,self.speed,0))
                except Exception as exc:
                    self.get_logger().error(f'Paused preview failed: {exc}')
            return
        self.last_stamp=stamp
        if dt<0:
            self.controller.reset()
            self.perception.reset()
            self.current_lane='RIGHT'
            self.clearance=False
            self.clearance_stamp=0.
            self.cmd.publish(Twist())
            return
        dt=min(dt,.5)
        try:
            frame=self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
            processed=self.preprocessor.process(frame)
            state=self.perception.process(processed,valid_mask=processed['valid_mask'],current_lane=self.current_lane)
            if state['left_poly'] is not None and state['right_poly'] is not None:
                cal=self.preprocessor.calibration
                lookahead=10.0
                near=float(self.get_parameter('bev_near_m').value)+float(self.get_parameter('camera_forward_m').value)
                y=cal.bev_size[1]-1-(lookahead-near)/cal.ym_per_pix
                y=max(0,min(cal.bev_size[1]-1,y))
                left,right=state['left_poly'],state['right_poly']
                center=((left[0]+right[0])*y*y+(left[1]+right[1])*y+left[2]+right[2])/2
                lateral=(center-cal.bev_size[0]/2)*cal.xm_per_pix
                state['path_curvature']=-2*lateral/(lookahead*lookahead+lateral*lateral)
            permission=self.clearance and start-self.clearance_stamp<.5
            if self.get_parameter('closed_course').value and state['left_poly'] is not None and state['right_poly'] is not None:
                mode=self.controller.state.value
                destination='LEFT' if mode in ('FOLLOW_SLOW_VEHICLE','OVERTAKE_LANE_CHANGE') else 'RIGHT'
                dl,dr=destination_polys(state['left_poly'],state['right_poly'],self.current_lane,destination,cal.lane_width_px)
                permission=visible_destination_clear(processed['bev_enhanced'],processed['valid_mask'],dl,dr,self.perception.obstacle_perception)
                changing=mode in ('OVERTAKE_LANE_CHANGE','AVOID_CONE_LANE_CHANGE')
                divider=state['left_poly'] if destination=='LEFT' else state['right_poly']
                x=divider[0]*(cal.bev_size[1]-1)**2+divider[1]*(cal.bev_size[1]-1)+divider[2]
                crossed=x>=cal.bev_size[0]/2 if destination=='LEFT' else x<=cal.bev_size[0]/2
                if changing and destination!=self.current_lane and self.controller.change_distance>3.0 and crossed:
                    tracker=self.perception.lane_perception
                    tracker.reset()
                    tracker.set_current_lane(destination)
                    tracker.prev_left=tracker.kf_left.update(dl)
                    tracker.prev_right=tracker.kf_right.update(dr)
                    self.current_lane=destination
            command=self.controller.update(state,self.speed,dt,start,start,permission)
            velocity=Twist()
            velocity.linear.x=command.speed_mps
            velocity.angular.z=command.yaw_rate
            self.cmd.publish(velocity)
            latency=(time.monotonic()-start)*1000
            if state['left_poly'] is not None and state['right_poly'] is not None:
                self.metrics.record(state['lane_center_offset_m'],latency)
            self.status.publish(String(data=json.dumps({'state':command.state,'reason':command.reason,
                'finished':command.finished, 'crosswalk_detected':state['crosswalk_detected'],
                'crosswalk_dist_m':state['crosswalk_dist_m'], 'path_curvature':state.get('path_curvature'), 'divider_type':state['divider_type'], 'offset_m':state['lane_center_offset_m'], 'left_poly':state['left_poly'], 'right_poly':state['right_poly'], 'tracking':state['debug_overlays']['tracking_mode']})))
            if self.get_parameter('show_debug').value:
                hud=render_hud(frame,processed,state,command,self.preprocessor.M_inv,self.speed,1/dt)
                self.last_visual_state=state
                self.last_visual_command=command
                if self.display is not None:
                    self.display.set_frame(hud)
            if command.finished and not self.exported:
                self.metrics.export(self.get_parameter('metrics_directory').value,self.controller.transitions)
                self.exported=True
                self.create_timer(.5, self.finish)
        except Exception as exc:
            self.cmd.publish(Twist())
            self.get_logger().error(str(exc))


def main():
    rclpy.init()
    node=ScenarioNode()
    try:
        if node.get_parameter('show_debug').value:
            from PyQt5 import QtWidgets,QtCore
            from .environment_gui import ScenarioWindow
            application=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
            node.display=ScenarioWindow(node)
            timer=QtCore.QTimer()
            def spin_ros():
                try:
                    rclpy.spin_once(node,timeout_sec=0)
                except (KeyboardInterrupt,ExternalShutdownException):
                    timer.stop()
                    application.quit()
            timer.timeout.connect(spin_ros)
            timer.start(10)
            application.exec_()
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.display is not None:
            node.display.shutdown()
        if rclpy.ok():
            node.cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
