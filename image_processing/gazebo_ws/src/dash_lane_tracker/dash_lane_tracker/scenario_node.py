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
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

pipeline_dir = next(p/'python_bridge' for p in Path(__file__).resolve().parents
                    if (p/'python_bridge'/'preprocessing.py').exists())
sys.path.insert(0,str(pipeline_dir))
from preprocessing import BevCalibration, BevPreprocessor
from perception_pipeline import PerceptionPipeline
from fsm_controller import ScenarioController, Command
from hud_logger import MetricsLogger, render_hud
from lane_change_support import destination_polys, destination_assessment


class ScenarioNode(Node):
    def __init__(self):
        super().__init__('oval_scenario_controller')
        self.declare_parameter('calibration_file','')
        self.declare_parameter('show_debug',True)
        self.declare_parameter('closed_course',False)
        self.declare_parameter('cruise_speed_mps',3.2)
        self.declare_parameter('bev_near_m',5.0)
        self.declare_parameter('camera_forward_m',.88)
        self.declare_parameter('camera_hfov_rad',1.5)
        self.declare_parameter('vehicle_half_length_m',2.0)
        self.declare_parameter('metrics_directory','/tmp/dash_metrics')
        calibration_path=self.get_parameter('calibration_file').value
        data=json.loads(Path(calibration_path).read_text())
        cal=BevCalibration(**data)
        self.preprocessor=BevPreprocessor(cal)
        self.perception=PerceptionPipeline(bev_width=cal.bev_size[0],bev_height=cal.bev_size[1],
            lane_width_px=cal.lane_width_px,xm_per_pix=cal.xm_per_pix,ym_per_pix=cal.ym_per_pix,
            camera_hfov_rad=float(self.get_parameter("camera_hfov_rad").value),
            camera_near_m=float(self.get_parameter("bev_near_m").value),
            camera_forward_m=float(self.get_parameter("camera_forward_m").value))
        self.controller=ScenarioController(cruise_speed=float(self.get_parameter("cruise_speed_mps").value),lane_width=cal.lane_width_px*cal.xm_per_pix,
            divider_evidence_offset_m=float(self.get_parameter("bev_near_m").value)+float(self.get_parameter("camera_forward_m").value)+float(self.get_parameter("vehicle_half_length_m").value))
        self.metrics=MetricsLogger()
        self.bridge=CvBridge()
        self.speed=0.
        self.current_lane='RIGHT'
        self.last_image=time.monotonic()
        self.last_stamp=None
        self.clearance=False
        self.clearance_stamp=0.
        self.exported=False
        self.environment_mode=None
        self.environment_revision=-1
        self.reacquire_frames=0
        self.display=None
        self.environment_paused=False
        self.last_visual_state=None
        self.last_visual_command=None
        self.cmd=self.create_publisher(Twist,'/cmd_vel',10)
        self.status=self.create_publisher(String,'/scenario/status',10)
        # Depth 1: always steer on the newest frame. With a deeper queue a slow
        # (GUI) loop works through a backlog and steers on stale images.
        newest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT,history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image,'/camera/image',self.image,newest)
        self.create_subscription(Odometry,'/vehicle/odometry',self.odom,10)
        self.create_subscription(Bool,'/safety/clearance_ok',self.on_clearance,10)
        self.create_subscription(String,'/scenario/current_lane',self.on_lane,10)
        self.create_subscription(String,'/environment/state',self.on_environment_state,10)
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

    def on_environment_state(self, msg):
        try:
            revision=int(msg.data)
            mode=revision & 3
        except ValueError:
            return
        if mode > 2 or revision < self.environment_revision:
            return
        self.environment_revision=revision
        if mode == self.environment_mode:
            return
        previous=self.environment_mode
        self.environment_mode=mode
        if previous is not None:
            # Keep spatial travel history, lane identity and geometry; relock
            # visual permission until fresh observations arrive,
            # brake and acquire fresh frames under the changed illumination.
            self.perception.lane_perception.divider_clf.reset()
            self.controller.dashed_frames=0
            # Ease off (not a stop) while fresh frames under the new lighting
            # are acquired; the physics is paused during the change anyway.
            self.controller.speed*=0.7
            self.reacquire_frames=4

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
                # Control geometry comes from perception's metric road model:
                # ego-lane centre at the 10 m pure-pursuit point and at base_link.
                lookahead=10.0
                debug=state['debug_overlays']
                lateral=debug.get('lookahead_lateral_m')
                state['lane_body_offset_m']=debug.get('lane_body_offset_m')
                if lateral is not None:
                    state['path_curvature']=-2*lateral/(lookahead*lookahead+lateral*lateral)
                if state['lane_body_offset_m'] is None:
                    state.pop('lane_body_offset_m')
            permission=self.clearance and start-self.clearance_stamp<.5
            if self.get_parameter('closed_course').value and state['left_poly'] is not None and state['right_poly'] is not None:
                cal=self.preprocessor.calibration
                mode=self.controller.state.value
                destination='LEFT' if mode in ('FOLLOW_SLOW_VEHICLE','OVERTAKE_LANE_CHANGE') else 'RIGHT'
                dl,dr=destination_polys(state['left_poly'],state['right_poly'],self.current_lane,destination,
                    cal.lane_width_px,road_lines=state['debug_overlays'].get('road_line_polys'))
                assessment=destination_assessment(processed['bev_enhanced'],processed['valid_mask'],dl,dr,
                    self.perception.obstacle_perception,color_frame=processed['bev_raw'],camera_frame=frame,
                    vehicle_exclude=self.perception.vehicle_exclusion(),paint=self.perception.last_paint)
                permission,blocked=assessment['clear'],assessment['blocked']
                state['destination_blocked']=blocked
                state['destination_blocker']=assessment['blocker']
                state['destination_lane']=destination
                changing=mode in ('OVERTAKE_LANE_CHANGE','AVOID_CONE_LANE_CHANGE')
                divider=state['left_poly'] if destination=='LEFT' else state['right_poly']
                x=divider[0]*(cal.bev_size[1]-1)**2+divider[1]*(cal.bev_size[1]-1)+divider[2]
                crossed=x>=cal.bev_size[0]/2 if destination=='LEFT' else x<=cal.bev_size[0]/2
                if changing and destination!=self.current_lane and self.controller.change_distance>3.0 and crossed:
                    # The road model is lane-agnostic: transferring identity
                    # only re-selects the ego boundaries, with no tracker reset.
                    self.perception.set_current_lane(destination)
                    self.current_lane=destination
            command=self.controller.update(state,self.speed,dt,start,start,permission)
            if self.reacquire_frames:
                # Keep driving on the fresh frames, capped at 60 % cruise for
                # the four frames after a lighting change (no stop).
                self.reacquire_frames-=1
                cap=.6*self.controller.cruise
                if command.speed_mps>cap:
                    command.speed_mps=self.controller.speed=cap
                command.reason=command.reason or 'reacquiring after weather change'
            velocity=Twist()
            velocity.linear.x=command.speed_mps
            velocity.angular.z=command.yaw_rate
            self.cmd.publish(velocity)
            latency=(time.monotonic()-start)*1000
            if state['left_poly'] is not None and state['right_poly'] is not None:
                self.metrics.record(state['lane_center_offset_m'],latency)
            self.status.publish(String(data=json.dumps({'state':command.state,'reason':command.reason,
                'finished':command.finished, 'environment_mode':self.environment_mode,
                'reacquire_frames':self.reacquire_frames, 'lead_vehicle_detected':state['lead_vehicle_detected'],
                'lead_vehicle_dist_m':state['lead_vehicle_dist_m'], 'cone_detected':state['cone_detected'],
                'cone_dist_m':state['cone_dist_m'], 'divider_metrics':state['debug_overlays']['divider_metrics'],
                'command_speed_mps':command.speed_mps, 'destination_blocked':bool(state.get('destination_blocked',False)), 'destination_blocker':state.get('destination_blocker'), 'tape_legal':bool(self.controller.tape_legal()) if self.controller.tape_used else None, 'road_model':state['debug_overlays']['divider_metrics'].get('road_model'), 'crosswalk_detected':state['crosswalk_detected'],
                'crosswalk_dist_m':state['crosswalk_dist_m'], 'path_curvature':state.get('path_curvature'), 'divider_type':state['divider_type'], 'offset_m':state['lane_center_offset_m'], 'lane_body_offset_m':state.get('lane_body_offset_m'), 'left_poly':state['left_poly'], 'right_poly':state['right_poly'], 'tracking':state['debug_overlays']['tracking_mode']})))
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
