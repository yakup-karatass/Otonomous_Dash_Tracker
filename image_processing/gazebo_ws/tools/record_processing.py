#!/usr/bin/env python3
"""Record the real ROS camera and inverse-BEV HUD without commanding the car."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'python_bridge'))
from preprocessing import BevCalibration,BevPreprocessor
from hud_logger import render_hud
from fsm_controller import Command
from lane_perception import LaneCalibration,compute_geometry


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--calibration',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--frames',type=int,default=800)
    args=ap.parse_args()
    cv2.setNumThreads(2)
    pre=BevPreprocessor(BevCalibration(**json.loads(Path(args.calibration).read_text())))
    destination=Path(args.output);destination.parent.mkdir(parents=True,exist_ok=True)
    video=cv2.VideoWriter(str(destination),cv2.VideoWriter_fourcc(*'mp4v'),20,(960,540))
    if not video.isOpened():raise RuntimeError('Video writer unavailable')
    rclpy.init(args=[]);node=rclpy.create_node('processing_recorder')
    state={};speed=0.;count=0;started=time.monotonic();bridge=CvBridge()
    def status(msg):
        nonlocal state
        state=json.loads(msg.data)
    def odom(msg):
        nonlocal speed
        speed=msg.twist.twist.linear.x
    def image(msg):
        nonlocal count
        raw=bridge.imgmsg_to_cv2(msg,'bgr8')
        processed=pre.process(raw)
        command=Command(state=state.get('state','START_LAUNCH'))
        perception=dict(state)
        perception['lane_center_offset_m']=state.get('offset_m',0)
        if state.get('left_poly') is not None and state.get('right_poly') is not None:
            cal=pre.calibration
            geometry=LaneCalibration(cal.bev_size[0],cal.bev_size[1],cal.lane_width_px,cal.xm_per_pix,cal.ym_per_pix)
            _,perception['curvature_radius_m']=compute_geometry(state['left_poly'],state['right_poly'],geometry)
        frame=render_hud(raw,processed,perception,command,pre.M_inv,speed,
                         count/max(.001,time.monotonic()-started))
        video.write(frame);count+=1
    node.create_subscription(String,'/scenario/status',status,10)
    node.create_subscription(Odometry,'/vehicle/odometry',odom,10)
    node.create_subscription(Image,'/camera/image',image,qos_profile_sensor_data)
    try:
        while count<args.frames and time.monotonic()-started<120:
            rclpy.spin_once(node,timeout_sec=.2)
    finally:
        video.release();node.destroy_node();rclpy.try_shutdown()
    print(json.dumps({'frames':count,'video_duration_s':count/20,'output':str(destination)}))
    if count==0:raise RuntimeError('No camera frames received')


if __name__=='__main__':main()
