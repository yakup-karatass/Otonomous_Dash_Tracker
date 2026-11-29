#!/usr/bin/env python3
"""Exercise slow-vehicle shutdown while its pose service is in flight."""
import os
import select
import signal
import subprocess
import sys

SERVER='''
import time,rclpy
from ros_gz_interfaces.srv import SetEntityPose
rclpy.init();node=rclpy.create_node('shutdown_pose_server')
def callback(request,response):
 print('request',flush=True);time.sleep(.4);response.success=True;return response
node.create_service(SetEntityPose,'/world/oval_course/set_pose',callback)
rclpy.spin(node)
'''

def main():
    env=dict(os.environ,ROS_DOMAIN_ID='82')
    server=subprocess.Popen([sys.executable,'-c',SERVER],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        for attempt in range(3):
            client=subprocess.Popen([sys.executable,'-c','from dash_lane_tracker.slow_vehicle_controller import main; main()'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            try:
                ready,_,_=select.select([server.stdout],[],[],12)
                if not ready:raise RuntimeError('Pose service request not received')
                assert server.stdout.readline().strip()=='request'
                client.send_signal(signal.SIGINT)
                output=client.communicate(timeout=8)[0]
                if client.returncode!=0 or 'Traceback' in output or 'Exception ignored' in output:
                    raise RuntimeError(output or str(client.returncode))
            finally:
                if client.poll() is None:client.kill();client.wait()
        print('3/3 pending-service shutdown checks passed')
    finally:
        server.terminate()
        try:server.communicate(timeout=5)
        except subprocess.TimeoutExpired:server.kill();server.communicate()

if __name__=='__main__':main()
