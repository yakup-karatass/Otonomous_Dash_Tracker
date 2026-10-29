#!/usr/bin/env python3
"""Measure the live Gazebo -> ROS -> controller data path.

Run after ``dashed_lane.launch.py``.  The process prints a JSON report and
returns non-zero if any required stream fails to arrive.
"""
import json
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class Probe(Node):
    def __init__(self):
        super().__init__("dash_system_probe")
        self.start = time.monotonic()
        self.images = self.commands = self.odometry = 0
        self.widths = set()
        self.create_subscription(Image, "/camera/image", self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 10)
        self.create_subscription(Odometry, "/vehicle/odometry", self.on_odom, 10)

    def on_image(self, msg):
        self.images += 1
        self.widths.add(msg.width)

    def on_command(self, _msg):
        self.commands += 1

    def on_odom(self, _msg):
        self.odometry += 1

    def report(self):
        seconds = time.monotonic() - self.start
        return {
            "duration_s": round(seconds, 3),
            "camera_frames": self.images,
            "camera_fps": round(self.images / seconds, 2),
            "camera_widths": sorted(self.widths),
            "cmd_vel_messages": self.commands,
            "cmd_vel_hz": round(self.commands / seconds, 2),
            "odometry_messages": self.odometry,
            "odometry_hz": round(self.odometry / seconds, 2),
            "passed": self.images > 0 and self.commands > 0 and self.odometry > 0,
        }


def main():
    duration = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    rclpy.init()
    node = Probe()
    deadline = time.monotonic() + duration
    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    result = node.report()
    print(json.dumps(result, sort_keys=True))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
