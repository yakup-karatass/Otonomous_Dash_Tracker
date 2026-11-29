"""Kinematic slow vehicle for the oval: Gazebo set-pose service at 10 Hz."""
import math
import signal

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from ros_gz_interfaces.srv import SetEntityPose

HALF_STRAIGHT = 40.0
RADIUS = 24.0
LANE_RADIUS = 26.0
STRAIGHT = 2 * HALF_STRAIGHT
LENGTH = 2 * STRAIGHT + 2 * math.pi * RADIUS


def oval_pose(s):
    """s is centerline distance, returns x, y, yaw on the outer lane."""
    s %= LENGTH
    if s < STRAIGHT:
        return -HALF_STRAIGHT + s, -LANE_RADIUS, 0.0
    s -= STRAIGHT
    if s < math.pi * RADIUS:
        a = -math.pi / 2 + s / RADIUS
        return HALF_STRAIGHT + LANE_RADIUS * math.cos(a), LANE_RADIUS * math.sin(a), a + math.pi / 2
    s -= math.pi * RADIUS
    if s < STRAIGHT:
        return HALF_STRAIGHT - s, LANE_RADIUS, math.pi
    s -= STRAIGHT
    a = math.pi / 2 + s / RADIUS
    return -HALF_STRAIGHT + LANE_RADIUS * math.cos(a), LANE_RADIUS * math.sin(a), a + math.pi / 2


class SlowVehicle(Node):
    def __init__(self):
        super().__init__('slow_vehicle_controller')
        self.declare_parameter('speed_mps', 0.225)
        self.client = self.create_client(SetEntityPose, '/world/oval_course/set_pose')
        self.s = 30.0
        self.last = None
        self.pending = None
        self.create_timer(0.1, self.tick)

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last is None or now < self.last:
            self.last = now
            return
        dt = min(now - self.last, 0.2)
        self.last = now
        if not self.client.service_is_ready() or (self.pending and not self.pending.done()):
            return
        x, y, yaw = oval_pose(self.s)
        # s is measured on the centerline, so scale the speed on curved sections.
        curve = STRAIGHT <= self.s % LENGTH < STRAIGHT + math.pi * RADIUS or self.s % LENGTH >= 2 * STRAIGHT + math.pi * RADIUS
        self.s = (self.s + float(self.get_parameter('speed_mps').value) * dt * (RADIUS / LANE_RADIUS if curve else 1)) % LENGTH
        request = SetEntityPose.Request()
        request.entity.name = 'slow_vehicle'
        request.entity.type = request.entity.MODEL
        request.pose.position.x, request.pose.position.y = x, y
        request.pose.orientation.z = math.sin(yaw / 2)
        request.pose.orientation.w = math.cos(yaw / 2)
        self.pending = self.client.call_async(request)


def main():
    # Let callbacks finish before tearing down the ROS context. An asynchronous
    # signal-driven context shutdown can interrupt construction of service tasks.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = SlowVehicle()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stopping = False

    def request_stop(*_args):
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while not stopping and rclpy.ok():
            executor.spin_once(timeout_sec=.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.pending is not None and not node.pending.done():
            node.client.remove_pending_request(node.pending)
            node.pending.cancel()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
