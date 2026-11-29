"""ROS 2 adapter: Gazebo RGB camera -> OpenCV lane pipeline -> Twist command."""
import json
from pathlib import Path
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from cv_bridge import CvBridge

# Keep image-processing code independent of ROS packaging.
# The executable can be imported from the source tree or from colcon's
# ``build/`` directory when using ``--symlink-install``.  Locate the shared
# pipeline by its directory name rather than relying on a fixed parent depth.
PIPELINE_DIR = next(
    (parent / "python_bridge" for parent in Path(__file__).resolve().parents
     if (parent / "python_bridge" / "cv_pipeline.py").is_file()),
    None,
)
if PIPELINE_DIR is None:
    raise RuntimeError("Could not locate image_processing/python_bridge/cv_pipeline.py")
sys.path.insert(0, str(PIPELINE_DIR))
from cv_pipeline import LanePipeline, MarkingStopGate  # noqa: E402


class GazeboLaneNode(Node):
    def __init__(self):
        super().__init__("gazebo_lane_controller")
        self.declare_parameter("cruise_speed_mps", 0.5)
        self.declare_parameter("steering_gain", 0.05)
        self.declare_parameter("steering_sign", -1.0)
        self.declare_parameter("straight_test_mode", False)
        self.declare_parameter("straight_speed_mps", 0.6)
        self.declare_parameter("show_debug", True)
        self.declare_parameter("line_loss_timeout_sec", 0.45)
        self.pipeline = LanePipeline(show_debug=bool(self.get_parameter("show_debug").value))
        self.stop_gate = MarkingStopGate(
            loss_timeout=self.get_parameter("line_loss_timeout_sec").value)
        self.bridge = CvBridge()
        self.last_stamp = None
        self.last_image_wall_time = time.monotonic()
        self.speed_mps = 0.0
        # Gazebo image sensors publish best-effort sensor data.  The default
        # reliable profile is incompatible with that publisher and prevents
        # image callbacks from ever being invoked.
        self.create_subscription(Image, "/camera/image", self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, "/vehicle/odometry", self.on_odom, 10)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.marking_pub = self.create_publisher(String, "/lane/marking_type", 10)
        self.create_timer(0.1, self.image_watchdog)
        self.get_logger().info(
            "Gazebo controller ready: /camera/image -> /cmd_vel "
            "(straight_test_mode=%s, show_debug=%s)" % (
                self.get_parameter("straight_test_mode").value,
                self.get_parameter("show_debug").value,
            ))

    def on_odom(self, msg):
        self.speed_mps = msg.twist.twist.linear.x

    def on_image(self, msg):
        self.last_image_wall_time = time.monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_stamp is None:
            dt = 0.05
        else:
            dt = stamp - self.last_stamp
            if dt <= 0.0 or dt > 0.5:
                self.pipeline.reset()
                dt = 0.05
        self.last_stamp = stamp
        try:
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            steer, throttle, radius, offset, condition, ms, _ = self.pipeline.process(
                rgb, self.speed_mps * 2.23694, dt)
        except Exception as exc:
            self.get_logger().error(f"frame processing failed: {exc}")
            return
        cmd = Twist()
        stopped = self.stop_gate.update(
            self.pipeline.last_markings_visible, time.monotonic())
        if stopped:
            # Hold position after sustained marking loss until three
            # consecutive frames provide usable line evidence again.
            pass
        elif self.get_parameter("straight_test_mode").value:
            # Yakup's temporary vehicle/camera calibration phase: keep a
            # deliberately low speed and do not apply lane steering.
            cmd.linear.x = float(self.get_parameter("straight_speed_mps").value)
            cmd.angular.z = 0.0
        else:
            cmd.linear.x = max(
                0.35,
                float(self.get_parameter("cruise_speed_mps").value) * (0.25 + 0.75 * throttle),
            )
            cmd.angular.z = (
                float(self.get_parameter("steering_sign").value)
                * float(self.get_parameter("steering_gain").value)
                * steer
                * cmd.linear.x
            )
        self.cmd_pub.publish(cmd)

        marking_msg = String()
        marking_msg.data = json.dumps({
            "lane_type": self.pipeline.last_lane_type,
            "condition": condition,
            "radius": float(radius),
            "offset": float(offset),
        }, sort_keys=True)
        self.marking_pub.publish(marking_msg)

        self.get_logger().debug(
            f"{condition} type={self.pipeline.last_lane_type} off={offset:+.2f}m R={radius:.0f}m {ms:.1f}ms"
        )

    def image_watchdog(self):
        """Stop the vehicle if camera frames stop arriving."""
        age = time.monotonic() - self.last_image_wall_time
        if age > 0.5:
            self.stop_gate.stopped = True
            self.stop_gate.visible_frames = 0
            self.stop_gate.loss_started = None
            self.cmd_pub.publish(Twist())


def main():
    rclpy.init()
    node = GazeboLaneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
