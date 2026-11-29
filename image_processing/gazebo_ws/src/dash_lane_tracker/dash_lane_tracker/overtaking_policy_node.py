"""Separate ROS 2 node for the future overtaking safety policy.

Subscribes to lane-marking perception and external safety/clearance evidence,
and publishes an advisory JSON decision on ``/overtaking/decision``.

This node deliberately does NOT publish to ``/cmd_vel``.  Confirmed dashed
markings alone can never permit or initiate a manoeuvre; fresh, explicit
clearance and safety evidence are always required.
"""
import json
from pathlib import Path
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

PIPELINE_DIR = next(
    (parent / "python_bridge" for parent in Path(__file__).resolve().parents
     if (parent / "python_bridge" / "overtaking_policy.py").is_file()),
    None,
)
if PIPELINE_DIR is None:
    raise RuntimeError("Could not locate image_processing/python_bridge/overtaking_policy.py")
sys.path.insert(0, str(PIPELINE_DIR))
from overtaking_policy import OvertakingPolicy  # noqa: E402


class OvertakingPolicyNode(Node):
    def __init__(self):
        super().__init__("overtaking_policy_node")
        self.declare_parameter("min_dashed_frames", 10)
        self.declare_parameter("max_marking_age_s", 0.5)
        self.declare_parameter("max_clearance_age_s", 0.5)
        self.declare_parameter("min_curve_radius_m", 120.0)
        self.declare_parameter("max_lateral_offset_m", 0.60)
        self.declare_parameter("allow_fog", False)

        self.policy = OvertakingPolicy(
            min_dashed_frames=int(self.get_parameter("min_dashed_frames").value),
            max_marking_age_s=float(self.get_parameter("max_marking_age_s").value),
            max_clearance_age_s=float(self.get_parameter("max_clearance_age_s").value),
            min_curve_radius_m=float(self.get_parameter("min_curve_radius_m").value),
            max_lateral_offset_m=float(self.get_parameter("max_lateral_offset_m").value),
            allow_fog=bool(self.get_parameter("allow_fog").value),
        )

        self.create_subscription(String, "/lane/marking_type", self.on_marking, 10)
        self.create_subscription(Bool, "/safety/clearance_ok", self.on_clearance, 10)
        self.create_subscription(Bool, "/safety/obstacle_ahead", self.on_obstacle, 10)
        self.decision_pub = self.create_publisher(String, "/overtaking/decision", 10)

        # Evaluate periodically so stale inputs fail safe even when publishers stop.
        self.create_timer(0.1, self.on_timer)
        self.get_logger().info(
            "Overtaking policy node ready: /lane/marking_type + /safety/clearance_ok -> /overtaking/decision"
        )

    def on_marking(self, msg):
        now_s = time.monotonic()
        raw = msg.data.strip()
        # Accept either plain label ("Solid"|"Dashed"|"Unknown") or JSON telemetry.
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                self.policy.update_marking(
                    lane_type=payload.get("lane_type", "Unknown"),
                    now_s=now_s,
                    condition=payload.get("condition", "day"),
                    radius=payload.get("radius", 1e4),
                    offset=payload.get("offset", 0.0),
                )
                return
            except (ValueError, TypeError):
                pass
        self.policy.update_marking(lane_type=raw, now_s=now_s)

    def on_clearance(self, msg):
        self.policy.update_clearance(bool(msg.data), time.monotonic())

    def on_obstacle(self, msg):
        self.policy.update_obstacle_ahead(bool(msg.data))

    def on_timer(self):
        decision = self.policy.evaluate(time.monotonic())
        out = String()
        out.data = json.dumps(decision.to_dict(), sort_keys=True)
        self.decision_pub.publish(out)


def main():
    rclpy.init()
    node = OvertakingPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
