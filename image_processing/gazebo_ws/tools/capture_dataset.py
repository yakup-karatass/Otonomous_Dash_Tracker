#!/usr/bin/env python3
"""Capture a ground-truth labelled camera dataset for offline perception tests.

DIAGNOSTIC ONLY. Run against a simulator *without* scenario_node or the
slow-vehicle helper: this tool teleports the ego car and the red car with the
Gazebo set_pose service and records the real rendered camera frame plus the
true poses in Day, Foggy and Night. The controller never uses these labels.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ros_gz_interfaces.srv import SetEntityPose

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/dash_lane_tracker'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dash_lane_tracker.environment_gui import environment_status, gz_request  # noqa: E402
import oval_geometry as geo  # noqa: E402

PARK = (0.0, 0.0, -20.0)


_pose_client = None
_node = None


def set_pose(name, x, y, yaw, z=0.0):
    request = SetEntityPose.Request()
    request.entity.name = name
    request.entity.type = request.entity.MODEL
    request.pose.position.x, request.pose.position.y, request.pose.position.z = x, y, z
    request.pose.orientation.z = math.sin(yaw / 2)
    request.pose.orientation.w = math.cos(yaw / 2)
    future = _pose_client.call_async(request)
    rclpy.spin_until_future_complete(_node, future, timeout_sec=5.0)
    if not future.done() or not future.result().success:
        raise RuntimeError(f'set_pose {name} failed')


def sequences():
    out = []
    # Whole lap in the right lane with a gentle lateral/heading perturbation.
    lap = []
    s = 0.0
    while s < geo.LENGTH:
        lap.append(dict(s=s, offset=2.0 + .45 * math.sin(s / 13.0),
                        yaw_err=.05 * math.cos(s / 13.0), lead=None))
        s += .6
    out.append(('lap_right', lap))
    # Following through the solid section.
    seq = []
    s = 12.0
    while s < 96.0:
        seq.append(dict(s=s, offset=2.0 + .2 * math.sin(s / 9), yaw_err=0.0,
                        lead=(s + 9.0 + 3.0 * math.sin(s / 11.0), 2.0)))
        s += .5
    out.append(('follow_solid', seq))
    # Inner lane towards the cone, overtaken car behind/alongside early on.
    seq = []
    s = 96.0
    while s < 172.0:
        seq.append(dict(s=s, offset=-2.0 + .25 * math.sin(s / 8), yaw_err=.03 * math.cos(s / 8),
                        lead=(s - 7.0, 2.0) if s < 125 else None))
        s += .5
    out.append(('left_lane_cone', seq))
    # Final approach behind the lapping red car, through the curve to the zebra.
    seq = []
    s = 228.0
    while s < geo.LENGTH + 1.5:
        lead_s = s + 8.5 + 2.5 * math.sin(s / 10.0)
        seq.append(dict(s=s, offset=2.0 + .3 * math.sin(s / 7), yaw_err=.04 * math.sin(s / 9),
                        lead=(lead_s, 2.0)))
        s += .5
    out.append(('final_with_lead', seq))
    # Final approach after the red car has gone (zebra fully visible).
    seq = []
    s = 270.0
    while s < geo.LENGTH + 1.5:
        seq.append(dict(s=s, offset=2.0 + .3 * math.sin(s / 6), yaw_err=.04 * math.cos(s / 7), lead=None))
        s += .5
    out.append(('final_clear', seq))
    # Mid-overtake: ego in the inner lane on the bend, red car ahead in the
    # outer lane (it must be neither our lead nor a destination obstacle).
    seq = []
    s = 96.0
    while s < 130.0:
        seq.append(dict(s=s, offset=-2.0 + .3 * math.sin(s / 5), yaw_err=.06 * math.cos(s / 6),
                        lead=(s + 5.0 + 4.0 * (1 + math.sin(s / 7)), 2.0)))
        s += .5
    out.append(('overtake_alongside', seq))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--weathers', default='day,fog,night')
    parser.add_argument('--only', default='')
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    root = Path(args.output)
    rclpy.init(args=[])
    node = rclpy.create_node('dataset_capture')
    global _pose_client, _node
    _node = node
    _pose_client = node.create_client(SetEntityPose, '/world/oval_course/set_pose')
    assert _pose_client.wait_for_service(timeout_sec=20), 'set_pose bridge missing'
    bridge = CvBridge()
    latest = {}

    def on_image(msg):
        latest['stamp'] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        latest['msg'] = msg
    node.create_subscription(Image, '/camera/image', on_image, qos_profile_sensor_data)

    def spin(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.01)

    def fresh_frame(after_ns, timeout=10.0):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.02)
            if 'stamp' in latest and latest['stamp'] * 1e9 >= after_ns:
                return latest['msg']
        raise RuntimeError('no fresh camera frame')

    spin(2.0)
    selected = [x for x in args.only.split(',') if x]
    for weather in args.weathers.split(','):
        reply = gz_request('/environment/set_mode', 'gz.msgs.StringMsg', 'gz.msgs.Boolean',
                           'data: ' + json.dumps(weather))
        assert 'data: true' in reply, reply
        time.sleep(.5)
        gz_request('/world/oval_course/control', 'gz.msgs.WorldControl', 'gz.msgs.Boolean', 'pause: false')
        spin(1.0)
        for name, samples in sequences():
            if selected and name not in selected:
                continue
            folder = root / weather / name
            folder.mkdir(parents=True, exist_ok=True)
            index = []
            for i, sample in enumerate(samples[::args.stride]):
                x, y, yaw = geo.pose(sample['s'], sample['offset'])
                yaw += sample['yaw_err']
                set_pose('dashbot', x, y, yaw, .02)
                if sample['lead'] is None:
                    set_pose('slow_vehicle', *PARK[:2], 0.0, PARK[2])
                else:
                    lx, ly, lyaw = geo.pose(*sample['lead'])
                    set_pose('slow_vehicle', lx, ly, lyaw)
                status = environment_status()
                msg = fresh_frame(status['sim_time_ns'] + 1.4e8)
                after = environment_status()
                frame = bridge.imgmsg_to_cv2(msg, 'bgr8')
                file = f'{i:04d}.png'
                cv2.imwrite(str(folder / file), frame)
                index.append(dict(file=file, s=sample['s'], offset=sample['offset'],
                                  commanded=[x, y, yaw], world=after,
                                  lead=sample['lead'], weather=weather))
            (folder / 'index.json').write_text(json.dumps(index, indent=1))
            print(weather, name, len(index), flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
