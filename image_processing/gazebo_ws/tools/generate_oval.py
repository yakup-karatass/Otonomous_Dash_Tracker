#!/usr/bin/env python3
"""Regenerate oval road geometry while preserving the current car and camera.

Run from the repository root after changing track dimensions or the base car.
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / 'src/dash_lane_tracker/worlds'
HALF_STRAIGHT, RADIUS, WIDTH = 40.0, 24.0, 8.0
STRAIGHT = 2 * HALF_STRAIGHT
LENGTH = 2 * STRAIGHT + 2 * math.pi * RADIUS


def point(s, radius=RADIUS):
    s %= LENGTH
    if s < STRAIGHT:
        return -HALF_STRAIGHT + s, -radius, 0.0
    s -= STRAIGHT
    if s < math.pi * RADIUS:
        a = -math.pi / 2 + s / RADIUS
        return HALF_STRAIGHT + radius * math.cos(a), radius * math.sin(a), a + math.pi / 2
    s -= math.pi * RADIUS
    if s < STRAIGHT:
        return HALF_STRAIGHT - s, radius, math.pi
    s -= STRAIGHT
    a = math.pi / 2 + s / RADIUS
    return -HALF_STRAIGHT + radius * math.cos(a), radius * math.sin(a), a + math.pi / 2


def box(link, kind, name, x, y, z, yaw, length, width, height, color=None):
    obj = ET.SubElement(link, kind, name=name)
    ET.SubElement(obj, 'pose').text = f'{x:.6f} {y:.6f} {z:.4f} 0 0 {yaw:.8f}'
    geometry = ET.SubElement(obj, 'geometry')
    ET.SubElement(ET.SubElement(geometry, 'box'), 'size').text = f'{length:.5f} {width} {height}'
    if color:
        ET.SubElement(ET.SubElement(obj, 'material'), 'diffuse').text = color


def make():
    tree = ET.parse(ROOT / 'oval_world.sdf')
    world = tree.getroot().find('world')
    world.set('name', 'oval_course')
    # Optimize physics & software-GL rendering so Gazebo runs near RTF=1.0
    # (prevents vehicle from appearing slow in wall-clock time despite high sim speed).
    physics = world.find('physics')
    if physics is not None:
        if physics.find('max_step_size') is not None:
            physics.find('max_step_size').text = '0.004'
        if physics.find('real_time_update_rate') is not None:
            physics.find('real_time_update_rate').text = '250'
        if physics.find('real_time_factor') is not None:
            physics.find('real_time_factor').text = '1.0'
    sun = world.find("light[@name='sun']")
    if sun is not None and sun.find('cast_shadows') is not None:
        sun.find('cast_shadows').text = 'false'
    for name in ('surrounding_ground', 'oval_road', 'slow_vehicle', 'construction_cone'):
        world.remove(world.find(f"model[@name='{name}']"))
    car = world.find("model[@name='dashbot']")
    car.find('pose').text = '-38 -26 0 0 0 0'
    # Keep 640x360 resolution at 15 Hz without frustum visualization to keep RTF high under software GL
    cam_sensor = car.find(".//sensor[@name='camera']")
    if cam_sensor is not None:
        if cam_sensor.find('update_rate') is not None:
            cam_sensor.find('update_rate').text = '15'
        if cam_sensor.find('visualize') is not None:
            cam_sensor.find('visualize').text = 'false'
        cam_img = cam_sensor.find('camera/image')
        if cam_img is not None:
            cam_img.find('width').text = '640'
            cam_img.find('height').text = '360'
    ground = ET.SubElement(world, 'model', name='surrounding_ground')
    ET.SubElement(ground, 'static').text = 'true'
    glink = ET.SubElement(ground, 'link', name='ground')
    for kind in ('visual', 'collision'):
        box(glink, kind, kind, 0, 0, -.01 if kind == 'collision' else -.025, 0, 300, 200, .1,
            '.08 .18 .06 1' if kind == 'visual' else None)
    road = ET.SubElement(world, 'model', name='oval_road')
    ET.SubElement(road, 'static').text = 'true'
    link = ET.SubElement(road, 'link', name='surface')
    n = math.ceil(LENGTH / 1.0)
    step = LENGTH / n
    for i in range(n):
        x, y, yaw = point((i + .5) * step)
        for kind in ('visual',):
            box(link, kind, f'road_{kind}_{i}', x, y, 0, yaw, step + .12, WIDTH, .08,
                '0.12 0.12 0.12 1' if kind == 'visual' else None)
        for label, radius in (('inner', 20.1), ('outer', 27.9)):
            x, y, yaw = point((i + .5) * step, radius)
            box(link, 'visual', f'{label}_{i}', x, y, .047, yaw, step * max(1, radius/RADIUS) + .15, .14, .012, '1 1 1 1')
        # Solid divider after the launch zone; dashed elsewhere.
        s = (i + .5) * step
        solid = 20 < s < 90
        if solid or (s % 8 < 4):
            x, y, yaw = point(s)
            box(link, 'visual', f'divider_{i}', x, y, .048, yaw, step + .02, .15, .012, '1 1 1 1')
    # Stripes lie along travel direction and span both lanes as a group.
    for i in range(8):
        box(link, 'visual', f'crosswalk_{i}', -37, -27.5 + i, .052, 0, 3, .55, .014, '1 1 1 1')
    # Slow vehicle uses the exact same car geometry as dashbot (chassis, cabin,
    # angled windscreen, and four wheels), differentiated by crimson-red paint.
    slow = ET.SubElement(world, 'model', name='slow_vehicle')
    ET.SubElement(slow, 'static').text = 'true'
    x, y, yaw = point(30, 26)
    ET.SubElement(slow, 'pose').text = f'{x} {y} 0 0 0 {yaw}'
    slink = ET.SubElement(slow, 'link', name='body')
    box(slink, 'collision', 'chassis_collision', 0, 0, 0.94, 0, 4.0, 1.72, 0.55)
    box(slink, 'visual', 'lower_body', 0, 0, 0.94, 0, 4.0, 1.72, 0.55, '0.78 0.10 0.08 1')
    box(slink, 'visual', 'cabin', -0.12, 0, 1.45, 0, 1.9, 1.48, 0.72, '0.86 0.14 0.12 1')
    windscreen = ET.SubElement(slink, 'visual', name='front_windscreen')
    ET.SubElement(windscreen, 'pose').text = '0.82 0 1.44 0 0.35 0'
    ET.SubElement(ET.SubElement(ET.SubElement(windscreen, 'geometry'), 'box'), 'size').text = '0.08 1.43 0.68'
    ET.SubElement(ET.SubElement(windscreen, 'material'), 'diffuse').text = '0.18 0.30 0.36 1'
    for wname, wx, wy in (
        ('front_left_wheel', 1.28, 0.91),
        ('front_right_wheel', 1.28, -0.91),
        ('rear_left_wheel', -1.28, 0.91),
        ('rear_right_wheel', -1.28, -0.91),
    ):
        wvis = ET.SubElement(slink, 'visual', name=wname)
        ET.SubElement(wvis, 'pose').text = f'{wx} {wy} 0.34 1.5708 0 0'
        cyl = ET.SubElement(ET.SubElement(wvis, 'geometry'), 'cylinder')
        ET.SubElement(cyl, 'radius').text = '0.34'
        ET.SubElement(cyl, 'length').text = '0.22'
        ET.SubElement(ET.SubElement(wvis, 'material'), 'diffuse').text = '0.025 0.025 0.025 1'
    cone = ET.SubElement(world, 'model', name='construction_cone')
    ET.SubElement(cone, 'static').text = 'true'
    x, y, yaw = point(170, 22)
    ET.SubElement(cone, 'pose').text = f'{x} {y} 0 0 0 {yaw}'
    clink = ET.SubElement(cone, 'link', name='link')
    for kind in ('visual', 'collision'):
        element = ET.SubElement(clink, kind, name=kind)
        ET.SubElement(element, 'pose').text = '0 0 0.45 0 0 0'
        cylinder = ET.SubElement(ET.SubElement(element, 'geometry'), 'cone')
        ET.SubElement(cylinder, 'radius').text = '.3'
        ET.SubElement(cylinder, 'length').text = '.9'
        if kind == 'visual':
            ET.SubElement(ET.SubElement(element, 'material'), 'diffuse').text = '1 0.3 0 1'
    ET.indent(tree, space='  ')
    tree.write(ROOT / 'oval_world.sdf', encoding='unicode', xml_declaration=True)


if __name__ == '__main__':
    make()
