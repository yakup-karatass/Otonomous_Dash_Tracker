"""Known oval geometry for diagnostic tools only (never a controller input).

Course distance ``s`` is measured on the 24 m road centerline, counter-clockwise
from x=-40 on the lower straight. ``offset`` is radial and positive outwards,
so the right (outer) lane centre is +2 m and the left (inner) lane is -2 m.
"""
import math

HALF_STRAIGHT, RADIUS = 40.0, 24.0
STRAIGHT = 2 * HALF_STRAIGHT
ARC = math.pi * RADIUS
LENGTH = 2 * STRAIGHT + 2 * ARC
CONE_XY = (25.398223686155035, 22.0)
CROSSWALK_S = (1.5, 4.5)          # stripes span x=-38.5..-35.5 on the lower straight
SOLID_DIVIDER_S = (20.0, 90.0)


def pose(s, offset=0.0):
    """Return x, y, yaw for course distance s and radial offset."""
    r = RADIUS + offset
    s %= LENGTH
    if s < STRAIGHT:
        return -HALF_STRAIGHT + s, -r, 0.0
    s -= STRAIGHT
    if s < ARC:
        a = -math.pi / 2 + s / RADIUS
        return HALF_STRAIGHT + r * math.cos(a), r * math.sin(a), a + math.pi / 2
    s -= ARC
    if s < STRAIGHT:
        return HALF_STRAIGHT - s, r, math.pi
    s -= STRAIGHT
    a = math.pi / 2 + s / RADIUS
    return -HALF_STRAIGHT + r * math.cos(a), r * math.sin(a), a + math.pi / 2


def radial(x, y):
    """Signed radial coordinate (distance from the oval's straight spine)."""
    if x > HALF_STRAIGHT:
        return math.hypot(x - HALF_STRAIGHT, y)
    if x < -HALF_STRAIGHT:
        return math.hypot(x + HALF_STRAIGHT, y)
    return abs(y)


def course_s(x, y):
    if x > HALF_STRAIGHT:
        return STRAIGHT + (math.atan2(y, x - HALF_STRAIGHT) + math.pi / 2) * RADIUS
    if x < -HALF_STRAIGHT:
        angle = math.atan2(y, x + HALF_STRAIGHT)
        if angle < 0:
            angle += 2 * math.pi
        return 2 * STRAIGHT + ARC + (angle - math.pi / 2) * RADIUS
    return x + HALF_STRAIGHT if y < 0 else STRAIGHT + ARC + HALF_STRAIGHT - x


def lateral_to_radius(x, y, yaw, forward, target_radius, span=9.0):
    """Lateral offset (m, positive right) at ``forward`` metres ahead of (x, y)
    where the ground ray first meets ``target_radius``; None if not crossed."""
    fx, fy = x + forward * math.cos(yaw), y + forward * math.sin(yaw)
    rx, ry = math.sin(yaw), -math.cos(yaw)       # unit vector to the right
    best = None
    steps = 360
    prev_t = prev_v = None
    for i in range(steps + 1):
        t = -span + 2 * span * i / steps
        v = radial(fx + t * rx, fy + t * ry) - target_radius
        if prev_v is not None and (prev_v == 0 or prev_v * v < 0):
            root = prev_t + (t - prev_t) * prev_v / (prev_v - v)
            if best is None or abs(root) < abs(best):
                best = root
        prev_t, prev_v = t, v
    return best
