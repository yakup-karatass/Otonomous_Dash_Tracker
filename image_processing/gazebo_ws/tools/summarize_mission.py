#!/usr/bin/env python3
"""Summarise check_weather_safety.py results: safety margins and every stop.

    python3 image_processing/gazebo_ws/tools/summarize_mission.py <run-dir> [...]

A "stop" is any stretch where the commanded speed is below 0.3 m/s outside
START_LAUNCH and STOP_AT_CROSSWALK. Ground truth is diagnostic only.
"""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oval_geometry as geo  # noqa: E402


def summarize(path):
    d = json.loads((Path(path) / 'results.json').read_text())
    print(f"{Path(path).name}: completed={d['completed']} error={d['error']}")
    first, stops, stop = {}, [], None
    min_cone = min_gap = 1e9
    worst_lane = 0.0
    for s in d['samples']:
        w, p = s['world'], s['perception']
        x, y, _ = w['position']
        t, cs, st, v = w['sim_time_ns'] / 1e9, geo.course_s(x, y), p['state'], p['command_speed_mps']
        first.setdefault(st, round(cs, 1))
        slow = v < 0.3 and st not in ('STOP_AT_CROSSWALK', 'START_LAUNCH')
        if slow and stop is None:
            stop = (t, cs, st, p.get('reason'), p.get('destination_blocker'))
        elif not slow and stop is not None:
            stops.append((*stop, t - stop[0]))
            stop = None
        cx, cy = geo.CONE_XY
        yaw = w['rotation'][2]
        f = math.cos(yaw) * (cx - x) + math.sin(yaw) * (cy - y)
        sd = -math.sin(yaw) * (cx - x) + math.cos(yaw) * (cy - y)
        min_cone = min(min_cone, math.hypot(max(abs(f) - 2, 0), max(abs(sd) - 1.05, 0)) - .3)
        lx, ly, _ = w['lead_position']
        min_gap = min(min_gap, math.hypot(lx - x, ly - y))
        if st not in ('OVERTAKE_LANE_CHANGE', 'AVOID_CONE_LANE_CHANGE', 'START_LAUNCH'):
            lane = 22.0 if st == 'CRUISE_ADJACENT_LANE' else 26.0
            worst_lane = max(worst_lane, abs(geo.radial(x, y) - lane))
    print('  state entered at course m:', first)
    print(f'  min cone clearance {min_cone:.2f} m | min centre distance to red car {min_gap:.2f} m '
          f'| worst lane-keeping error {worst_lane:.2f} m')
    if stops:
        for t, cs, st, reason, blocker, length in stops:
            print(f'  STOP at t={t:.1f}s course={cs:.1f}m for {length:.1f}s state={st} '
                  f'reason={reason!r} blocker={blocker}')
    else:
        print('  no stops before the crosswalk')


if __name__ == '__main__':
    for run in sys.argv[1:]:
        summarize(run)
