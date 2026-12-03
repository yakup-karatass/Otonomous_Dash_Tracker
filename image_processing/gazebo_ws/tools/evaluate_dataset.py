#!/usr/bin/env python3
"""Score the perception pipeline against a capture_dataset.py recording.

Usage (inside the project Docker image, from the repository root):
    python3 image_processing/gazebo_ws/tools/evaluate_dataset.py \
        datasets/weather_groundtruth_20261202 --csv /tmp/frames.csv

Each sequence is replayed in order through the production preprocessing and
perception code (stateful, like driving). Ground truth comes from the known
oval geometry and the recorded true poses; it is used only for scoring.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[2] / 'python_bridge'))
import oval_geometry as geo  # noqa: E402
from preprocessing import BevCalibration, BevPreprocessor  # noqa: E402
from perception_pipeline import PerceptionPipeline  # noqa: E402

CAL = HERE.parents[1] / 'src/dash_lane_tracker/config/closed_course_wide.json'
NEAR, CAM_FWD, LOOKAHEAD = 5.0, .88, 10.0


def along(ego_s, target_s):
    d = (target_s - ego_s) % geo.LENGTH
    return d if d < geo.LENGTH / 2 else d - geo.LENGTH


def lane_geometry(state, cal):
    """Replicates scenario_node's lookahead lateral and body offset."""
    if state['left_poly'] is None or state['right_poly'] is None:
        return None, None
    dbg = state['debug_overlays']
    if dbg.get('lookahead_lateral_m') is not None:
        return dbg['lookahead_lateral_m'], dbg.get('lane_body_offset_m')
    W, H = cal.bev_size
    near = NEAR + CAM_FWD
    y = max(0, min(H - 1, H - 1 - (LOOKAHEAD - near) / cal.ym_per_pix))
    left, right = state['left_poly'], state['right_poly']
    center = ((left[0] + right[0]) * y * y + (left[1] + right[1]) * y + left[2] + right[2]) / 2
    lateral = (center - W / 2) * cal.xm_per_pix
    body_y = H - 1 + near / cal.ym_per_pix
    bl, br = state['debug_overlays'].get('body_reference_polys', (left, right))
    body = ((bl[0] + br[0]) * body_y ** 2 + (bl[1] + br[1]) * body_y + bl[2] + br[2]) / 2
    return lateral, (body - W / 2) * cal.xm_per_pix


def truth(rec, lane_radius):
    x, y, _ = rec['world']['position']
    yaw = rec['world']['rotation'][2]
    s = geo.course_s(x, y)
    out = dict(s=s)
    out['lateral'] = geo.lateral_to_radius(x, y, yaw, LOOKAHEAD, lane_radius)
    out['body'] = geo.lateral_to_radius(x, y, yaw, 0.0, lane_radius)
    cam_s = s + CAM_FWD
    cw = along(cam_s, geo.CROSSWALK_S[0]) - NEAR
    out['crosswalk'] = cw if -3.5 <= cw <= 30 else None
    cx, cy = geo.CONE_XY
    fwd = math.cos(yaw) * (cx - x) + math.sin(yaw) * (cy - y) - CAM_FWD - .3
    out['cone_in_lane'] = lane_radius < 24 and -1 < along(s, geo.course_s(cx, cy)) < 40
    out['cone'] = fwd - NEAR if out['cone_in_lane'] else None
    lead = rec.get('lead')
    if lead and lead[1] * (lane_radius - 24) > 0:
        gap = along(s, lead[0]) * (1 + (2 / 24 if not (0 <= s % geo.LENGTH < geo.STRAIGHT or
                                                       geo.STRAIGHT + geo.ARC <= s % geo.LENGTH < 2 * geo.STRAIGHT + geo.ARC) else 0))
        out['lead'] = gap - 2.0 - CAM_FWD - NEAR
    else:
        out['lead'] = None
    lo, hi = geo.SOLID_DIVIDER_S
    near_s = (s + CAM_FWD + NEAR, s + CAM_FWD + NEAR + 1.5)
    out['near_solid'] = lane_radius > 24 and (near_s[1] > lo and near_s[0] < hi)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--csv', default='')
    parser.add_argument('--only', default='')
    parser.add_argument('--weathers', default='day,fog,night')
    args = parser.parse_args()
    cal = BevCalibration(**json.loads(CAL.read_text()))
    pre = BevPreprocessor(cal)
    rows = []
    for weather in args.weathers.split(','):
        for folder in sorted((Path(args.dataset) / weather).glob('*')):
            if args.only and folder.name not in args.only.split(','):
                continue
            index = json.loads((folder / 'index.json').read_text())
            lane = 'LEFT' if folder.name in ('left_lane_cone', 'overtake_alongside') else 'RIGHT'
            radius = 22.0 if lane == 'LEFT' else 26.0
            pipe = PerceptionPipeline(bev_width=cal.bev_size[0], bev_height=cal.bev_size[1],
                                      lane_width_px=cal.lane_width_px, xm_per_pix=cal.xm_per_pix,
                                      ym_per_pix=cal.ym_per_pix, initial_lane=lane)
            for rec in index:
                frame = cv2.imread(str(folder / rec['file']))
                processed = pre.process(frame)
                state = pipe.process(processed, valid_mask=processed['valid_mask'], current_lane=lane)
                lat, body = lane_geometry(state, cal)
                t = truth(rec, radius)
                row = dict(weather=weather, seq=folder.name, file=rec['file'], s=round(t['s'], 2),
                           tracking=state['debug_overlays']['tracking_mode'],
                           lat=lat, lat_true=t['lateral'],
                           lat_err=None if lat is None or t['lateral'] is None else abs(lat - t['lateral']),
                           body=body, body_true=t['body'],
                           divider=state['divider_type'], near_solid=t['near_solid'],
                           near_gap=state['debug_overlays']['divider_metrics'].get('near_gap_visible', False),
                           cone=state['cone_detected'], cone_d=state['cone_dist_m'], cone_true=t['cone'],
                           cw=state['crosswalk_detected'], cw_d=state['crosswalk_dist_m'], cw_true=t['crosswalk'],
                           lead=state['lead_vehicle_detected'], lead_d=state['lead_vehicle_dist_m'],
                           lead_true=t['lead'], lead_method=state['debug_overlays'].get('lead_vehicle_method'))
                rows.append(row)
    summarize(rows)
    if args.csv:
        with open(args.csv, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['weather'], r['seq']), []).append(r)
    print(f"{'weather':6} {'sequence':16} {'n':>4} {'lost':>4} {'latMean':>7} {'latP95':>6} {'>0.5':>4} {'>1.0':>4} "
          f"{'unsafeDash':>10} {'falseCone':>9} {'coneHit':>7} {'falseCW':>7} {'cwHit':>6} {'cwErr':>5} "
          f"{'falseLead':>9} {'leadHit':>7} {'leadErr':>7} {'bodyP95':>7} {'body>.5':>7}")
    for (weather, seq), g in groups.items():
        errs = np.array([r['lat_err'] for r in g if r['lat_err'] is not None])
        body = np.array([abs(r['body'] - r['body_true']) for r in g
                         if r['body'] is not None and r['body_true'] is not None])
        lost = sum(r['lat'] is None for r in g)
        # DASHED plus a "near gap" anchor while the paint at the BEV bottom is
        # really solid is what could start the controller's dash-distance proof.
        unsafe = sum(r['near_solid'] and r['divider'] == 'DASHED' and r['near_gap'] for r in g)
        false_cone = sum(r['cone'] and r['cone_true'] is None for r in g)
        cone_want = [r for r in g if r['cone_true'] is not None and 0 <= r['cone_true'] <= 14]
        cone_hit = sum(r['cone'] for r in cone_want)
        false_cw = sum(r['cw'] and (r['cw_true'] is None or r['cw_true'] > 21) for r in g)
        cw_want = [r for r in g if r['cw_true'] is not None and 0 <= r['cw_true'] <= 12]
        cw_hit = sum(r['cw'] for r in cw_want)
        cw_err = [abs(r['cw_d'] - r['cw_true']) for r in cw_want if r['cw'] and r['cw_d'] is not None]
        false_lead = sum(r['lead'] and r['lead_true'] is None for r in g)
        lead_want = [r for r in g if r['lead_true'] is not None and -1 <= r['lead_true'] <= 15]
        lead_hit = sum(r['lead'] for r in lead_want)
        lead_err = [abs(r['lead_d'] - r['lead_true']) for r in lead_want if r['lead'] and r['lead_d'] is not None]
        fmt = lambda v: f'{v:.2f}' if v is not None else '  - '
        print(f"{weather:6} {seq:16} {len(g):4d} {lost:4d} {fmt(errs.mean() if len(errs) else None):>7} "
              f"{fmt(np.percentile(errs, 95) if len(errs) else None):>6} {int((errs > .5).sum()):4d} {int((errs > 1).sum()):4d} "
              f"{unsafe:10d} {false_cone:9d} {cone_hit:3d}/{len(cone_want):<3d} {false_cw:7d} "
              f"{cw_hit:3d}/{len(cw_want):<2d} {fmt(np.mean(cw_err) if cw_err else None):>5} "
              f"{false_lead:9d} {lead_hit:3d}/{len(lead_want):<3d} {fmt(np.median(lead_err) if lead_err else None):>7} "
              f"{fmt(np.percentile(body, 95) if len(body) else None):>7} {int((body > .5).sum()):7d}")


if __name__ == '__main__':
    main()
