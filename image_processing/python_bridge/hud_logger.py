"""Inverse-BEV visualization and measured frame metrics."""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

HUD_W, HUD_H = 960, 540
FONT = cv2.FONT_HERSHEY_DUPLEX
FONT_BODY = cv2.FONT_HERSHEY_SIMPLEX


class MetricsLogger:
    def __init__(self):
        self.started = time.monotonic()
        self.samples = []

    def record(self, offset_m, latency_ms):
        if np.isfinite(offset_m) and np.isfinite(latency_ms):
            self.samples.append((time.monotonic(), abs(float(offset_m)) * 100, float(latency_ms)))

    def export(self, directory, transitions=()):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        elapsed = max(time.monotonic() - self.started, 1e-6)
        cte = [s[1] for s in self.samples]
        latency = [s[2] for s in self.samples]
        report = {'frames': len(cte), 'duration_s': elapsed,
                  'mean_cte_cm': float(np.mean(cte)) if cte else None,
                  'max_cte_cm': max(cte) if cte else None,
                  'average_fps': len(cte) / elapsed,
                  'mean_frame_latency_ms': float(np.mean(latency)) if latency else None,
                  'transitions': list(transitions)}
        (directory / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        with (directory / 'frames.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['monotonic_s', 'absolute_cte_cm', 'processing_latency_ms'])
            writer.writerows(self.samples)
        return report


def _blend_rect(img, x1, y1, x2, y2, color=(20, 22, 28), alpha=0.78):
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    fill = np.full_like(roi, color, dtype=np.uint8)
    img[y1:y2, x1:x2] = cv2.addWeighted(fill, alpha, roi, 1.0 - alpha, 0)


def _draw_pill(img, x, y, text, bg_bgr, text_bgr=(255, 255, 255), scale=0.46, pad_x=10, pad_y=6):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    cv2.rectangle(img, (x, y), (x + w, y + h), bg_bgr, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (220, 225, 235), 1)
    cv2.putText(img, text, (x + pad_x, y + h - pad_y - 1), FONT, scale, text_bgr, 1, cv2.LINE_AA)
    return x + w


def _project_bev_bbox_to_hud(bbox, inverse_matrix, cam_w, cam_h, hud_w, hud_h):
    """Project a BEV (x, y, bw, bh) box through M_inv onto the HUD canvas."""
    x, y, bw, bh = map(float, bbox)
    corners = np.array([
        [[x, y]],
        [[x + bw, y]],
        [[x + bw, y + bh]],
        [[x, y + bh]],
    ], dtype=np.float32)
    proj = cv2.perspectiveTransform(corners, inverse_matrix).reshape(-1, 2)
    if not np.all(np.isfinite(proj)):
        return None
    sx = hud_w / float(max(cam_w, 1))
    sy = hud_h / float(max(cam_h, 1))
    xs = proj[:, 0] * sx
    ys = proj[:, 1] * sy
    x1 = int(np.clip(np.floor(xs.min()), 0, hud_w - 1))
    y1 = int(np.clip(np.floor(ys.min()), 0, hud_h - 1))
    x2 = int(np.clip(np.ceil(xs.max()), 0, hud_w - 1))
    y2 = int(np.clip(np.ceil(ys.max()), 0, hud_h - 1))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def _state_badge_color(state_name):
    if state_name in ('STOP_AT_CROSSWALK',):
        return (40, 45, 200)       # crimson red
    if state_name in ('FOLLOW_SLOW_VEHICLE',):
        return (20, 130, 210)      # amber
    if state_name in ('OVERTAKE_LANE_CHANGE', 'AVOID_CONE_LANE_CHANGE'):
        return (195, 115, 25)      # crisp blue
    return (45, 145, 55)           # green


def render_hud(camera_bgr, preprocessed, perception, command, inverse_matrix, speed, fps):
    raw, enhanced = preprocessed['bev_raw'], preprocessed['bev_enhanced']
    overlay = np.zeros_like(raw)
    enhanced_annotated = enhanced.copy()
    h, w = camera_bgr.shape[:2]

    # 1. Lane corridor & boundary curves (prefer exact RoadModel concentric arcs
    #    over quadratic polynomials to eliminate curve misalignment and BEV-edge clipping)
    debug = perception.get('debug_overlays', {})
    left, right = perception.get('left_poly'), perception.get('right_poly')
    arc_pts = debug.get('lane_arc_points')
    cam_lane_overlay = None

    y_start = 0
    cw_bbox = debug.get('crosswalk_bbox')
    if perception.get('crosswalk_detected') and cw_bbox is not None and len(cw_bbox) == 4:
        cw_bottom = int(cw_bbox[1]) + int(cw_bbox[3])
        if 0 < cw_bottom < raw.shape[0] - 12:
            y_start = cw_bottom

    if arc_pts is not None and len(arc_pts.get('left', ())) >= 2 and len(arc_pts.get('right', ())) >= 2:
        l_bev = np.asarray(arc_pts['left'], dtype=np.float32)
        r_bev = np.asarray(arc_pts['right'], dtype=np.float32)
        # Terminate cleanly at crosswalk if detected
        if y_start > 0:
            keep = (l_bev[:, 1] >= y_start) & (r_bev[:, 1] >= y_start)
            l_bev, r_bev = l_bev[keep], r_bev[keep]
        if len(l_bev) >= 2:
            # Draw exact unclipped arc geometry on ENHANCED BEV (OpenCV clips cleanly to canvas)
            bev_poly = np.vstack([l_bev, r_bev[::-1]]).astype(np.int32)
            corridor_tint = enhanced_annotated.copy()
            cv2.fillPoly(corridor_tint, [bev_poly], (40, 150, 60))
            enhanced_annotated = cv2.addWeighted(enhanced_annotated, 0.78, corridor_tint, 0.22, 0)
            for curve_f in (l_bev, r_bev):
                cv2.polylines(enhanced_annotated, [curve_f.astype(np.int32)], False, (255, 235, 90), 3, cv2.LINE_AA)

            # Project exact unclipped BEV arcs directly into camera space via M_inv
            l_cam = cv2.perspectiveTransform(l_bev.reshape(-1, 1, 2), inverse_matrix).reshape(-1, 2)
            r_cam = cv2.perspectiveTransform(r_bev.reshape(-1, 1, 2), inverse_matrix).reshape(-1, 2)
            finite = np.isfinite(l_cam).all(axis=1) & np.isfinite(r_cam).all(axis=1)
            # Keep only points below horizon (y > 0) and within reasonable camera range
            in_front = finite & (l_cam[:, 1] >= 0) & (r_cam[:, 1] >= 0) & (l_cam[:, 1] <= h * 1.35) & (r_cam[:, 1] <= h * 1.35)
            l_cam, r_cam = l_cam[in_front], r_cam[in_front]
            if len(l_cam) >= 2:
                cam_lane_overlay = np.zeros_like(camera_bgr)
                cam_poly = np.vstack([l_cam, r_cam[::-1]]).astype(np.int32)
                cv2.fillPoly(cam_lane_overlay, [cam_poly], (0, 125, 45))
                for curve_c in (l_cam, r_cam):
                    cv2.polylines(cam_lane_overlay, [curve_c.astype(np.int32)], False, (255, 220, 40), 3, cv2.LINE_AA)
    elif left is not None and right is not None:
        y = np.arange(y_start, raw.shape[0])
        lx = np.clip(np.polyval(left, y), 0, raw.shape[1] - 1)
        rx = np.clip(np.polyval(right, y), 0, raw.shape[1] - 1)
        valid = rx > (lx + 8)
        if np.count_nonzero(valid) >= 2:
            yv, lxv, rxv = y[valid], lx[valid], rx[valid]
            polygon = np.vstack([np.column_stack((lxv, yv)), np.column_stack((rxv, yv))[::-1]]).astype(np.int32)
            cv2.fillPoly(overlay, [polygon], (0, 125, 45))
            corridor_tint = enhanced_annotated.copy()
            cv2.fillPoly(corridor_tint, [polygon], (40, 150, 60))
            enhanced_annotated = cv2.addWeighted(enhanced_annotated, 0.78, corridor_tint, 0.22, 0)
            for pts_x in (lxv, rxv):
                curve = np.column_stack((pts_x, yv)).astype(np.int32)
                cv2.polylines(overlay, [curve], False, (255, 220, 40), 3, cv2.LINE_AA)
                cv2.polylines(enhanced_annotated, [curve], False, (255, 235, 90), 3, cv2.LINE_AA)

    # 2. Hazard bounding boxes in BEV (projected to camera AND shown on Enhanced BEV)
    for key, color, thickness in (
        ('lead_vehicle_bbox', (40, 50, 255), 3),
        ('cone_bbox', (0, 140, 255), 4),
        ('crosswalk_bbox', (255, 220, 60), 3),
    ):
        bbox = debug.get(key)
        if bbox is not None and len(bbox) == 4:
            bx, by, bw, bh = map(int, bbox)
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), color, thickness)
            cv2.rectangle(enhanced_annotated, (bx, by), (bx + bw, by + bh), color, thickness)

    projected = cv2.warpPerspective(overlay, inverse_matrix, (w, h))
    if cam_lane_overlay is not None:
        # Combine direct-projected arc lane overlay with warped BEV hazard boxes
        projected = cv2.max(projected, cam_lane_overlay)
    view = cv2.addWeighted(camera_bgr, 1.0, projected, 0.55, 0)
    view = cv2.resize(view, (HUD_W, HUD_H), interpolation=cv2.INTER_LINEAR)

    # 3. Highlight detected orange cone on the main GUI with a thick high-visibility box
    cone_bbox = debug.get('cone_bbox')
    cone_dist = perception.get('cone_dist_m')
    if cone_bbox is not None and len(cone_bbox) == 4:
        proj_box = _project_bev_bbox_to_hud(cone_bbox, inverse_matrix, w, h, HUD_W, HUD_H)
        if proj_box is not None:
            x1, y1, x2, y2 = proj_box
            pad = 6
            rx1, ry1 = max(2, x1 - pad), max(60, y1 - pad)
            rx2, ry2 = min(HUD_W - 3, x2 + pad), min(HUD_H - 3, y2 + pad)
            # High-contrast dark halo + thick vivid orange rectangle
            cv2.rectangle(view, (rx1, ry1), (rx2, ry2), (15, 15, 15), 7, cv2.LINE_AA)
            cv2.rectangle(view, (rx1, ry1), (rx2, ry2), (0, 140, 255), 4, cv2.LINE_AA)
            cone_label = f'ORANGE CONE {cone_dist:.1f}m' if cone_dist is not None else 'ORANGE CONE'
            lbl_y = max(62, ry1 - 24)
            _draw_pill(view, rx1, lbl_y, cone_label, (0, 115, 245), (255, 255, 255), scale=0.45, pad_x=7, pad_y=4)

    # 4. Top Telemetry Bar (clean dark slate banner with crisp white typography)
    _blend_rect(view, 0, 0, HUD_W, 56, color=(18, 22, 28), alpha=0.84)
    cv2.line(view, (0, 56), (HUD_W, 56), (90, 105, 125), 1)

    divider = perception.get('divider_type', 'UNKNOWN')
    div_bg = (40, 145, 65) if divider == 'DASHED' else ((35, 55, 195) if divider == 'SOLID' else (90, 95, 105))

    x_cursor = _draw_pill(view, 12, 13, divider, div_bg, scale=0.46)

    cte_cm = float(perception.get('lane_body_offset_m',perception.get('lane_center_offset_m', 0.0))) * 100.0
    radius_m = float(perception.get('curvature_radius_m', 0.0))
    metrics_txt = f'SPD {speed:.2f} m/s   |   CTE {cte_cm:+.1f} cm   |   R {radius_m:.0f} m   |   {fps:.1f} FPS'
    cv2.putText(view, metrics_txt, (x_cursor + 18, 33), FONT_BODY, 0.52,
                (255, 255, 255), 1, cv2.LINE_AA)

    # 5. Right-side stacked BEV dock; leave the left-turn camera view clear.
    pw, ph, hdr_h = 248, 136, 22
    gap = 10
    dock_y = HUD_H - 2 * (ph + hdr_h) - gap - 10
    dock_x0 = HUD_W - pw - 10
    _blend_rect(view, dock_x0 - 4, dock_y - 4, dock_x0 + pw + 4, HUD_H - 6,
                color=(16, 19, 24), alpha=0.85)

    for idx, (title, img_bev, accent) in enumerate((
        ('RAW BEV', raw, (180, 190, 205)),
        ('ENHANCED BEV', enhanced_annotated, (120, 245, 175)),
    )):
        px = dock_x0
        py = dock_y + idx * (ph + hdr_h + gap)
        cv2.rectangle(view, (px, py), (px + pw, py + hdr_h), (28, 32, 40), -1)
        cv2.putText(view, title, (px + 8, py + 15), FONT_BODY, 0.43,
                    accent, 1, cv2.LINE_AA)
        tile = cv2.resize(img_bev, (pw, ph), interpolation=cv2.INTER_AREA)
        view[py + hdr_h:py + hdr_h + ph, px:px + pw] = tile
        cv2.rectangle(view, (px, py), (px + pw, py + hdr_h + ph), (105, 115, 130), 1)

    # 6. Lane/hazard card above the BEV tiles in the same right-side column.
    card_w, card_h = pw, 118
    cx1, cy1 = dock_x0, dock_y - card_h - gap
    _blend_rect(view, cx1, cy1, cx1 + card_w, cy1 + card_h, color=(18, 22, 28), alpha=0.85)
    cv2.rectangle(view, (cx1, cy1), (cx1 + card_w, cy1 + card_h), (105, 115, 130), 1)
    cv2.rectangle(view, (cx1, cy1), (cx1 + card_w, cy1 + 22), (30, 35, 44), -1)
    cv2.putText(view, 'PERCEPTION STATUS', (cx1 + 8, cy1 + 15), FONT_BODY, 0.42,
                (255, 235, 170), 1, cv2.LINE_AA)

    cur_lane = perception.get('current_lane', 'RIGHT')
    tgt_lane = getattr(command, 'target_lane', cur_lane)
    lead_d = perception.get('lead_vehicle_dist_m')
    cw_d = perception.get('crosswalk_dist_m')

    destination_blocked=perception.get('destination_blocked',False)
    lead_missing=getattr(command,'state','')=='FOLLOW_SLOW_VEHICLE' and not perception.get('lead_vehicle_detected')
    lead_label=(f"{perception.get('destination_lane','DEST')}: Occupied / yielding" if destination_blocked else
                f'LEAD:  {lead_d:.1f} m' if perception.get('lead_vehicle_detected') and lead_d is not None else
                'LEAD:  Unknown / braking' if lead_missing else 'LEAD:  Clear')
    lead_color=(0,210,255) if destination_blocked or lead_missing else ((90,110,255) if perception.get('lead_vehicle_detected') else (165,235,175))
    rows = [
        (f'LANE:  {cur_lane} -> {tgt_lane}', (255, 255, 255)),
        (lead_label,lead_color),
        (f'CONE:  {cone_dist:.1f} m' if perception.get('cone_detected') and cone_dist is not None else 'CONE:  Clear',
         (0, 165, 255) if perception.get('cone_detected') else (165, 235, 175)),
        (f'XWALK: {cw_d:.1f} m' if perception.get('crosswalk_detected') and cw_d is not None else 'XWALK: Clear',
         (255, 235, 140) if perception.get('crosswalk_detected') else (165, 235, 175)),
    ]
    for r_idx, (label, col) in enumerate(rows):
        cv2.putText(view, label, (cx1 + 10, cy1 + 42 + r_idx * 21), FONT_BODY, 0.45,
                    col, 1, cv2.LINE_AA)

    return view
