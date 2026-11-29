"""Inverse-BEV visualization and measured frame metrics."""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np


class MetricsLogger:
    def __init__(self):
        self.started = time.monotonic()
        self.samples = []

    def record(self, offset_m, latency_ms):
        if np.isfinite(offset_m) and np.isfinite(latency_ms):
            self.samples.append((time.monotonic(), abs(float(offset_m))*100, float(latency_ms)))

    def export(self, directory, transitions=()):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        elapsed = max(time.monotonic() - self.started, 1e-6)
        cte = [s[1] for s in self.samples]
        latency = [s[2] for s in self.samples]
        report = {'frames': len(cte), 'duration_s': elapsed,
                  'mean_cte_cm': float(np.mean(cte)) if cte else None,
                  'max_cte_cm': max(cte) if cte else None,
                  'average_fps': len(cte)/elapsed,
                  'mean_frame_latency_ms': float(np.mean(latency)) if latency else None,
                  'transitions': list(transitions)}
        (directory/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        with (directory/'frames.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['monotonic_s', 'absolute_cte_cm', 'processing_latency_ms'])
            writer.writerows(self.samples)
        return report


def render_hud(camera_bgr, preprocessed, perception, command, inverse_matrix, speed, fps):
    raw, enhanced = preprocessed['bev_raw'], preprocessed['bev_enhanced']
    overlay = np.zeros_like(raw)
    left, right = perception.get('left_poly'), perception.get('right_poly')
    if left is not None and right is not None:
        y = np.arange(raw.shape[0])
        lx = np.clip(np.polyval(left, y), 0, raw.shape[1]-1)
        rx = np.clip(np.polyval(right, y), 0, raw.shape[1]-1)
        polygon = np.vstack([np.column_stack((lx, y)), np.column_stack((rx, y))[::-1]]).astype(np.int32)
        cv2.fillPoly(overlay, [polygon], (0, 100, 0))
        for x in (lx, rx):
            cv2.polylines(overlay, [np.column_stack((x,y)).astype(np.int32)], False, (0,255,255), 2)
    debug=perception.get('debug_overlays', {})
    for key,color in (('lead_vehicle_bbox',(0,0,255)),('cone_bbox',(0,128,255)),('crosswalk_bbox',(255,255,0))):
        bbox=debug.get(key)
        if bbox is not None and len(bbox)==4:
            x,y,bw,bh=map(int,bbox)
            cv2.rectangle(overlay,(x,y),(x+bw,y+bh),color,2)
    h,w = camera_bgr.shape[:2]
    projected = cv2.warpPerspective(overlay, inverse_matrix, (w,h))
    view = cv2.addWeighted(camera_bgr, 1., projected, .5, 0)
    view = cv2.resize(view, (960,540))
    text = f'{command.state}  {perception.get("divider_type", "UNKNOWN")}  {speed:.2f}m/s  {fps:.1f}FPS'
    cv2.putText(view,text,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
    cv2.putText(view,f'CTE {perception.get("lane_center_offset_m",0)*100:.1f}cm  R {perception.get("curvature_radius_m",0):.1f}m',(10,48),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
    for i, (name, image) in enumerate((('Raw BEV',raw),('Enhanced BEV',enhanced))):
        panel = cv2.resize(image,(240,135))
        cv2.putText(panel,name,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1)
        view[405:540,i*240:(i+1)*240] = panel
    return view
