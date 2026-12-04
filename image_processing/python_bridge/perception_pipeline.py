"""Track B (Mehmet) — Classical CV Perception Pipeline Orchestrator.

Consumes Yakup's PreprocessedFrame (Contract 1) and outputs PerceptionState
(Contract 2) for Yakup's FSM controller and inverse-BEV HUD.

Strictly traditional CV (OpenCV / NumPy only; no neural networks).
"""
import time

import cv2

import numpy as np

from lane_perception import LaneCalibration, LanePerception, segment_lanes
from obstacle_perception import ObstaclePerception, rectify_road, find_zebra_rows


class PerceptionPipeline:
    """Orchestrates lane_perception + obstacle_perception -> PerceptionState."""

    def __init__(
        self,
        bev_width=640,
        bev_height=360,
        lane_width_px=320.0,
        xm_per_pix=3.7 / 320.0,
        ym_per_pix=30.0 / 360.0,
        initial_lane="RIGHT",
        vote_window=7,
        camera_hfov_rad=1.5,
        camera_near_m=5.0,
        camera_forward_m=0.88,
        lookahead_m=10.0,
    ):
        self.camera_forward_m = float(camera_forward_m)
        self.last_occlusion = None
        self.last_paint = None
        self.last_zebra = None
        self.lookahead_m = float(lookahead_m)
        self.calibration = LaneCalibration(
            bev_width=int(bev_width),
            bev_height=int(bev_height),
            lane_width_px=float(lane_width_px),
            xm_per_pix=float(xm_per_pix),
            ym_per_pix=float(ym_per_pix),
        )
        self.lane_perception = LanePerception(
            calibration=self.calibration,
            initial_lane=initial_lane,
            vote_window=vote_window,
            near_m=camera_near_m,
        )
        self.obstacle_perception = ObstaclePerception(ym_per_pix=self.calibration.ym_per_pix, xm_per_pix=self.calibration.xm_per_pix, camera_hfov_rad=camera_hfov_rad, camera_near_m=camera_near_m)

    def vehicle_exclusion(self):
        """BEV mask that must not be read as a generic vehicle: the warped red
        car silhouette (ranged by its camera cue) and the zebra crossing."""
        if self.last_occlusion is None:
            return None
        mask = self.last_occlusion.copy()
        if self.last_zebra is not None:
            mask |= self.last_zebra
        return mask

    def _find_zebra(self, bev, paint, hsv, hls, valid, occlusion, model):
        """Lane-aligned zebra detection; returns dict(mask, distance, box) or None."""
        H, W = paint.shape
        tracker = self.lane_perception
        white = paint | ((hls[..., 1] >= 175) & (hsv[..., 1] <= 65) & (hsv[..., 2] >= 170))
        white &= (valid > 0) & ~occlusion
        if model is None:
            return None
        geo = tracker._geometry(tracker.cal)
        map_x, map_y, normal, forward = rectify_road(geo, model, (H, W))
        visible = ((valid > 0) & ~occlusion).astype(np.uint8)
        rect_visible = cv2.remap(visible, map_x, map_y, cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        rect_white = cv2.remap(white.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        # Illumination-independent stripe evidence: a white top-hat with a
        # structuring element wider than a stripe removes the bars and keeps
        # the asphalt, so (image - opening) isolates paint in dim night rows,
        # far foggy rows and the headlight pool alike. The threshold follows
        # each row's own maximum, i.e. the distance-dependent illumination.
        gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY)
        rect_gray = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        width = int(round(1.3 / tracker.cal.xm_per_pix)) | 1
        tophat = cv2.morphologyEx(rect_gray, cv2.MORPH_TOPHAT, np.ones((1, width), np.uint8))
        tophat[~rect_visible] = 0
        row_max = cv2.dilate(tophat.max(axis=1).astype(np.float32)[:, None], np.ones((21, 1), np.uint8)).ravel()
        threshold = np.maximum(14.0, 0.4 * row_max)[:, None]
        rect_white |= (tophat >= threshold) & (tophat >= 14)
        band = find_zebra_rows(rect_white, rect_visible, normal, geo.w, tracker.cal.ym_per_pix)
        if band is None:
            return None
        r_lo, r_hi, c_lo, c_hi = band
        pad = int(round(0.6 / tracker.cal.ym_per_pix))
        rows = slice(max(0, r_lo - pad), min(len(forward), r_hi + pad + 1))
        cols = np.abs(normal) < geo.w + 0.3
        us = np.rint(map_x[rows][:, cols]).astype(np.int64).ravel()
        vs = np.rint(map_y[rows][:, cols]).astype(np.int64).ravel()
        inside = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        mask = np.zeros((H, W), np.uint8)
        mask[vs[inside], us[inside]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        lane_center = geo.w / 2 * (1 if tracker.current_lane == "RIGHT" else -1)
        j = int(np.argmin(np.abs(normal - lane_center)))
        near_v = float(map_y[r_hi, j])
        distance = max(0.0, (H - 1 - near_v) * tracker.cal.ym_per_pix)
        ys, xs = np.nonzero(mask)
        box = None if len(xs) == 0 else (int(xs.min()), int(ys.min()),
                                         int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        return dict(mask=mask, distance=distance, box=box)

    def reset(self):
        """Reset all stateful filters, tracking history, and voting buffers."""
        self.lane_perception.reset()

    def set_current_lane(self, lane_name):
        """Inform perception of active ego lane ('RIGHT' or 'LEFT')."""
        self.lane_perception.set_current_lane(lane_name)

    def process(self, preprocessed_frame, valid_mask=None, current_lane=None):
        """Process a PreprocessedFrame dict (or BGR ndarray) -> PerceptionState dict.

        Contract 1 input:
            {"bev_raw": np.ndarray, "bev_enhanced": np.ndarray}  (or raw BGR ndarray)

        Contract 2 output:
            {
                "left_poly": [a, b, c] | None,
                "right_poly": [a, b, c] | None,
                "lane_center_offset_m": float,
                "curvature_radius_m": float,
                "divider_type": "DASHED" | "SOLID",
                "current_lane": "RIGHT" | "LEFT",
                "lead_vehicle_detected": bool,
                "lead_vehicle_dist_m": float | None,
                "cone_detected": bool,
                "cone_dist_m": float | None,
                "crosswalk_detected": bool,
                "crosswalk_dist_m": float | None,
                "debug_overlays": dict,
            }
        """
        t0 = time.perf_counter()
        if isinstance(preprocessed_frame, dict):
            if "bev_enhanced" not in preprocessed_frame:
                raise KeyError("PreprocessedFrame must contain 'bev_enhanced'")
            bev_enhanced = preprocessed_frame["bev_enhanced"]
        else:
            bev_enhanced = preprocessed_frame

        if not isinstance(bev_enhanced, np.ndarray) or bev_enhanced.ndim != 3:
            raise ValueError("bev_enhanced must be a 3-channel BGR numpy ndarray")

        H, W = bev_enhanced.shape[:2]
        tracker = self.lane_perception
        obstacles = self.obstacle_perception
        frame = preprocessed_frame if isinstance(preprocessed_frame, dict) else {}
        valid = (np.full((H, W), 255, np.uint8) if valid_mask is None
                 else valid_mask.astype(np.uint8))

        # 1) Vehicles hide the road behind them. Warp their camera silhouettes
        #    into BEV so a car's stretched body never votes for lane geometry
        #    and is never read as a "gap" in the divider.
        occlusion = np.zeros((H, W), bool)
        camera = frame.get('camera_bgr')
        homography = frame.get('homography')
        if camera is not None and homography is not None:
            silhouette = obstacles.camera_vehicle_silhouette(camera)
            if silhouette.any():
                occlusion = cv2.warpPerspective(silhouette, homography, (W, H),
                                                flags=cv2.INTER_NEAREST) > 0
                occlusion = cv2.dilate(occlusion.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        # 2) Zebra paint must be removed before fitting lanes, otherwise its
        #    bars corrupt the polynomials used to find that same crosswalk.
        hsv = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HSV)
        hls = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HLS)
        paint = segment_lanes(bev_enhanced, valid_mask=valid_mask, suppress_zebra=tracker.road_model is None)
        zebra = self._find_zebra(bev_enhanced, paint, hsv, hls, valid, occlusion, tracker.road_model)
        exclude = occlusion | (zebra['mask'] if zebra else np.zeros((H, W), bool))

        lane_res = tracker.process(
            bev_enhanced, valid_mask=valid_mask, current_lane=current_lane,
            exclude_mask=exclude, paint_mask=paint,
        )
        if tracker.road_model is not None:
            # Publish only evidence aligned with this frame's road model; the
            # pre-fit pass (previous model) serves solely to mask lane votes.
            zebra = self._find_zebra(bev_enhanced, paint, hsv, hls, valid, occlusion, tracker.road_model)
        obs_res = obstacles.process(
            bev_enhanced, left_poly=lane_res.left_poly, right_poly=lane_res.right_poly,
            color_bgr=frame.get("bev_raw"),
            crosswalk=None if tracker.road_model is None else (zebra or {}),
            occlusion=occlusion, paint=paint, vehicle_exclude=occlusion,
            hsv=hsv, hls=hls,
        )

        if camera is not None:
            # Our lead only if its centre is inside our lane: a car beside us in
            # the adjacent lane (e.g. the one being overtaken) is not a lead.
            found,distance,box=obstacles.detect_camera_lead(
                camera,bev_enhanced.shape,lane_res.left_poly,lane_res.right_poly,centre_inside_m=.3)
            if found:
                obs_res.lead_vehicle_detected=True
                obs_res.lead_vehicle_dist_m=distance
                obs_res.debug_overlays['lead_vehicle_bbox']=list(box)
                obs_res.debug_overlays['lead_vehicle_method']='camera_red_width'

        latency_ms = (time.perf_counter() - t0) * 1000.0

        debug_overlays = dict(obs_res.debug_overlays)
        if lane_res.left_poly is not None:
            # The road model is already a body-consistent geometric fit.
            debug_overlays['body_reference_polys'] = [lane_res.left_poly, lane_res.right_poly]
        debug_overlays['occlusion_pixels'] = int(occlusion.sum())
        if tracker.line_polys is not None:
            debug_overlays['road_line_polys'] = {str(k): [float(v) for v in poly]
                                                 for k, poly in tracker.line_polys.items()}
        if tracker.road_model is not None:
            geo = tracker._geometry(tracker.cal)
            kl, kr = tracker.ego_teeth()
            arc_pts = geo.lane_arc_points_px(tracker.road_model, kl, kr)
            if arc_pts is not None:
                debug_overlays['lane_arc_points'] = {
                    'left': arc_pts['left'].tolist(),
                    'right': arc_pts['right'].tolist(),
                }
        self.last_occlusion = occlusion
        # Non-vehicle structure for other detectors (e.g. the destination-lane
        # check): road paint, and the zebra region when one was found.
        self.last_paint = paint
        self.last_zebra = zebra['mask'] if zebra else None
        debug_overlays.update({
            "tracking_mode": lane_res.tracking_mode,
            "divider_metrics": lane_res.divider_metrics,
            "lane_mask_pixels": int(lane_res.binary_mask.sum()),
            "left_pixel_count": int(len(lane_res.left_pixels[0])),
            "right_pixel_count": int(len(lane_res.right_pixels[0])),
            "perception_latency_ms": round(latency_ms, 2),
        })

        # Control geometry straight from the metric arc model: ego-lane centre
        # at the pure-pursuit lookahead and at the vehicle body (base_link).
        lookahead = tracker.ego_center_lateral(self.lookahead_m - self.camera_forward_m)
        body = tracker.ego_center_lateral(-self.camera_forward_m)

        sigma, values = tracker.last_profile
        if sigma is not None:
            # Arc-length positions are relative to base_link for odometry use.
            debug_overlays["divider_profile"] = {
                "start_m": round(float(sigma[0]) + self.camera_forward_m, 3),
                "step_m": round(float(sigma[1] - sigma[0]), 4),
                "values": values.tolist(),
            }
        debug_overlays["geometry_predicted"] = lane_res.divider_metrics.get("geometry_predicted", False)
        debug_overlays["lookahead_lateral_m"] = lookahead
        debug_overlays["lane_body_offset_m"] = body
        return {
            "left_poly": lane_res.left_poly,
            "right_poly": lane_res.right_poly,
            "lane_center_offset_m": lane_res.lane_center_offset_m,
            "curvature_radius_m": lane_res.curvature_radius_m,
            "divider_type": lane_res.divider_type,
            "current_lane": lane_res.current_lane,
            "lead_vehicle_detected": obs_res.lead_vehicle_detected,
            "lead_vehicle_dist_m": obs_res.lead_vehicle_dist_m,
            "cone_detected": obs_res.cone_detected,
            "cone_dist_m": obs_res.cone_dist_m,
            "crosswalk_detected": obs_res.crosswalk_detected,
            "crosswalk_dist_m": obs_res.crosswalk_dist_m,
            "debug_overlays": debug_overlays,
        }
