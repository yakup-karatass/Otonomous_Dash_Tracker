"""Track B (Mehmet) — Classical CV Perception Pipeline Orchestrator.

Consumes Yakup's PreprocessedFrame (Contract 1) and outputs PerceptionState
(Contract 2) for Yakup's FSM controller and inverse-BEV HUD.

Strictly traditional CV (OpenCV / NumPy only; no neural networks).
"""
import time

import numpy as np

from lane_perception import LaneCalibration, LanePerception
from obstacle_perception import ObstaclePerception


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
    ):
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
        )
        self.obstacle_perception = ObstaclePerception(ym_per_pix=self.calibration.ym_per_pix)
        self._prev_crosswalk_band = None

    def reset(self):
        """Reset all stateful filters, tracking history, and voting buffers."""
        self.lane_perception.reset()
        self._prev_crosswalk_band = None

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

        # Mask only the detected zebra crosswalk row band from lane fitting so
        # closed-loop tracking continues smoothly on unoccluded road rows below it.
        H, W = bev_enhanced.shape[:2]
        lane_valid = valid_mask
        if self._prev_crosswalk_band is not None:
            y_lo, y_hi = self._prev_crosswalk_band
            if (H - y_hi) >= 70:
                if lane_valid is None:
                    lane_valid = np.full((H, W), 255, dtype=np.uint8)
                else:
                    lane_valid = lane_valid.copy()
                lane_valid[y_lo:y_hi, :] = 0

        lane_res = self.lane_perception.process(
            bev_enhanced, valid_mask=lane_valid, current_lane=current_lane
        )
        obs_res = self.obstacle_perception.process(
            bev_enhanced, left_poly=lane_res.left_poly, right_poly=lane_res.right_poly
        )

        cw_bbox = obs_res.debug_overlays.get("crosswalk_bbox")
        if obs_res.crosswalk_detected and cw_bbox is not None and len(cw_bbox) == 4:
            by, bh = int(cw_bbox[1]), int(cw_bbox[3])
            self._prev_crosswalk_band = (max(0, by - 6), min(H, by + bh + 6))
        else:
            self._prev_crosswalk_band = None

        latency_ms = (time.perf_counter() - t0) * 1000.0

        debug_overlays = dict(obs_res.debug_overlays)
        debug_overlays.update({
            "tracking_mode": lane_res.tracking_mode,
            "divider_metrics": lane_res.divider_metrics,
            "lane_mask_pixels": int(lane_res.binary_mask.sum()),
            "left_pixel_count": int(len(lane_res.left_pixels[0])),
            "right_pixel_count": int(len(lane_res.right_pixels[0])),
            "perception_latency_ms": round(latency_ms, 2),
        })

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
