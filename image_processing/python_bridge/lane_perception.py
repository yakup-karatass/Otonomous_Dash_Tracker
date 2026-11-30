"""Track B (Mehmet) — Classical CV Lane Perception Module (Tasks B1, B2, B3).

Strictly traditional computer vision (OpenCV / NumPy only; no neural networks):
  - B1: Gap-preserving binary lane segmentation combining HLS/HSV white-lane
        thresholding with Sobel-X gradient magnitude gating.
  - B2: Fault-tolerant curved lane tracking with search-around-previous-poly,
        automatic histogram-seeded Sliding Window fallback, single-boundary
        fallback synthesis, 2nd-order polynomial fitting, per-boundary linear
        Kalman filtering, and metric CTE / curvature radius computation.
  - B3: Strict center-divider Solid vs. Dashed classifier using 1D vertical
        run-length / dark-gap transition analysis, vertical duty cycle,
        connected component counting, and a majority-voting hysteresis buffer.
"""
from collections import deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np


@dataclass
class LaneCalibration:
    """BEV calibration constants shared with Yakup's preprocessing stage."""
    bev_width: int = 640
    bev_height: int = 360
    lane_width_px: float = 320.0
    xm_per_pix: float = 3.7 / 320.0
    ym_per_pix: float = 30.0 / 360.0


@dataclass
class LaneResult:
    left_poly: list | None
    right_poly: list | None
    lane_center_offset_m: float
    curvature_radius_m: float
    divider_type: str               # "DASHED" | "SOLID"
    current_lane: str               # "RIGHT" | "LEFT"
    binary_mask: np.ndarray
    left_pixels: tuple[np.ndarray, np.ndarray]
    right_pixels: tuple[np.ndarray, np.ndarray]
    tracking_mode: str              # "poly" | "sliding_window" | "single_fallback" | "lost"
    divider_metrics: dict = field(default_factory=dict)


class PolyKalmanFilter:
    """3-state linear Kalman filter smoothing 2nd-order polynomial [a, b, c]."""

    def __init__(self, process_noise=(1e-8, 1e-4, 2.0),
                 measurement_noise=(5e-7, 2e-3, 18.0)):
        self.Q = np.diag(np.asarray(process_noise, dtype=np.float64))
        self.R = np.diag(np.asarray(measurement_noise, dtype=np.float64))
        self.I = np.eye(3, dtype=np.float64)
        self.reset()

    def reset(self):
        self.x = None
        self.P = None

    def update(self, measurement):
        """Update with measured [a, b, c] (or None for prediction-only step)."""
        if measurement is None:
            if self.x is None:
                return None
            self.P = self.P + self.Q
            return self.x.copy()

        z = np.asarray(measurement, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(z)):
            return self.x.copy() if self.x is not None else None

        if self.x is None:
            self.x = z.copy()
            self.P = self.R.copy()
            return self.x.copy()

        # Predict (constant polynomial model: F = I)
        P_pred = self.P + self.Q
        # Update (H = I)
        S = P_pred + self.R
        K = P_pred @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.x)
        self.P = (self.I - K) @ P_pred
        return self.x.copy()


# ==========================================================================
# B1. Binary Lane Segmentation (Gap-Preserving)
# ==========================================================================
def segment_lanes(
    bev_enhanced,
    valid_mask=None,
    hls_l_min=175,
    hsv_s_max=70,
    hsv_v_min=165,
    sobel_x_min=30,
    top_crop_frac=0.03,
):
    """Produce a crisp, gap-preserving boolean lane mask from BGR bev_enhanced.

    Combines HLS/HSV white-lane thresholding with Sobel-X gradient magnitude
    gating. Deliberately avoids vertical morphological closing so consecutive
    dashes are never merged into a false solid line.
    """
    H, W = bev_enhanced.shape[:2]
    hls = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HLS)
    hsv = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HSV)
    l_ch = hls[..., 1]
    s_ch = hsv[..., 1]
    v_ch = hsv[..., 2]

    # Adaptive white floor so slightly dimmer asphalt/lighting still segments cleanly
    if valid_mask is None:
        valid = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2GRAY) > 5
    else:
        valid = valid_mask.astype(bool)

    # Erode valid region horizontally so black warp-border edges don't trigger Sobel-X
    valid_inner = cv2.erode(
        valid.astype(np.uint8),
        np.ones((1, 15), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=1,
    ) > 0

    # Local asphalt contrast guard: reject uniform bright off-road regions / sky
    gray = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)
    ridge = np.zeros_like(smooth)
    for d in (8, 16):
        if W > 2 * d:
            left_diff = smooth[:, d:-d] - smooth[:, :-2 * d]
            right_diff = smooth[:, d:-d] - smooth[:, 2 * d:]
            r = np.minimum(left_diff, right_diff)
            np.maximum(ridge[:, d:-d], r, out=ridge[:, d:-d])

    # 1) HLS/HSV white lane mask (+ yellow lane paint fallback, excluding orange cones)
    orange_cone = (hsv[..., 0] <= 23) & (s_ch >= 100) & (v_ch >= 80)
    white_color = (l_ch >= hls_l_min) & (s_ch <= hsv_s_max) & (v_ch >= hsv_v_min)
    yellow_color = (
        (hsv[..., 0] >= 24) & (hsv[..., 0] <= 38)
        & (s_ch >= 75) & (v_ch >= 110)
    )
    color_mask = (white_color | yellow_color) & (ridge >= 20) & (~orange_cone)

    # 2) Sobel-X gradient magnitude (highlights vertical/curved lane edges)
    sobelx = np.abs(cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3))
    sx_max = float(sobelx.max())
    if sx_max > 1e-3:
        sobel_scaled = (255.0 * sobelx / sx_max).astype(np.uint8)
    else:
        sobel_scaled = np.zeros((H, W), dtype=np.uint8)
    # Require Sobel-X edges to lie on bright, low-saturation or yellow paint (never orange cones)
    grad_mask = (
        (sobel_scaled >= sobel_x_min)
        & (ridge >= 18)
        & ((s_ch <= 85) | yellow_color)
        & (~orange_cone)
    )

    combined = (color_mask | grad_mask) & valid_inner
    top_cut = int(round(top_crop_frac * H))
    if top_cut > 0:
        combined[:top_cut] = False

    # Light noise removal ONLY (2x2 open preserves narrow inter-dash gaps)
    mask = cv2.morphologyEx(
        combined.astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8),
    ) > 0

    # Suppress densely packed zebra crosswalk bands (>= 5 closely spaced stripes)
    # while NEVER touching normal 3-line two-lane roads (outer + divider + outer).
    band_h = 24
    for y1 in range(top_cut, H, band_h // 2):
        y2 = min(H, y1 + band_h)
        band = mask[y1:y2]
        col_fill = band.mean(axis=0) >= 0.35
        transitions = np.diff(col_fill.astype(np.int8), prepend=0, append=0)
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        stripes = [(int(s), int(e)) for s, e in zip(starts, ends) if 5 <= (e - s) <= 75]
        if len(stripes) >= 5:
            centers = [0.5 * (s + e) for s, e in stripes]
            mean_spacing = float(np.mean(np.diff(centers)))
            if mean_spacing <= 75.0:
                inner_lo = stripes[0][0]
                inner_hi = stripes[-1][1]
                mask[y1:y2, inner_lo:inner_hi] = False

    return mask


# ==========================================================================
# B2. Polynomial Fitting & Fault-Tolerant Tracking Helpers
# ==========================================================================
def fit_poly(x, y, min_points=25, min_y_span=25):
    """Fit x(y) = a*y^2 + b*y + c, returning np.ndarray(3) or None."""
    if len(x) < min_points or len(x) != len(y):
        return None
    if int(np.max(y) - np.min(y)) < min_y_span:
        return None
    try:
        coeffs = np.polyfit(y.astype(np.float64), x.astype(np.float64), 2)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return coeffs if np.all(np.isfinite(coeffs)) else None


def _eval_poly(coeffs, y):
    return coeffs[0] * (y ** 2) + coeffs[1] * y + coeffs[2]


def _poly_pair_sane(left_c, right_c, H, expected_width_px,
                    min_ratio=0.55, max_ratio=1.55):
    """Verify fitted left/right boundaries maintain plausible lane width."""
    if left_c is None or right_c is None:
        return False
    for y_eval in (H - 1, H // 2):
        w = float(_eval_poly(right_c, y_eval) - _eval_poly(left_c, y_eval))
        if w < min_ratio * expected_width_px or w > max_ratio * expected_width_px:
            return False
    return True


def _search_around_poly(nonzero_x, nonzero_y, left_poly, right_poly, margin=45):
    """Fast frame-to-frame pixel search within ±margin of previous polynomials."""
    lx_pred = _eval_poly(left_poly, nonzero_y)
    rx_pred = _eval_poly(right_poly, nonzero_y)
    left_inds = np.abs(nonzero_x - lx_pred) < margin
    right_inds = np.abs(nonzero_x - rx_pred) < margin
    # Resolve any overlap cleanly by assigning to the closer boundary
    both = left_inds & right_inds
    if np.any(both):
        closer_left = np.abs(nonzero_x[both] - lx_pred[both]) <= np.abs(nonzero_x[both] - rx_pred[both])
        both_idx = np.flatnonzero(both)
        left_inds[both_idx[~closer_left]] = False
        right_inds[both_idx[closer_left]] = False
    return (
        nonzero_x[left_inds], nonzero_y[left_inds],
        nonzero_x[right_inds], nonzero_y[right_inds],
    )


def _sliding_window_search(mask, expected_width_px, n_windows=9, margin=48, minpix=15):
    """Full histogram-seeded Sliding Window search across the BEV mask."""
    H, W = mask.shape[:2]
    mid = W // 2
    hist = mask[H // 3:].sum(axis=0)
    full_hist = mask.sum(axis=0)

    half_w = expected_width_px / 2.0
    band = max(45, int(expected_width_px * 0.35))
    l_lo = max(0, int(mid - half_w - band))
    l_hi = min(mid, int(mid - half_w + band))
    r_lo = max(mid, int(mid + half_w - band))
    r_hi = min(W, int(mid + half_w + band))

    l_slice = hist[l_lo:l_hi] if l_hi > l_lo else hist[:mid]
    if l_slice.size and l_slice.max() == 0:
        l_slice = full_hist[l_lo:l_hi] if l_hi > l_lo else full_hist[:mid]
    r_slice = hist[r_lo:r_hi] if r_hi > r_lo else hist[mid:]
    if r_slice.size and r_slice.max() == 0:
        r_slice = full_hist[r_lo:r_hi] if r_hi > r_lo else full_hist[mid:]

    if l_slice.size and l_slice.max() > 0:
        xl = int(np.argmax(l_slice)) + (l_lo if l_hi > l_lo else 0)
    else:
        xl = int(max(0, mid - half_w))

    if r_slice.size and r_slice.max() > 0:
        xr = int(np.argmax(r_slice)) + (r_lo if r_hi > r_lo else mid)
    else:
        xr = int(min(W - 1, mid + half_w))

    win_h = max(1, H // n_windows)
    yy, xx = np.nonzero(mask)
    left_mask = np.zeros(yy.shape, dtype=bool)
    right_mask = np.zeros(yy.shape, dtype=bool)

    for k in range(n_windows):
        y_low = H - (k + 1) * win_h
        y_high = H - k * win_h
        in_y = (yy >= y_low) & (yy < y_high)
        in_l = in_y & (np.abs(xx - xl) < margin)
        in_r = in_y & (np.abs(xx - xr) < margin)
        left_mask |= in_l
        right_mask |= in_r
        if in_l.sum() >= minpix:
            xl = int(xx[in_l].mean())
        if in_r.sum() >= minpix:
            xr = int(xx[in_r].mean())

    return xx[left_mask], yy[left_mask], xx[right_mask], yy[right_mask]


def compute_geometry(left_poly, right_poly, cal: LaneCalibration):
    """Compute metric lateral offset (CTE) and curvature radius from polynomials."""
    H, W = cal.bev_height, cal.bev_width
    y_eval = float(H - 1)
    lx = float(_eval_poly(left_poly, y_eval))
    rx = float(_eval_poly(right_poly, y_eval))
    lane_center_px = 0.5 * (lx + rx)
    offset_m = (lane_center_px - (W / 2.0)) * cal.xm_per_pix

    center_poly = 0.5 * (np.asarray(left_poly, dtype=np.float64) +
                         np.asarray(right_poly, dtype=np.float64))
    a_m = center_poly[0] * cal.xm_per_pix / (cal.ym_per_pix ** 2)
    b_m = center_poly[1] * cal.xm_per_pix / cal.ym_per_pix
    y_m = y_eval * cal.ym_per_pix
    if abs(a_m) < 1e-9:
        radius_m = 10000.0
    else:
        radius_m = min(10000.0, ((1.0 + (2.0 * a_m * y_m + b_m) ** 2) ** 1.5) / abs(2.0 * a_m))
    return float(offset_m), float(radius_m)


# ==========================================================================
# B3. Gap-Based Solid vs. Dashed Center-Line Classifier
# ==========================================================================
class DividerClassifier:
    """Strict center-divider Solid vs. Dashed classifier with majority voting.

    Samples a narrow curved strip strictly along the center-divider polynomial
    (never the outer shoulder line), projects it to a 1D vertical binary
    profile over *valid* (in-FOV) BEV rows only, and classifies via:
      1. Explicit dark-gap transitions (white -> black -> white) & max gap length
      2. Vertical duty cycle (fill ratio over valid rows only)
      3. Connected component count along the divider strip
      4. Asymmetric temporal hysteresis buffer (prevents false DASHED on solid)
    """

    def __init__(
        self,
        vote_window=9,
        strip_half_width=14,
        min_gap_px=28,
        solid_min_duty=0.80,
        dashed_min_duty=0.15,
        dashed_max_duty=0.76,
        min_component_area=30,
        min_valid_rows=80,
        solid_to_dashed_ratio=0.75,
        top_crop_frac=0.05,
    ):
        self.vote_window = int(vote_window)
        self.strip_half_width = int(strip_half_width)
        self.min_gap_px = int(min_gap_px)
        self.solid_min_duty = float(solid_min_duty)
        self.dashed_min_duty = float(dashed_min_duty)
        self.dashed_max_duty = float(dashed_max_duty)
        self.min_component_area = int(min_component_area)
        self.min_valid_rows = int(min_valid_rows)
        self.solid_to_dashed_ratio = float(solid_to_dashed_ratio)
        self.top_crop_frac = float(top_crop_frac)
        self.reset()

    def reset(self):
        self.votes = deque(maxlen=self.vote_window)
        self.last_label = "SOLID"

    def _extract_divider_strip(self, mask, divider_poly, valid_mask=None):
        """Extract straightened (span_h, 2*half_w+1) strip and per-row validity."""
        H, W = mask.shape[:2]
        y_start = int(round(self.top_crop_frac * H))
        ys = np.arange(y_start, H, dtype=np.int32)
        span_h = len(ys)
        strip_w = 2 * self.strip_half_width + 1
        if span_h <= 0:
            return np.zeros((1, strip_w), dtype=np.uint8), np.zeros(1, dtype=bool)

        cx = np.rint(_eval_poly(divider_poly, ys.astype(np.float64))).astype(np.int32)
        offsets = np.arange(-self.strip_half_width, self.strip_half_width + 1, dtype=np.int32)
        xs = cx[:, None] + offsets[None, :]
        in_bounds = (xs >= 0) & (xs < W)
        xs_clipped = np.clip(xs, 0, W - 1)
        strip = mask[ys[:, None], xs_clipped] & in_bounds

        if valid_mask is not None:
            valid_bool = valid_mask > 0
            valid_strip = valid_bool[ys[:, None], xs_clipped] & in_bounds
            valid_rows = valid_strip.mean(axis=1) >= 0.5
        else:
            valid_rows = in_bounds.mean(axis=1) >= 0.5

        return strip.astype(np.uint8), valid_rows

    def analyze_frame(self, mask, divider_poly, valid_mask=None):
        """Analyze one frame's center-divider strip and return (vote, metrics)."""
        if divider_poly is None:
            return None, {"duty_cycle": 0.0, "max_gap_px": 0, "gap_count": 0, "components": 0}

        strip, valid_rows = self._extract_divider_strip(mask, divider_poly, valid_mask=valid_mask)
        if int(np.count_nonzero(valid_rows)) < self.min_valid_rows:
            return None, {"duty_cycle": 0.0, "max_gap_px": 0, "gap_count": 0, "components": 0}

        # Restrict analysis strictly to in-FOV valid rows so warp padding never
        # lowers duty_cycle and causes a solid line to look dashed.
        strip_valid = strip[valid_rows]
        profile = strip_valid.any(axis=1)
        total_rows = int(len(profile))
        if total_rows == 0 or not np.any(profile):
            return None, {"duty_cycle": 0.0, "max_gap_px": 0, "gap_count": 0, "components": 0}

        duty_cycle = float(profile.mean())

        # 1) Explicit white -> black -> white internal dark-gap measurement,
        #    plus leading/trailing valid asphalt gaps for a single isolated dash.
        on_rows = np.flatnonzero(profile)
        first, last = int(on_rows[0]), int(on_rows[-1])
        leading_gap = first
        trailing_gap = (total_rows - 1) - last
        max_gap_px = 0
        gap_count = 0
        run = 0
        for is_white in profile[first + 1:last]:
            if not is_white:
                run += 1
            else:
                if run > max_gap_px:
                    max_gap_px = run
                if run >= self.min_gap_px:
                    gap_count += 1
                run = 0
        if run > max_gap_px:
            max_gap_px = run
        if run >= self.min_gap_px:
            gap_count += 1

        # 2) Connected components on the valid straightened divider strip
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(strip_valid, connectivity=8)
        valid_components = 0
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= self.min_component_area:
                valid_components += 1

        # 3) Classification rule (strictly requires explicit large dark gap(s) for DASHED):
        #    A solid line with no gap >= min_gap_px is NEVER classified as DASHED,
        #    even if partially cropped by warp padding or a small seam/shadow.
        isolated_dash = (
            leading_gap >= self.min_gap_px
            and trailing_gap >= self.min_gap_px
            and duty_cycle <= 0.45
        )
        if duty_cycle >= self.solid_min_duty and max_gap_px < self.min_gap_px:
            vote = "SOLID"
        elif (
            max_gap_px >= self.min_gap_px
            and self.dashed_min_duty <= duty_cycle <= self.dashed_max_duty
        ) or (
            valid_components >= 2 and max_gap_px >= self.min_gap_px and duty_cycle <= 0.80
        ) or isolated_dash:
            vote = "DASHED"
        else:
            # Conservative fail-safe: no clear inter-dash gap -> SOLID
            vote = "SOLID"

        metrics = {
            "duty_cycle": round(duty_cycle, 3),
            "max_gap_px": int(max_gap_px),
            "gap_count": int(gap_count),
            "components": int(valid_components),
            "frame_vote": vote,
        }
        return vote, metrics

    def update(self, mask, divider_poly, valid_mask=None):
        """Update asymmetric hysteresis voting buffer and return ('SOLID'|'DASHED', metrics)."""
        vote, metrics = self.analyze_frame(mask, divider_poly, valid_mask=valid_mask)
        if vote is not None:
            self.votes.append(vote)
            n = len(self.votes)
            dashed_votes = sum(1 for v in self.votes if v == "DASHED")
            solid_votes = n - dashed_votes
            dashed_ratio = dashed_votes / n

            if self.last_label == "SOLID":
                # Require strong sustained consensus to leave SOLID (prevents
                # intermittent noise on a solid line from triggering an overtake).
                recent_dashed = n >= 3 and all(v == "DASHED" for v in list(self.votes)[-3:])
                if (n < 3 and dashed_votes == n) or (
                    n >= 3 and dashed_ratio >= self.solid_to_dashed_ratio and recent_dashed
                ):
                    self.last_label = "DASHED"
            else:
                # Switch back to conservative SOLID as soon as SOLID reaches majority.
                if solid_votes > dashed_votes:
                    self.last_label = "SOLID"

        metrics["stable_label"] = self.last_label
        metrics["buffer_size"] = len(self.votes)
        return self.last_label, metrics


# ==========================================================================
# Unified Lane Perception Class
# ==========================================================================
class LanePerception:
    """Stateful classical CV lane tracker and center-divider classifier."""

    def __init__(
        self,
        calibration=None,
        initial_lane="RIGHT",
        min_track_pixels=40,
        poly_margin=45,
        vote_window=7,
    ):
        self.cal = calibration if calibration is not None else LaneCalibration()
        self.initial_lane = initial_lane
        self.min_track_pixels = int(min_track_pixels)
        self.poly_margin = int(poly_margin)
        self.kf_left = PolyKalmanFilter()
        self.kf_right = PolyKalmanFilter()
        self.divider_clf = DividerClassifier(vote_window=vote_window)
        self.reset()

    def reset(self):
        self.kf_left.reset()
        self.kf_right.reset()
        self.divider_clf.reset()
        self.prev_left = None
        self.prev_right = None
        self.current_lane = self.initial_lane
        self.lost_frames = 0

    def set_current_lane(self, lane_name):
        """Allow external lane-change coordination ('RIGHT' or 'LEFT')."""
        if lane_name in ("RIGHT", "LEFT"):
            if lane_name != self.current_lane:
                self.current_lane = lane_name
                self.divider_clf.reset()

    def process(self, bev_enhanced, valid_mask=None, current_lane=None):
        """Run B1 + B2 + B3 on BGR bev_enhanced and return a LaneResult."""
        if current_lane is not None:
            self.set_current_lane(current_lane)

        H, W = bev_enhanced.shape[:2]
        if H != self.cal.bev_height or W != self.cal.bev_width:
            cal = LaneCalibration(
                bev_width=W,
                bev_height=H,
                lane_width_px=self.cal.lane_width_px * (W / self.cal.bev_width),
                xm_per_pix=self.cal.xm_per_pix * (self.cal.bev_width / W),
                ym_per_pix=self.cal.ym_per_pix * (self.cal.bev_height / H),
            )
        else:
            cal = self.cal

        # B1: Gap-preserving binary lane mask
        mask = segment_lanes(bev_enhanced, valid_mask=valid_mask)
        yy, xx = np.nonzero(mask)

        # B2: Search-around-previous-poly with automatic Sliding Window fallback
        tracking_mode = "sliding_window"
        lx = ly = rx = ry = np.array([], dtype=np.int64)
        cL = cR = None

        if self.prev_left is not None and self.prev_right is not None and len(xx) > 0:
            lx_p, ly_p, rx_p, ry_p = _search_around_poly(
                xx, yy, self.prev_left, self.prev_right, margin=self.poly_margin
            )
            if len(lx_p) >= self.min_track_pixels and len(rx_p) >= self.min_track_pixels:
                cL_p = fit_poly(lx_p, ly_p)
                cR_p = fit_poly(rx_p, ry_p)
                if _poly_pair_sane(cL_p, cR_p, H, cal.lane_width_px):
                    lx, ly, rx, ry = lx_p, ly_p, rx_p, ry_p
                    cL, cR = cL_p, cR_p
                    tracking_mode = "poly"
            elif len(lx_p) >= self.min_track_pixels or len(rx_p) >= self.min_track_pixels:
                # Keep the observed boundary's temporal identity when the other
                # is occluded. Restarting sliding windows around image center
                # can relabel the outer border as the divider during a turn.
                if len(lx_p) >= self.min_track_pixels:
                    cL = fit_poly(lx_p, ly_p)
                    lx, ly = lx_p, ly_p
                else:
                    cR = fit_poly(rx_p, ry_p)
                    rx, ry = rx_p, ry_p
                if cL is not None or cR is not None:
                    tracking_mode = "single_fallback"

        if tracking_mode == "sliding_window":
            lx, ly, rx, ry = _sliding_window_search(mask, cal.lane_width_px)
            cL = fit_poly(lx, ly)
            cR = fit_poly(rx, ry)
            if cL is not None and cR is not None and not _poly_pair_sane(cL, cR, H, cal.lane_width_px):
                # Keep whichever side has stronger pixel support and let single-boundary fallback recover
                if len(lx) >= len(rx):
                    cR = None
                else:
                    cL = None

        # Single-boundary fallback synthesis
        shift = np.array([0.0, 0.0, cal.lane_width_px], dtype=np.float64)
        if cL is not None and cR is None:
            cR = cL + shift
            tracking_mode = "single_fallback"
        elif cR is not None and cL is None:
            cL = cR - shift
            tracking_mode = "single_fallback"

        # Kalman filter smoothing
        if cL is not None and cR is not None:
            self.lost_frames = 0
            filt_l = self.kf_left.update(cL)
            filt_r = self.kf_right.update(cR)
            self.prev_left = filt_l
            self.prev_right = filt_r
        else:
            self.lost_frames += 1
            if self.lost_frames <= 5 and self.prev_left is not None and self.prev_right is not None:
                filt_l = self.kf_left.update(None)
                filt_r = self.kf_right.update(None)
                tracking_mode = "single_fallback"
            else:
                self.prev_left = None
                self.prev_right = None
                self.kf_left.reset()
                self.kf_right.reset()
                filt_l = None
                filt_r = None
                tracking_mode = "lost"

        if filt_l is not None and filt_r is not None:
            offset_m, radius_m = compute_geometry(filt_l, filt_r, cal)
            left_out = [float(v) for v in filt_l]
            right_out = [float(v) for v in filt_r]
        else:
            offset_m, radius_m = 0.0, 10000.0
            left_out, right_out = None, None

        # B3: Strict center-divider sampling (left boundary in RIGHT lane, right boundary in LEFT lane)
        divider_poly = filt_l if self.current_lane == "RIGHT" else filt_r
        divider_type, divider_metrics = self.divider_clf.update(
            mask, divider_poly, valid_mask=valid_mask
        )

        return LaneResult(
            left_poly=left_out,
            right_poly=right_out,
            lane_center_offset_m=offset_m,
            curvature_radius_m=radius_m,
            divider_type=divider_type,
            current_lane=self.current_lane,
            binary_mask=mask,
            left_pixels=(lx, ly),
            right_pixels=(rx, ry),
            tracking_mode=tracking_mode,
            divider_metrics=divider_metrics,
        )
