"""Track B (Mehmet) — Classical CV Lane Perception Module (Tasks B1, B2, B3).

Strictly traditional computer vision (OpenCV / NumPy only; no neural networks):
  - B1: Gap-preserving binary lane segmentation combining HLS/HSV white-lane
        thresholding with Sobel-X gradient magnitude gating.
  - B2: Fault-tolerant curved lane tracking with a structured three-line road
        model (inner line, divider, outer line as concentric arcs in metric
        ground coordinates): comb Hough voting tracked around the previous
        model with a wide re-search fallback, robust Gauss-Newton refinement,
        Kalman filtering, and metric lookahead/body offsets and curvature.
        Every line supports the geometry, so a dashed, unlit, foggy or
        vehicle-occluded boundary no longer loses lock.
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
    suppress_zebra=True,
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
    orange_cone = (hsv[..., 0] <= 23) & (s_ch >= 45) & (v_ch >= 50)
    white_color = (l_ch >= hls_l_min) & (s_ch <= hsv_s_max) & (v_ch >= hsv_v_min)
    yellow_color = (
        (hsv[..., 0] >= 24) & (hsv[..., 0] <= 38)
        & (s_ch >= 75) & (v_ch >= 110)
    )
    # Preserve narrow paint ridges in dim/foggy rows without admitting broad
    # headlight pools. The floor prevents low-contrast noise becoming a lane.
    ridge_floor = np.clip(np.percentile(ridge, 99, axis=1) * .25, 5, 20)[:, None]
    color_mask = (white_color | yellow_color) & (ridge >= ridge_floor) & (~orange_cone)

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
        & (ridge >= ridge_floor)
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
    for y1 in (range(top_cut, H, band_h // 2) if suppress_zebra else ()):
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
def _eval_poly(coeffs, y):
    return coeffs[0] * (y ** 2) + coeffs[1] * y + coeffs[2]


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

        near_profile = profile[-min(120, len(profile)):]
        near_runs = np.diff(np.r_[False, ~near_profile, False].astype(np.int8))
        starts = np.flatnonzero(near_runs == 1)
        ends = np.flatnonzero(near_runs == -1)
        near_max_gap = max((int(b-a) for a,b in zip(starts,ends)), default=0)
        # Only declare near_solid when the near window spans >1 full dash (~6 m)
        # so a single 4 m dash passing through a short valid strip cannot flicker SOLID.
        near_solid = len(near_profile) >= 110 and near_profile.mean() >= .85 and near_max_gap < self.min_gap_px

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
        if near_solid or (duty_cycle >= self.solid_min_duty and max_gap_px < self.min_gap_px):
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
            "near_gap_visible": bool(profile[-min(24,total_rows):].mean() < .1 and np.any(near_profile)),
        }
        return vote, metrics

    def update(self, mask, divider_poly, valid_mask=None):
        """Update asymmetric hysteresis voting buffer and return ('SOLID'|'DASHED', metrics)."""
        vote, metrics = self.analyze_frame(mask, divider_poly, valid_mask=valid_mask)
        if vote is None:
            # Unknown is not permission. Revoke stale DASHED immediately when
            # current evidence is missing (e.g. blank frame or lighting loss).
            self.reset()
        else:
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
                # Require majority SOLID and >=2 consecutive SOLID frames before
                # reverting from DASHED, preventing single-frame SOLID glitches
                # from wiping hysteresis and causing SOLID/DASHED flickering.
                recent_solid = n >= 2 and all(v == "SOLID" for v in list(self.votes)[-2:])
                if solid_votes > dashed_votes and recent_solid:
                    self.last_label = "SOLID"

        metrics["stable_label"] = self.last_label
        metrics["buffer_size"] = len(self.votes)
        return self.last_label, metrics


# ==========================================================================
# B2+. Structured three-line road model (comb Hough vote + Gauss-Newton fit)
# ==========================================================================
class RoadModel:
    """Concentric three-line road model in metric ground coordinates.

    Coordinates: X metres right of the camera axis, Y metres forward of the
    camera (the BEV bottom row is Y = ``near_m``). A reference arc leaves the
    camera ground point with heading ``psi`` (radians, positive to the right)
    and curvature ``kappa`` (1/m, positive curving left). Road lines are the
    concentric arcs at left offsets ``o - k*w`` for k = -1, 0, +1: the inner
    line, the divider and the outer line. Offsets of a circle are circles, so
    the three-line comb stays exact on the oval's tight bends.

    Fitting all three lines jointly keeps geometry when the divider is dashed,
    unlit at night, faded by fog or hidden by a vehicle. The comb vote makes an
    isolated non-lane edge (vehicle side, zebra bar) unable to capture the fit.
    """

    TEETH = (-1, 0, 1)

    def __init__(self, cal, near_m=5.0):
        self.cal = cal
        self.near_m = float(near_m)
        self.w = float(cal.lane_width_px * cal.xm_per_pix)

    # ---- coordinate conversion -------------------------------------------
    def to_metric(self, u, v):
        c = self.cal
        return ((np.asarray(u, np.float64) - c.bev_width / 2.0) * c.xm_per_pix,
                (c.bev_height - 1 - np.asarray(v, np.float64)) * c.ym_per_pix + self.near_m)

    def to_pixels(self, X, Y):
        c = self.cal
        return (np.asarray(X) / c.xm_per_pix + c.bev_width / 2.0,
                c.bev_height - 1 - (np.asarray(Y) - self.near_m) / c.ym_per_pix)

    @staticmethod
    def left_offset(X, Y, psi, kappa):
        """Exact signed distance (positive left) from the reference arc."""
        t = (np.sin(psi), np.cos(psi))
        a = -X * t[1] + Y * t[0]        # component along the left normal
        b = X * t[0] + Y * t[1]         # component along the tangent
        u = 2 * a - kappa * (a * a + b * b)
        return u / (1 + np.sqrt(np.maximum(1 - kappa * u, 1e-9)))

    def line_points(self, model, k, sigma):
        """Points of road line k along arc length ``sigma`` of the reference arc."""
        o, psi, kappa = model
        heading = psi - kappa * sigma
        if abs(kappa) < 1e-7:
            X = sigma * np.sin(psi) * np.ones_like(sigma)
            Y = sigma * np.cos(psi)
        else:
            X = (np.cos(heading) - np.cos(psi)) / kappa
            Y = (np.sin(psi) - np.sin(heading)) / kappa
        off = o - k * self.w
        return X - off * np.cos(heading), Y + off * np.sin(heading)

    def line_poly_px(self, model, k):
        """Quadratic x(y) in BEV pixels for road line k (shared contract)."""
        c = self.cal
        far = self.near_m + c.bev_height * c.ym_per_pix
        sigma = np.linspace(0.0, far * 1.6, 200)
        X, Y = self.line_points(model, k, sigma)
        u, v = self.to_pixels(X, Y)
        # Fit only the part visible in BEV (plus a small margin); metric
        # control quantities come from the exact arc model, not this poly.
        keep = (v >= -10) & (v <= c.bev_height + 40) & (u >= -0.75 * c.bev_width) & (u <= 1.75 * c.bev_width)
        if np.count_nonzero(keep) < 8:
            keep = (Y >= self.near_m - 2.0) & (Y <= far + 1.0)
        if np.count_nonzero(keep) < 3:
            keep = np.ones_like(Y, bool)
        return np.polyfit(v[keep], u[keep], 2)

    def lane_arc_points_px(self, model, kl, kr, n_samples=100, max_forward_m=14.0):
        """Exact concentric-arc (u, v) BEV polylines for left/right ego boundaries.

        Avoids quadratic u(v) approximation error and horizontal clipping on
        tight bends so GUI lane overlays align accurately with the painted road,
        capped to a crisp ``max_forward_m`` visual lookahead ahead of the camera.
        """
        c = self.cal
        far = self.near_m + c.bev_height * c.ym_per_pix
        max_y = min(far, float(max_forward_m))
        sigma = np.linspace(-min(3.0, self.near_m - 1.5), max_y * 1.15, n_samples)
        Xl, Yl = self.line_points(model, kl, sigma)
        Xr, Yr = self.line_points(model, kr, sigma)
        # Keep only arc samples ahead of the camera up to the visual lookahead cap
        keep = (Yl >= 1.8) & (Yr >= 1.8) & (Yl <= max_y) & (Yr <= max_y)
        if np.count_nonzero(keep) < 2:
            return None
        ul, vl = self.to_pixels(Xl[keep], Yl[keep])
        ur, vr = self.to_pixels(Xr[keep], Yr[keep])
        # Stop if Y stops increasing along the arc (past 90 deg on a tight bend)
        dy = np.diff(0.5 * (Yl[keep] + Yr[keep]))
        turnback = np.flatnonzero(dy <= 0.0)
        if len(turnback):
            cut = int(turnback[0]) + 1
            if cut >= 2:
                ul, vl = ul[:cut], vl[:cut]
                ur, vr = ur[:cut], vr[:cut]
        return {
            "left": np.column_stack((ul, vl)).astype(np.float32),
            "right": np.column_stack((ur, vr)).astype(np.float32),
        }

    def lateral(self, model, k, Y):
        """X of line k at forward distance Y (straight-line interpolation)."""
        far = max(float(np.max(Y)), self.near_m) * 1.8 + 5.0
        sigma = np.linspace(-8.0, far, 400)
        X, Yl = self.line_points(model, k, sigma)
        order = np.argsort(Yl)
        return np.interp(Y, Yl[order], X[order])

    # ---- comb Hough vote ---------------------------------------------------
    def comb_search(self, X, Y, psis, kappas, o_lo, o_hi, bin_m=0.08):
        if len(X) == 0:
            return None
        PS, KA = np.meshgrid(np.asarray(psis, float), np.asarray(kappas, float), indexing='ij')
        PS, KA = PS.ravel(), KA.ravel()
        s = self.left_offset(X[None, :], Y[None, :], PS[:, None], KA[:, None])
        lo = o_lo - self.w - 0.5
        nb = int(np.ceil((o_hi - o_lo + 2 * self.w + 1.0) / bin_m)) + 1
        idx = np.floor((s - lo) / bin_m).astype(np.int64)
        ok = (idx >= 0) & (idx < nb)
        flat = idx + np.arange(len(PS))[:, None] * nb
        hist = np.bincount(flat[ok], minlength=len(PS) * nb).reshape(len(PS), nb).astype(np.float64)
        hist = hist[:, :-2] + hist[:, 1:-1] + hist[:, 2:]   # +-1 bin tolerance
        tooth = int(round(self.w / bin_m))
        c0 = max(int(np.floor((o_lo - lo) / bin_m)) - 1, tooth)
        c1 = min(int(np.ceil((o_hi - lo) / bin_m)) - 1, hist.shape[1] - 1 - tooth)
        if c1 < c0:
            return None
        centers = np.arange(c0, c1 + 1)
        # Line k (to the right for k=+1) sits at left offset o - k*w.
        support = np.stack([hist[:, centers - k * tooth] for k in self.TEETH], axis=-1)
        score = np.sqrt(support).sum(axis=-1)
        best = np.unravel_index(int(np.argmax(score)), score.shape)
        o = lo + (centers[best[1]] + 1.5) * bin_m
        return (np.array([o, PS[best[0]], KA[best[0]]]), float(score[best]),
                support[best].astype(int).tolist())

    # ---- robust Gauss-Newton refinement ------------------------------------
    def residual(self, model, X, Y, k):
        return self.left_offset(X, Y, model[1], model[2]) - (model[0] - k * self.w)

    def refine(self, model, X, Y, tolerances=(0.45, 0.3, 0.22, 0.18), free=(0, 1, 2)):
        """Robust Gauss-Newton on the parameters listed in ``free``."""
        m = np.asarray(model, np.float64).copy()
        free = list(free)
        info = None
        for tol in tolerances:
            s = self.left_offset(X, Y, m[1], m[2])
            k = np.rint((m[0] - s) / self.w)
            inl = (np.abs(k) <= 1) & (np.abs(s - (m[0] - k * self.w)) < tol)
            if np.count_nonzero(inl) < 30:
                return None, None
            Xi, Yi, ki = X[inl], Y[inl], k[inl]
            counts = {t: int(np.count_nonzero(ki == t)) for t in self.TEETH}
            weight = np.array([1.0 / np.sqrt(counts[int(t)]) for t in ki])
            r = self.residual(m, Xi, Yi, ki)
            steps = (1e-3, 1e-4, 1e-5)
            J = np.empty((len(Xi), len(free)))
            for c, j in enumerate(free):
                d = np.zeros(3)
                d[j] = steps[j]
                J[:, c] = (self.residual(m + d, Xi, Yi, ki) - r) / steps[j]
            Jw, rw = J * weight[:, None], r * weight
            # Levenberg damping keeps short/occluded spans from bending wildly.
            reg = np.diag(np.array([0.0, 2.0, 4.0e4])[free]) * weight.sum() * 1e-3
            try:
                step = np.linalg.solve(Jw.T @ Jw + reg, -(Jw.T @ rw))
            except np.linalg.LinAlgError:
                return None, None
            m[free] = m[free] + step
            spans = {}
            for t in self.TEETH:
                ys = Yi[ki == t]
                spans[t] = float(ys.max() - ys.min()) if len(ys) > 5 else 0.0
            info = dict(inliers=int(len(Xi)), counts=counts, spans=spans,
                        rms=float(np.sqrt(np.mean(r * r))))
        return m, info


class RoadModelFilter:
    """Kalman filter for (divider offset, heading, curvature)."""

    def __init__(self):
        self.Q = np.diag([0.08 ** 2, 0.02 ** 2, 0.002 ** 2])
        self.R = np.diag([0.05 ** 2, 0.01 ** 2, 0.0015 ** 2])
        self.reset()

    def reset(self):
        self.x = None
        self.P = None

    def predict(self):
        if self.x is not None:
            self.P = self.P + self.Q
        return None if self.x is None else self.x.copy()

    def update(self, z, quality=1.0):
        z = np.asarray(z, np.float64)
        if self.x is None:
            self.x, self.P = z.copy(), self.R.copy()
            return self.x.copy()
        P = self.P + self.Q
        R = self.R / max(quality, 0.1)
        K = P @ np.linalg.inv(P + R)
        self.x = self.x + K @ (z - self.x)
        self.P = (np.eye(3) - K) @ P
        return self.x.copy()


# ==========================================================================
# Unified Lane Perception Class
# ==========================================================================
class LanePerception:
    """Stateful classical CV lane tracker and center-divider classifier.

    Lane geometry comes from :class:`RoadModel`: a comb Hough vote over the
    three painted road lines followed by robust Gauss-Newton refinement and a
    Kalman filter. Ego-lane boundaries are then selected from the tracked road
    using the externally coordinated lane identity.
    """

    def __init__(
        self,
        calibration=None,
        initial_lane="RIGHT",
        min_track_pixels=40,
        poly_margin=45,
        vote_window=7,
        near_m=5.0,
        max_predicted_frames=6,
    ):
        self.cal = calibration if calibration is not None else LaneCalibration()
        self.initial_lane = initial_lane
        self.min_track_pixels = int(min_track_pixels)
        self.poly_margin = int(poly_margin)
        self.near_m = float(near_m)
        self.max_predicted_frames = int(max_predicted_frames)
        self.model_filter = RoadModelFilter()
        self.divider_clf = DividerClassifier(vote_window=vote_window)
        self.reset()

    def reset(self):
        self.model_filter.reset()
        self.divider_clf.reset()
        self.road_model = None
        self.prev_left = None
        self.prev_right = None
        self.current_lane = self.initial_lane
        self.lost_frames = 0
        self.last_fit = {}
        self.last_profile = (None, None)
        self.line_polys = None

    def set_current_lane(self, lane_name):
        """Allow external lane-change coordination ('RIGHT' or 'LEFT').

        The road model is lane-agnostic, so a lane transfer only changes which
        two road lines bound the ego lane; tracking continuity is preserved.
        """
        if lane_name in ("RIGHT", "LEFT") and lane_name != self.current_lane:
            self.current_lane = lane_name
            self.divider_clf.reset()
            if self.road_model is not None:
                geo = self._geometry(self.cal)
                # Identity decides which visible line is the divider: it lies
                # left of a RIGHT-lane car and right of a LEFT-lane car. If the
                # tracked divider is on the wrong side, re-index by one lane.
                x_near = float(geo.lateral(self.road_model, 0, np.array([geo.near_m]))[0])
                shift = (-geo.w if lane_name == "LEFT" and x_near < 0 else
                         geo.w if lane_name == "RIGHT" and x_near > 0 else 0.0)
                if shift:
                    self.road_model = self.road_model + np.array([shift, 0.0, 0.0])
                    if self.model_filter.x is not None:
                        self.model_filter.x = self.model_filter.x + np.array([shift, 0.0, 0.0])
                self._publish_polys(geo)

    def ego_center_lateral(self, forward_m):
        """Metric lateral (positive right) of the ego-lane centre ``forward_m``
        metres ahead of the camera, from the arc model (None if lost).

        Accurate inside the BEV range (the 10 m steering lookahead). Values
        extrapolated behind the BEV, e.g. at the vehicle body, are less
        reliable where a straight meets a bend (one arc cannot fit both).
        """
        model = self.road_model
        if model is None:
            return None
        geo = self._geometry(self.cal)
        Y = np.array([float(forward_m)])
        kl, kr = self.ego_teeth()
        return float(0.5 * (geo.lateral(model, kl, Y)[0] + geo.lateral(model, kr, Y)[0]))

    def divider_profile(self, mask, visible, step_m=0.25, max_ahead_m=10.0):
        """1-D divider observation along the road for odometry integration.

        Returns (sigma_m, values) where sigma is arc length from the camera
        ground point and values are 1 (paint), 0 (visible asphalt gap) or -1
        (not observable: occluded, outside the view). Only the reliable near
        field (<= ``max_ahead_m`` beyond the BEV near plane) is reported.
        """
        if self.road_model is None:
            return None, None
        geo = self._geometry(self.cal)
        H, W = mask.shape
        o, psi, kappa = self.road_model
        sigma = np.arange(geo.near_m, geo.near_m + max_ahead_m, step_m)
        X, Y = geo.line_points(self.road_model, 0, sigma)
        heading = psi - kappa * sigma
        offsets = np.linspace(-0.3, 0.3, 7)
        Xs = X[:, None] + offsets[None, :] * np.cos(heading)[:, None]
        Ys = Y[:, None] - offsets[None, :] * np.sin(heading)[:, None]
        u, v = geo.to_pixels(Xs, Ys)
        u, v = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uc, vc = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
        paint = (mask[vc, uc] & inside).any(axis=1)
        seen = ((visible[vc, uc] > 0) & inside).mean(axis=1) >= 0.7
        values = np.where(paint, 1, np.where(seen, 0, -1)).astype(np.int8)
        return sigma, values

    def ego_teeth(self):
        return (0, 1) if self.current_lane == "RIGHT" else (-1, 0)

    def _geometry(self, cal):
        return RoadModel(cal, near_m=self.near_m)

    def _publish_polys(self, geo):
        # All three road lines (inner -1, divider 0, outer +1) in BEV pixels.
        # The adjacent lane must come from these, not from shifting an ego
        # boundary sideways: on a bend a horizontal shift drifts into the
        # other lane in the far field.
        self.line_polys = {k: geo.line_poly_px(self.road_model, k) for k in RoadModel.TEETH}
        kl, kr = self.ego_teeth()
        self.prev_left = self.line_polys[kl]
        self.prev_right = self.line_polys[kr]

    def _continuous(self, geo, model, prior, near_tol=0.6, far_tol=1.0):
        """Geometric continuity of the divider near the car (not raw params).

        Different (heading, curvature) pairs can describe the same visible
        road, e.g. where a bend meets a straight, so continuity is judged on
        the divider position at the near and middle BEV distances.
        """
        Y = np.array([geo.near_m, geo.near_m + 6.0])
        a = geo.lateral(model, 0, Y)
        b = geo.lateral(prior, 0, Y)
        return abs(a[0] - b[0]) < near_tol and abs(a[1] - b[1]) < far_tol

    def _sane(self, model, info):
        good_lines = sum(span >= 3.0 for span in info["spans"].values())
        info["good_lines"] = good_lines
        return (info["inliers"] >= max(40, self.min_track_pixels) and good_lines > 0
                and info["rms"] <= 0.14 and abs(model[2]) <= 0.09 and abs(model[1]) <= 0.8)

    def _global(self, geo, X, Y, lo, hi):
        coarse = geo.comb_search(X, Y, np.linspace(-0.6, 0.6, 41), np.linspace(-0.07, 0.07, 19),
                                 lo, hi, bin_m=0.12)
        if coarse is None:
            return None, None
        m0 = coarse[0]
        found = geo.comb_search(X, Y, m0[1] + np.linspace(-0.03, 0.03, 7),
                                m0[2] + np.linspace(-0.006, 0.006, 7), lo, hi)
        if found is None:
            return None, None
        return geo.refine(found[0], X, Y)

    def _measure(self, geo, X, Y):
        """Return (model, info, mode) from the current frame or (None, info, mode)."""
        prior = self.road_model
        info = None
        if prior is not None:
            psis = prior[1] + np.linspace(-0.06, 0.06, 9)
            kappas = prior[2] + np.linspace(-0.008, 0.008, 9)
            found = geo.comb_search(X, Y, psis, kappas, prior[0] - 0.7, prior[0] + 0.7)
            if found is not None and found[1] > 0:
                model, info = geo.refine(found[0], X, Y)
                if model is not None and self._sane(model, info) and self._continuous(geo, model, prior):
                    return model, info, "poly"
            # Local tracking failed: re-search all headings/curvatures, but
            # keep the tracked lane position so identity cannot jump a lane.
            model, info2 = self._global(geo, X, Y, prior[0] - 1.2, prior[0] + 1.2)
            info = info2 or info
            if model is not None and self._sane(model, info2) and self._continuous(geo, model, prior, 0.8, 1.6):
                return model, info2, "sliding_window"
            return None, info, "poly"
        side = 1.0 if self.current_lane == "RIGHT" else -1.0
        lo, hi = sorted((side * 0.3, side * (geo.w - 0.2)))
        model, info = self._global(geo, X, Y, lo, hi)
        if model is None or not self._sane(model, info):
            return None, info, "sliding_window"
        return model, info, "sliding_window"

    def process(self, bev_enhanced, valid_mask=None, current_lane=None, exclude_mask=None,
                paint_mask=None):
        """Run B1 + B2 + B3 on BGR bev_enhanced and return a LaneResult.

        ``exclude_mask`` marks BEV pixels that are not visible road (vehicle
        occlusion, zebra paint). They neither vote for lane geometry nor count
        as divider gaps.
        """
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
        geo = self._geometry(cal)

        # B1: Gap-preserving binary lane mask (occluders removed)
        mask = (segment_lanes(bev_enhanced, valid_mask=valid_mask) if paint_mask is None
                else paint_mask.copy())
        if exclude_mask is not None:
            mask &= ~exclude_mask.astype(bool)
        yy, xx = np.nonzero(mask)
        if len(xx) > 2500:
            pick = np.linspace(0, len(xx) - 1, 2500).astype(np.int64)
            yy, xx = yy[pick], xx[pick]
        X, Y = geo.to_metric(xx, yy)

        # B2: comb vote + robust refinement + Kalman filter
        measurement, info, mode = self._measure(geo, X, Y)
        self.last_fit = info or {}
        if measurement is not None:
            quality = min(1.0, info["inliers"] / 300.0) * (0.6 + 0.2 * info["good_lines"])
            if mode == "sliding_window":
                # A re-search may switch between equivalent (heading,
                # curvature) descriptions; never average across them.
                self.model_filter.reset()
            self.road_model = self.model_filter.update(measurement, quality)
            self.lost_frames = 0
            # A fit supported by one painted line is a structural fallback.
            tracking_mode = "single_fallback" if info["good_lines"] < 2 else mode
        else:
            self.lost_frames += 1
            if self.road_model is not None and self.lost_frames <= self.max_predicted_frames:
                self.road_model = self.model_filter.predict()
                tracking_mode = "single_fallback"
            else:
                self.model_filter.reset()
                self.road_model = None
                tracking_mode = "lost"

        if self.road_model is not None:
            self._publish_polys(geo)
            left_out = [float(v) for v in self.prev_left]
            right_out = [float(v) for v in self.prev_right]
            offset_m, radius_m = compute_geometry(self.prev_left, self.prev_right, cal)
            kappa = abs(float(self.road_model[2]))
            radius_m = 10000.0 if kappa < 1e-4 else min(10000.0, 1.0 / kappa)
            divider_poly = geo.line_poly_px(self.road_model, 0)
            # Ego boundary inlier pixels (debug overlays / HUD only)
            s = geo.left_offset(X, Y, self.road_model[1], self.road_model[2])
            kk = np.rint((self.road_model[0] - s) / geo.w)
            near = np.abs(s - (self.road_model[0] - kk * geo.w)) < 0.25
            kl, kr = self.ego_teeth()
            lsel, rsel = near & (kk == kl), near & (kk == kr)
            left_pixels, right_pixels = (xx[lsel], yy[lsel]), (xx[rsel], yy[rsel])
        else:
            self.prev_left = self.prev_right = None
            self.line_polys = None
            left_out = right_out = divider_poly = None
            offset_m, radius_m = 0.0, 10000.0
            empty = np.array([], dtype=np.int64)
            left_pixels = right_pixels = (empty, empty)

        # B3: Strict center-divider sampling on visible (non-occluded) rows only
        clf_valid = valid_mask
        if exclude_mask is not None:
            base = (np.full((H, W), 255, np.uint8) if valid_mask is None
                    else (valid_mask > 0).astype(np.uint8) * 255)
            hidden = cv2.dilate(exclude_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            base[hidden] = 0
            clf_valid = base
        divider_type, divider_metrics = self.divider_clf.update(
            mask, divider_poly, valid_mask=clf_valid
        )
        visible = (np.full((H, W), 255, np.uint8) if clf_valid is None else clf_valid)
        self.last_profile = self.divider_profile(mask, visible) if self.road_model is not None else (None, None)
        divider_metrics["road_model"] = (None if self.road_model is None else
                                         [round(float(v), 5) for v in self.road_model])
        divider_metrics["geometry_predicted"] = bool(self.road_model is not None and self.lost_frames > 0)

        return LaneResult(
            left_poly=left_out,
            right_poly=right_out,
            lane_center_offset_m=offset_m,
            curvature_radius_m=radius_m,
            divider_type=divider_type,
            current_lane=self.current_lane,
            binary_mask=mask,
            left_pixels=left_pixels,
            right_pixels=right_pixels,
            tracking_mode=tracking_mode,
            divider_metrics=divider_metrics,
        )
