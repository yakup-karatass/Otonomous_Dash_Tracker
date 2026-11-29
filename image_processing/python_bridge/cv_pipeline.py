"""
cv_pipeline.py  --  OpenCV / NumPy lane-processing pipeline.

Stages (same as the former process_frame_pipeline.m):
  1 ipm_transform        frame -> bird's-eye view (homography)
  2 low_level_enhance    day / night / fog diagnosis, CLAHE (+ dehaze for fog)
  3 lane_extraction      colour threshold + sliding window -> lane pixels
  4 LaneController       2nd-order fit, smoothing, curvature, PID, throttle
  5 hud_overlay          corridor + text (debug only)

Usage:
    pipe = LanePipeline()
    steer, thr, R, off, cond, ms, tgt = pipe.process(rgb_frame, speed, dt)
    pipe.reset()          # when the vehicle / simulation is reset
"""
import math
import time
from functools import lru_cache

import cv2
import numpy as np

cv2.setNumThreads(2)

BEV_H, BEV_W = 360, 640


# ==========================================================================
# 1. Inverse perspective mapping
# ==========================================================================
def ipm_transform(frame):
    """Apply a normalized, forward-camera homography.

    The source trapezoid is expressed as fractions of the incoming image, so
    this works with the Gazebo camera at any supported resolution.  Tune the
    four values in ``_ipm_matrix`` if the mounted camera is changed.
    Returns (bev, M) where M maps camera -> bird's-eye view.
    """
    h, w = frame.shape[:2]
    M = _ipm_matrix(h, w)
    bev = cv2.warpPerspective(frame, M, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)
    return bev, M


@lru_cache(maxsize=4)
def _ipm_matrix(h, w):
    # This camera's road occupies the lower portion of the image. Keep the
    # source polygon below the horizon so bright sky cannot masquerade as lane.
    # Order: lower-left, lower-right, upper-right, upper-left.
    src = np.float32([
        [0.00 * w, 0.58 * h], [1.00 * w, 0.58 * h],
        [0.70 * w, 0.25 * h], [0.30 * w, 0.25 * h],
    ])
    dst = np.float32([[160, BEV_H], [480, BEV_H], [480, 0], [160, 0]])
    return cv2.getPerspectiveTransform(src, dst)


# ==========================================================================
# 2. Lighting diagnosis + enhancement
# ==========================================================================
T_NIGHT_VMEAN = 60
T_FOG_VSTD = 65
T_FOG_VMEAN = 110
T_FOG_DARKCH = 0.35
CLIP_NIGHT, CLIP_DAY = 3.0, 1.5
MAX_GAIN = 8.0

_clahe = {}


def _get_clahe(clip):
    if clip not in _clahe:
        _clahe[clip] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return _clahe[clip]


def _fast_dehaze(img):
    """Dark Channel Prior at 0.5x resolution, then bilinear upsample."""
    small = img[::2, ::2]
    f = small.astype(np.float32) / 255.0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dark = cv2.erode(f.min(axis=2), k)
    # atmospheric light: mean colour of the brightest 0.1 % dark-channel pixels
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = np.maximum(f.reshape(-1, 3)[idx].mean(axis=0), 0.1)
    t = 1.0 - 0.95 * cv2.erode((f / A).min(axis=2), k)
    t = cv2.GaussianBlur(t, (0, 0), 3)                 # cheap refinement
    t = np.clip(t, 0.15, 1.0)[..., None]
    out = np.clip((f - A) / t + A, 0, 1)
    out = (out * 255).astype(np.uint8)
    return cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def _clahe_luma(img, clip):
    """CLAHE on half-res luma, applied back as a hue-preserving colour gain."""
    Y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    Yc = _get_clahe(clip).apply(np.ascontiguousarray(Y[::2, ::2]))
    Yc = cv2.resize(Yc, (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
    gain = np.minimum(Yc.astype(np.float32) / np.maximum(Y, 1), MAX_GAIN)
    return np.clip(img * gain[..., None], 0, 255).astype(np.uint8)


def low_level_enhance(bev_rgb):
    """Returns (enhanced_rgb, condition) with condition in day|night|fog."""
    thumb = bev_rgb[::4, ::4]
    V = thumb.max(axis=2)
    v_mean, v_std = float(V.mean()), float(V.std())
    dark_mean = float(cv2.erode(thumb.min(axis=2), np.ones((3, 3), np.uint8)).mean()) / 255.0

    if v_mean < T_NIGHT_VMEAN:
        cond = "night"
    elif v_std < T_FOG_VSTD and v_mean > T_FOG_VMEAN and dark_mean > T_FOG_DARKCH:
        cond = "fog"
    else:
        cond = "day"

    img, clip = bev_rgb, CLIP_DAY
    if cond == "night":
        clip = CLIP_NIGHT
    elif cond == "fog":
        img = _fast_dehaze(img)
    return _clahe_luma(img, clip), cond


# ==========================================================================
# 3. Lane extraction & temporal marking classification
# ==========================================================================
class MarkingClassifier:
    """Temporal Solid vs. Dashed road-marking classifier with hysteresis.

    Accumulates per-frame vertical coverage and internal-gap evidence over a
    sliding window so that a single missing segment, brief occlusion, or
    glare/noise frame cannot flip a confirmed label.
    """

    def __init__(self, window=15, solid_to_dashed_ratio=0.70,
                 dashed_to_solid_ratio=0.60, min_confirm_frames=5,
                 max_miss_frames=10):
        self.window = window
        self.solid_to_dashed_ratio = solid_to_dashed_ratio
        self.dashed_to_solid_ratio = dashed_to_solid_ratio
        self.min_confirm_frames = min_confirm_frames
        self.max_miss_frames = max_miss_frames
        self.reset()

    def reset(self):
        self.history = []          # recent valid frame votes ("Solid" | "Dashed")
        self.miss_streak = 0
        self.label = "Unknown"

    def update(self, frame_vote):
        """Update temporal state with a single-frame vote ('Solid', 'Dashed', or None)."""
        if frame_vote is None:
            self.miss_streak += 1
            if self.miss_streak >= self.max_miss_frames or not self.history:
                self.label = "Unknown"
            elif self.label == "Dashed" and self.miss_streak >= self.min_confirm_frames:
                # Fail-safe: never retain Dashed through sustained dropout.
                self.label = "Unknown"
            return self.label

        self.miss_streak = 0
        self.history.append(frame_vote)
        if len(self.history) > self.window:
            self.history.pop(0)

        n = len(self.history)
        dashed_count = self.history.count("Dashed")
        solid_count = self.history.count("Solid")
        dashed_ratio = dashed_count / n
        solid_ratio = solid_count / n

        if self.label == "Unknown":
            # Cold start: adopt initial evidence immediately, then stabilize.
            self.label = frame_vote
        elif self.label == "Solid":
            # Require sustained dashed evidence (and last 3 frames dashed) to leave Solid.
            recent_dashed = n >= 3 and all(v == "Dashed" for v in self.history[-3:])
            if n >= self.min_confirm_frames and dashed_ratio >= self.solid_to_dashed_ratio and recent_dashed:
                self.label = "Dashed"
        elif self.label == "Dashed":
            # Transition back to conservative Solid once sustained solid evidence arrives.
            recent_solid = n >= 2 and all(v == "Solid" for v in self.history[-2:])
            if n >= 3 and solid_ratio >= self.dashed_to_solid_ratio and recent_solid:
                self.label = "Solid"

        return self.label


_default_classifier = MarkingClassifier()


def reset_lane_classifier():
    """Reset the module-level temporal marking classifier."""
    _default_classifier.reset()


def _boundary_continuity(ys, H, top_cut, min_gap_rows=6):
    """Return (row_coverage, internal_gaps) for a boundary's y-coordinates, or None."""
    if len(ys) < 25:
        return None
    span = H - top_cut
    if span <= 0:
        return None
    occ = np.bincount(np.clip(ys, 0, H - 1), minlength=H)[top_cut:] > 0
    occupied_rows = np.flatnonzero(occ)
    if len(occupied_rows) == 0:
        return None

    row_coverage = float(occ.mean())
    first, last = int(occupied_rows[0]), int(occupied_rows[-1])
    # Count contiguous unoccupied row runs of length >= min_gap_rows strictly
    # between the first and last occupied row.
    internal_gaps = 0
    gap_len = 0
    for is_on in occ[first + 1:last]:
        if not is_on:
            gap_len += 1
        else:
            if gap_len >= min_gap_rows:
                internal_gaps += 1
            gap_len = 0
    if gap_len >= min_gap_rows:
        internal_gaps += 1
    return row_coverage, internal_gaps


def _classify_frame_markings(ly, ry, H, top_cut):
    """Classify a single BEV frame's lane markings as 'Solid', 'Dashed', or None."""
    stats = []
    for ys in (ly, ry):
        st = _boundary_continuity(ys, H, top_cut)
        if st is not None:
            stats.append(st)
    if not stats:
        return None

    side_votes = []
    for coverage, gaps in stats:
        if coverage >= 0.80 and gaps == 0:
            side_votes.append("Solid")
        elif (coverage < 0.74 and gaps >= 1) or coverage < 0.55:
            side_votes.append("Dashed")
        else:
            # Ambiguous (e.g. high coverage with 1 small occlusion gap): lean conservative Solid.
            side_votes.append("Solid")

    if "Solid" in side_votes and "Dashed" in side_votes:
        # Conservative tie-break when only one side appears broken.
        return "Solid"
    return side_votes[0]


def _pick_ego_peak(hist, prefer_high_x, min_peak=12, rel_thresh=0.25):
    """Pick the strong histogram peak closest to the ego-lane centerline."""
    peak_val = int(hist.max()) if len(hist) else 0
    if peak_val == 0:
        return 0, 0
    thresh = max(min_peak, int(peak_val * rel_thresh))
    # Smooth slightly with a 9-px boxcar so split peaks merge cleanly.
    kernel = np.ones(9, dtype=np.float32) / 9.0
    sm = np.convolve(hist.astype(np.float32), kernel, mode="same")
    # Find contiguous intervals above threshold.
    above = hist >= thresh
    if not np.any(above):
        idx = int(np.argmax(hist))
        return idx, peak_val
    # Group contiguous runs separated by <= 15 px
    xs = np.flatnonzero(above)
    clusters = [[xs[0], xs[0]]]
    for x in xs[1:]:
        if x - clusters[-1][1] <= 18:
            clusters[-1][1] = x
        else:
            clusters.append([x, x])
    chosen = clusters[-1] if prefer_high_x else clusters[0]
    lo, hi = chosen[0], chosen[1] + 1
    best_x = lo + int(np.argmax(sm[lo:hi]))
    return best_x, int(hist[best_x])


def lane_extraction(img, cond="day", road_support=None,
                    expected_lane_width_px=None, classifier=None):
    """Extract lane boundary pixels and temporally classified marking type.

    Uses a multi-scale horizontal ridge detector (brighter than both left and
    right asphalt neighbors) combined with white/yellow HSV gating so wide
    bright off-road regions and glare blobs are rejected while thin markings
    remain visible across day, night, and fog.

    Returns (lx, ly, rx, ry, lane_type, mask).
    """
    H, W = img.shape[:2]
    top_cut = round(0.05 * H)

    # 1. Color gating: white (low saturation) or yellow road paint
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    color_ok = (s_ch <= 95) | ((h_ch >= 15) & (h_ch <= 38) & (s_ch >= 55))

    # 2. Bidirectional symmetric horizontal ridge response (rejects step edges & wide glare)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.int16)
    ridge = np.zeros_like(smooth)
    for d in (8, 14):
        if W > 2 * d:
            left_diff = smooth[:, d:-d] - smooth[:, :-2 * d]
            right_diff = smooth[:, d:-d] - smooth[:, 2 * d:]
            asym = np.abs(smooth[:, :-2 * d] - smooth[:, 2 * d:])
            r = np.minimum(left_diff, right_diff)
            r[asym > 60] = 0
            np.maximum(ridge[:, d:-d], r, out=ridge[:, d:-d])

    # Exclude black IPM warp-padding borders so border transitions don't trigger
    valid = (gray > 5).astype(np.uint8)
    valid_eroded = cv2.erode(
        valid, np.ones((1, 31), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=1,
    ) > 0

    ridge_thresh = 18 if cond == "night" else 25
    v_floor = 25 if cond == "night" else 65
    raw_mask = (ridge >= ridge_thresh) & (v_ch >= v_floor) & color_ok & valid_eroded
    if road_support is not None:
        raw_mask &= road_support
    raw_mask[:top_cut] = False

    # Light morphological opening to remove isolated 1-2 px noise speckles
    mask = cv2.morphologyEx(
        raw_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 2), np.uint8)
    ) > 0

    # 3. Sliding-window pixel association (prefer ego-lane dividers)
    mid = W // 2
    hist = mask[H // 3:].sum(axis=0)
    full_hist = mask.sum(axis=0)
    if expected_lane_width_px is not None:
        half_width = expected_lane_width_px / 2
        # Prefer the two markings that bound the vehicle's lane. This keeps
        # continuous road edges from winning over the dashed lane dividers.
        left_range = (max(0, int(mid - half_width - expected_lane_width_px * 0.3)),
                      min(mid, int(mid - half_width + expected_lane_width_px * 0.3)))
        right_range = (max(mid, int(mid + half_width - expected_lane_width_px * 0.3)),
                       min(W, int(mid + half_width + expected_lane_width_px * 0.3)))
        left_hist = hist[left_range[0]:left_range[1]]
        if left_hist.size and left_hist.max() == 0:
            left_hist = full_hist[left_range[0]:left_range[1]]
        right_hist = hist[right_range[0]:right_range[1]]
        if right_hist.size and right_hist.max() == 0:
            right_hist = full_hist[right_range[0]:right_range[1]]
        xl = (int(np.argmax(left_hist)) + left_range[0]) if left_hist.size else mid // 2
        pl = int(left_hist.max()) if left_hist.size else 0
        xr = (int(np.argmax(right_hist)) + right_range[0]) if right_hist.size else (mid + W) // 2
        pr = int(right_hist.max()) if right_hist.size else 0
    else:
        hist_l = hist[:mid] if hist[:mid].max() > 0 else full_hist[:mid]
        hist_r = hist[mid:] if hist[mid:].max() > 0 else full_hist[mid:]
        xl, pl = _pick_ego_peak(hist_l, prefer_high_x=True)
        xr_rel, pr = _pick_ego_peak(hist_r, prefer_high_x=False)
        xr = xr_rel + mid
    if pl == 0:
        xl = round(0.25 * W)
    if pr == 0:
        xr = round(0.75 * W)

    n_win = 9
    win_h = H // n_win
    margin, minpix = round(0.08 * W), 15
    yy, xx = np.nonzero(mask)
    L = np.zeros(yy.shape, bool)
    R = np.zeros(yy.shape, bool)
    for k in range(n_win):
        y1, y2 = H - (k + 1) * win_h, H - k * win_h
        in_y = (yy >= y1) & (yy < y2)
        in_l = in_y & (np.abs(xx - xl) < margin)
        in_r = in_y & (np.abs(xx - xr) < margin)
        L |= in_l
        R |= in_r
        if in_l.sum() > minpix:
            xl = int(xx[in_l].mean())
        if in_r.sum() > minpix:
            xr = int(xx[in_r].mean())

    lx, ly, rx, ry = xx[L], yy[L], xx[R], yy[R]

    # 4. Temporal marking classification
    clf = _default_classifier if classifier is None else classifier
    frame_vote = _classify_frame_markings(ly, ry, H, top_cut)
    lane_type = clf.update(frame_vote)

    return lx, ly, rx, ry, lane_type, mask


def road_surface_support(bev_rgb, valid_region=None, max_gray=180, margin=13):
    """Keep paint candidates adjacent to asphalt; reject uniform bright sky."""
    gray = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2GRAY)
    # Warp padding is black; do not let it seed the dilation that expands
    # asphalt support onto bright sky or background pixels.
    support = (gray > 20) & (gray < max_gray)
    if valid_region is not None:
        interior = cv2.erode(
            valid_region.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        support &= interior
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))
    return cv2.dilate(support.astype(np.uint8), kernel) > 0


def has_trackable_markings(lx, ly, rx, ry, min_points=30, min_y_span=40):
    """True when at least one detected marking has enough spatial support."""
    for x, y in ((lx, ly), (rx, ry)):
        if len(x) >= min_points and len(y) >= min_points:
            if int(np.max(y) - np.min(y)) >= min_y_span:
                return True
    return False


def has_trackable_lane_pair(lx, ly, rx, ry, expected_width_px=320,
                            min_points=30, min_y_span=40):
    """Require both fitted lane boundaries before using BEV pixels as proof."""
    if min(len(lx), len(rx)) < min_points:
        return False
    if min(int(np.max(ly) - np.min(ly)),
           int(np.max(ry) - np.min(ry))) < min_y_span:
        return False
    left = _fit_lane(lx, ly)
    right = _fit_lane(rx, ry)
    if left is None or right is None:
        return False
    width = float(np.polyval(right, BEV_H) - np.polyval(left, BEV_H))
    return 0.5 * expected_width_px <= width <= 1.6 * expected_width_px


def has_trackable_marking_pixels(mask, min_points=60, min_y_span=40):
    """Recognize any supported lane paint, including outer solid borders."""
    yy, xx = np.nonzero(mask)
    if len(xx) < min_points or int(np.max(yy) - np.min(yy)) < min_y_span:
        return False
    counts = np.bincount(xx, minlength=mask.shape[1])
    return bool(np.any(counts >= 20) or np.count_nonzero(counts >= 2) >= 6)


def camera_marking_evidence(frame_rgb):
    """Detect road paint in the source image, including outer solid borders."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 160), (179, 63, 255)) > 0
    on_asphalt = cv2.dilate(
        (gray < 180).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    candidate = white & on_asphalt
    candidate[: round(0.18 * candidate.shape[0])] = False
    return has_trackable_marking_pixels(candidate, min_points=40, min_y_span=30)


class MarkingStopGate:
    """Debounce short marking gaps, then stop until markings return."""

    def __init__(self, loss_timeout=0.45, reacquire_frames=3):
        self.loss_timeout = float(loss_timeout)
        self.reacquire_frames = int(reacquire_frames)
        self.stopped = True
        self.loss_started = None
        self.visible_frames = 0

    def update(self, visible, now):
        if visible:
            self.loss_started = None
            if self.stopped:
                self.visible_frames += 1
                if self.visible_frames >= self.reacquire_frames:
                    self.stopped = False
        else:
            self.visible_frames = 0
            if not self.stopped:
                if self.loss_started is None:
                    self.loss_started = now
                elif now - self.loss_started >= self.loss_timeout:
                    self.stopped = True
        return self.stopped


# ==========================================================================
# 4. Polynomial fit + PID + cruise control
# ==========================================================================
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _fit_lane(x, y, min_pts=15):
    """x(y) = a*y^2 + b*y + c, or None when too few / degenerate points."""
    if len(x) < min_pts or len(x) != len(y) or (y.max() - y.min()) < 20:
        return None
    try:
        c = np.polyfit(y.astype(np.float64), x.astype(np.float64), 2)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return c if np.all(np.isfinite(c)) else None


class LaneController:
    N_MEM = 5

    def __init__(self, Kp=0.70, Ki=0.02, Kd=0.20, k_heading=0.5,
                 tau_err=0.10, tau_thr=0.3, thr_slew=1.5,
                 lane_width_m=3.7, lateral_scale_m_per_px=None):
        self.Kp, self.Ki, self.Kd, self.kh = Kp, Ki, Kd, k_heading
        self.tauE, self.tauT, self.thrSlew = tau_err, tau_thr, thr_slew
        self.lane_width_m = float(lane_width_m)
        self.lateral_scale_m_per_px = lateral_scale_m_per_px
        self.reset()

    def reset(self):
        self.bufL, self.bufR = [], []          # newest first, <= N_MEM fits
        self.integ = 0.0; self.prev_err = 0.0; self.first = True
        self.v_integ = 0.0; self.last_steer = 0.0
        self.eOffF = self.eHdgF = self.kF = self.vTgtF = self.thrPrev = None

    def update(self, lx, ly, rx, ry, dt, img_size, speed=None, target_speed=20.0):
        """Returns (steer, throttle, radius, offset, info dict)."""
        H, W = img_size
        vTgt = target_speed
        dt = max(dt, 1e-3)
        ym = (30 / 720) * (720 / H)
        xm = (self.lateral_scale_m_per_px if self.lateral_scale_m_per_px is not None
              else (3.7 / 700) * (1280 / W))
        lane_w_px = self.lane_width_m / xm

        cL = _fit_lane(lx, ly)
        cR = _fit_lane(rx, ry)
        if cL is not None and cR is not None:
            w_bot = np.polyval(cR, H) - np.polyval(cL, H)
            if w_bot < 0.5 * lane_w_px or w_bot > 1.6 * lane_w_px:
                cL = cR = None                      # dropout -> use memory

        if cL is not None: self.bufL = ([cL] + self.bufL)[: self.N_MEM]
        if cR is not None: self.bufR = ([cR] + self.bufR)[: self.N_MEM]
        haveL, haveR = bool(self.bufL), bool(self.bufR)

        if not haveL and not haveR:
            return self.last_steer, 0.1, 1e4, 0.0, self._info(vTgt, vTgt, 0.0, 1e4)

        avgL = np.mean(self.bufL, axis=0) if haveL else None
        avgR = np.mean(self.bufR, axis=0) if haveR else None
        if avgL is None: avgL = avgR - np.array([0, 0, lane_w_px])
        if avgR is None: avgR = avgL + np.array([0, 0, lane_w_px])
        cC = (avgL + avgR) / 2

        # curvature + lateral offset (metres)
        yE = H
        offset = (np.polyval(cC, yE) - W / 2) * xm
        A = cC[0] * xm / ym ** 2
        B = cC[1] * xm / ym
        yM = yE * ym
        if abs(A) < 1e-9:
            radius = 1e4
        else:
            radius = min(1e4, (1 + (2 * A * yM + B) ** 2) ** 1.5 / abs(2 * A))

        # PID on low-pass filtered offset & heading
        heading = -math.atan(2 * cC[0] * yE + cC[1])
        alpha = dt / (self.tauE + dt)
        if self.eOffF is None:
            self.eOffF, self.eHdgF = offset, heading
        self.eOffF += alpha * (offset - self.eOffF)
        self.eHdgF += alpha * (heading - self.eHdgF)
        err = self.eOffF + self.kh * self.eHdgF

        if self.first:
            deriv, self.first = 0.0, False
        else:
            deriv = (err - self.prev_err) / dt
        self.prev_err = err

        u = self.Kp * err + self.Ki * self.integ + self.Kd * deriv
        if abs(u) < 0.9:                            # conditional anti-windup
            self.integ = _clamp(self.integ + err * dt, -5, 5)
            u = self.Kp * err + self.Ki * self.integ + self.Kd * deriv
        s_new = math.tanh(u)
        d_max = 2.5 * dt
        steer = self.last_steer + _clamp(s_new - self.last_steer, -d_max, d_max)
        steer = _clamp(steer, -1, 1)
        self.last_steer = steer

        # cruise control with curvature-scheduled target speed
        kappa = 1.0 / radius
        if self.kF is None: self.kF = kappa
        self.kF += (dt / (0.5 + dt)) * (kappa - self.kF)
        Rf = 1.0 / max(self.kF, 1e-4)
        if Rf >= 200:
            tgt_raw = vTgt
        else:
            tgt_raw = (12 + 3 * _clamp((Rf - 80) / 120, 0, 1)) * (vTgt / 20)
        if self.vTgtF is None: self.vTgtF = vTgt
        self.vTgtF += _clamp(tgt_raw - self.vTgtF, -4 * dt, 4 * dt)

        if speed is None or math.isnan(speed):
            throttle = 0.3
        else:
            v_err = self.vTgtF - speed
            thr_u = 0.10 * v_err + 0.02 * self.v_integ
            if 0 < thr_u < 1:
                self.v_integ = _clamp(self.v_integ + v_err * dt, -10, 10)
            elif thr_u <= 0 and self.v_integ > 0:
                self.v_integ = max(0.0, self.v_integ + v_err * dt)
            thr_cmd = _clamp(0.10 * v_err + 0.02 * self.v_integ, 0, 1)
            if self.thrPrev is None: self.thrPrev = thr_cmd
            stp = (dt / (self.tauT + dt)) * (thr_cmd - self.thrPrev)
            self.thrPrev += _clamp(stp, -self.thrSlew * dt, self.thrSlew * dt)
            throttle = _clamp(self.thrPrev, 0, 1)

        return steer, throttle, radius, float(offset), self._info(self.vTgtF, tgt_raw, err, Rf)

    @staticmethod
    def _info(tgt, tgt_raw, err, Rf):
        return {"target_speed": tgt, "target_speed_raw": tgt_raw,
                "err_filt": err, "radius_filt": Rf}


# ==========================================================================
# 5. HUD (debug only)
# ==========================================================================
def hud_overlay(frame_rgb, M, lx, ly, rx, ry, telem):
    """Render debug HUD on camera RGB frame: mask, boundaries, corridor,
    marking type, lateral offset, and vehicle commands.
    """
    out = frame_rgb.copy()
    H_cam, W_cam = out.shape[:2]
    l_type = telem.get("lane_type", "Unknown")

    # 1. Segmentation mask overlay (warped back from BEV to camera view, cyan tint)
    mask = telem.get("mask")
    if mask is not None and mask.shape[:2] == (BEV_H, BEV_W):
        mask_bev = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
        mask_bev[mask > 0] = 255
        mask_cam = cv2.warpPerspective(
            mask_bev, M, (W_cam, H_cam), flags=cv2.WARP_INVERSE_MAP
        ) > 127
        if np.any(mask_cam):
            blend = out[mask_cam].astype(np.float32) * 0.45 + np.array([0.0, 210.0, 255.0]) * 0.55
            out[mask_cam] = np.clip(blend, 0, 255).astype(np.uint8)

    # 2. Fitted boundaries & lane corridor (safely guarded against degenerate fits)
    cL = _fit_lane(lx, ly)
    cR = _fit_lane(rx, ry)
    ys = np.arange(BEV_H, dtype=np.float64)

    if cL is not None and cR is not None:
        pts_l = np.c_[np.clip(np.polyval(cL, ys), 0, BEV_W - 1), ys].astype(np.int32)
        pts_r = np.c_[np.clip(np.polyval(cR, ys), 0, BEV_W - 1), ys].astype(np.int32)
        poly = np.vstack([pts_l, pts_r[::-1]])
        corridor_bev = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
        cv2.fillPoly(corridor_bev, [poly], 255)
        corridor_cam = cv2.warpPerspective(
            corridor_bev, M, (W_cam, H_cam), flags=cv2.WARP_INVERSE_MAP
        ) > 127
        if np.any(corridor_cam):
            tint = np.array([40.0, 220.0, 90.0]) if l_type == "Dashed" else np.array([40.0, 175.0, 130.0])
            blend = out[corridor_cam].astype(np.float32) * 0.72 + tint * 0.28
            out[corridor_cam] = np.clip(blend, 0, 255).astype(np.uint8)

    # Draw distinct left/right boundary curves in BEV and warp back to camera view
    bound_bev = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
    for coeff in (cL, cR):
        if coeff is not None:
            pts = np.c_[np.clip(np.polyval(coeff, ys), 0, BEV_W - 1), ys].astype(np.int32)
            cv2.polylines(bound_bev, [pts], False, 255, 6)
    if np.any(bound_bev):
        bound_cam = cv2.warpPerspective(
            bound_bev, M, (W_cam, H_cam), flags=cv2.WARP_INVERSE_MAP
        ) > 127
        bound_color = (255, 215, 0) if l_type == "Dashed" else (255, 70, 50)
        out[bound_cam] = bound_color

    # 3. Telemetry banner: condition, marking badge, offset, curvature, commands
    scale = max(0.32, min(0.55, W_cam / 1150.0))
    thick = 1 if W_cam < 500 else 2
    banner_h = max(28, int(round(H_cam * 0.12)))
    banner = out[:banner_h].astype(np.float32) * 0.28
    out[:banner_h] = banner.astype(np.uint8)

    # Color-coded marking type badge (RGB)
    badge_colors = {
        "Dashed": (30, 180, 75),
        "Solid": (210, 55, 45),
        "Unknown": (110, 110, 115),
    }
    badge_rgb = badge_colors.get(l_type, (110, 110, 115))
    badge_w = max(56, int(round(W_cam * 0.14)))
    cv2.rectangle(out, (3, 3), (3 + badge_w, banner_h - 4), badge_rgb, -1)
    cv2.putText(
        out, l_type.upper(), (6, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX, scale * 0.95, (255, 255, 255), thick, cv2.LINE_AA,
    )

    cond = telem.get("condition", "?")
    steer = float(telem.get("steer", 0.0))
    thr = float(telem.get("throttle", 0.0))
    radius = float(telem.get("radius", 1e4))
    offset = float(telem.get("offset", 0.0))
    tx0 = badge_w + 8

    line1 = f"{cond.upper()} | off {offset:+.2f}m | R {radius:.0f}m"
    if "cmd_linear" in telem and "cmd_angular" in telem:
        line2 = (f"steer {steer:+.2f} thr {thr:.2f} | "
                 f"v {telem['cmd_linear']:.2f}m/s w {telem['cmd_angular']:+.2f}rad/s")
    else:
        line2 = f"cmd: steer {steer:+.2f} | thr {thr:.2f}"

    y1 = max(11, int(banner_h * 0.42))
    y2 = max(22, int(banner_h * 0.86))
    cv2.putText(out, line1, (tx0, y1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(out, line2, (tx0, y2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (180, 235, 255), 1, cv2.LINE_AA)

    # Compact steering indicator bar on the right side of the banner
    bar_w = max(44, int(round(W_cam * 0.13)))
    bar_x1 = W_cam - bar_w - 6
    bar_x2 = W_cam - 6
    bar_mid = (bar_x1 + bar_x2) // 2
    bar_y = banner_h // 2
    cv2.line(out, (bar_x1, bar_y), (bar_x2, bar_y), (140, 140, 140), 2)
    cv2.line(out, (bar_mid, bar_y - 4), (bar_mid, bar_y + 4), (220, 220, 220), 1)
    knob_x = int(round(bar_mid + _clamp(steer, -1.0, 1.0) * (bar_w / 2.0)))
    cv2.circle(out, (knob_x, bar_y), 4, (0, 225, 255), -1)

    return out


# ==========================================================================
# Orchestrator
# ==========================================================================
class LanePipeline:
    def __init__(self, show_debug=False):
        # The calibrated 8 m center-lane span maps to 320 px in this Gazebo IPM.
        self.gazebo_lane_width_px = BEV_W / 2
        self.ctrl = LaneController(
            lane_width_m=8.0,
            lateral_scale_m_per_px=8.0 / self.gazebo_lane_width_px)
        self.classifier = MarkingClassifier()
        self.show_debug = show_debug
        self.last_markings_visible = False
        self.last_lane_type = "Unknown"
        self.last_mask = None
        self.last_hud = None
        self.debug_mosaic = None

    def reset(self):
        self.ctrl.reset()
        self.classifier.reset()
        self.last_markings_visible = False
        self.last_lane_type = "Unknown"
        self.last_mask = None
        self.last_hud = None
        self.debug_mosaic = None

    def process(self, frame_rgb, speed, dt):
        """Returns (steer, throttle, radius, offset, condition, loop_ms, target_speed)."""
        t0 = time.perf_counter()
        bev, M = ipm_transform(frame_rgb)
        valid_region = cv2.warpPerspective(
            np.full(frame_rgb.shape[:2], 255, dtype=np.uint8), M,
            (BEV_W, BEV_H), flags=cv2.INTER_NEAREST) > 0
        road_support = road_surface_support(bev, valid_region)
        enh, cond = low_level_enhance(bev)

        lx, ly, rx, ry, lane_type, mask = lane_extraction(
            enh, cond=cond, road_support=road_support,
            expected_lane_width_px=self.gazebo_lane_width_px,
            classifier=self.classifier)
        self.last_lane_type = lane_type
        self.last_mask = mask
        self.last_markings_visible = (
            has_trackable_lane_pair(
                lx, ly, rx, ry, expected_width_px=self.gazebo_lane_width_px)
            or camera_marking_evidence(frame_rgb)
        )

        steer, thr, radius, offset, info = self.ctrl.update(
            lx, ly, rx, ry, dt, bev.shape[:2], speed=speed, target_speed=20.0)

        if self.show_debug:
            telem = dict(condition=cond, steer=steer, throttle=thr, radius=radius,
                         offset=offset, lane_type=lane_type, mask=mask)
            vis = hud_overlay(frame_rgb, M, lx, ly, rx, ry, telem)
            self.last_hud = vis

            final = enh.copy()
            tint = np.zeros_like(final)
            tint[mask] = (30, 180, 30)
            final = cv2.addWeighted(final, 0.72, tint, 0.28, 0)
            final[ly, lx] = (255, 40, 40)
            final[ry, rx] = (40, 80, 255)
            status = "MARKINGS: TRACK" if self.last_markings_visible else "NO MARKINGS: STOP"
            color = (20, 220, 20) if self.last_markings_visible else (255, 40, 40)

            def panel(image, label, panel_size=(480, 270)):
                bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                tile = cv2.resize(bgr, panel_size, interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (panel_size[0], 25), (0, 0, 0), -1)
                cv2.putText(tile, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
                return tile

            source_panel = panel(vis, "1. Camera + HUD")
            ipm_panel = panel(bev, "2. Bird's-eye view")
            enhanced_panel = panel(enh, "3. Enhanced image")
            final_panel = panel(final, f"4. Segmentation | {status}")
            cv2.putText(final_panel, f"Type: {lane_type}  Steer: {steer:+.2f}  Speed target: {info['target_speed']:.1f}",
                        (8, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
            self.debug_mosaic = np.vstack((
                np.hstack((source_panel, ipm_panel)),
                np.hstack((enhanced_panel, final_panel)),
            ))
            cv2.imshow("Road processing stages", self.debug_mosaic)
            cv2.waitKey(1)
        ms = (time.perf_counter() - t0) * 1000
        return steer, thr, radius, offset, cond, ms, info["target_speed"]
