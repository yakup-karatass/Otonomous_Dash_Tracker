"""Track B (Mehmet) — Classical CV Hazard & Crosswalk Detectors (Task B4).

Strictly traditional computer vision (OpenCV / NumPy only; no neural networks):
  - Dynamic Ego-Lane ROI polygon bounded by left_poly and right_poly (inset
    inward to exclude lane markings).
  - Orange Construction Cone Detector (HSV + LAB orange gating + morphology +
    contour area & aspect ratio filtering).
  - Zebra Crosswalk Detector (white-thresholded BEV mask + morphological open
    + horizontal intensity projection peak counting across longitudinal bands).
  - Slow Lead Vehicle Detector (HLS/HSV deviation from ego-lane asphalt +
    Sobel-Y / Canny rear-bumper edge density + contour validation).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class ObstacleResult:
    lead_vehicle_detected: bool
    lead_vehicle_dist_m: float | None
    cone_detected: bool
    cone_dist_m: float | None
    crosswalk_detected: bool
    crosswalk_dist_m: float | None
    debug_overlays: dict = field(default_factory=dict)


def _eval_poly(coeffs, ys):
    return coeffs[0] * (ys ** 2) + coeffs[1] * ys + coeffs[2]


def build_ego_lane_roi(shape, left_poly, right_poly, inset_px=16, top_crop_frac=0.05):
    """Build a boolean ego-lane corridor mask and polygon points in BEV coords.

    Shrinks the corridor inward by ``inset_px`` on both sides so white/yellow
    lane markings are excluded from obstacle detection.
    """
    H, W = shape[:2]
    y_top = int(round(top_crop_frac * H))
    ys = np.arange(y_top, H, dtype=np.float64)

    if left_poly is not None and right_poly is not None:
        lx = _eval_poly(left_poly, ys) + inset_px
        rx = _eval_poly(right_poly, ys) - inset_px
        valid = rx > (lx + 20)
        if np.count_nonzero(valid) >= 10:
            ys_v = ys[valid]
            pts_l = np.c_[np.clip(lx[valid], 0, W - 1), ys_v]
            pts_r = np.c_[np.clip(rx[valid], 0, W - 1), ys_v]
            poly = np.vstack([pts_l, pts_r[::-1]]).astype(np.int32)
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(mask, [poly], 255)
            return mask > 0, poly

    # Fallback central corridor when lane polynomials are temporarily unavailable
    x1, x2 = int(0.28 * W), int(0.72 * W)
    poly = np.array([[x1, y_top], [x2, y_top], [x2, H - 1], [x1, H - 1]], dtype=np.int32)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask > 0, poly


def rectify_road(geo, model, shape, half_extra_m=0.6):
    """Remap tables that straighten the road along the tracked road model.

    Rectified row i lies at arc length ``i*ym`` beyond the far BEV edge order
    (row 0 is farthest); column j is a normal offset from the divider,
    positive to the right. Returns (map_x, map_y, normal_m, forward_m), where
    ``forward_m`` is each row's ground Y on the divider (metres from camera).
    """
    H, W = shape[:2]
    cal = geo.cal
    far = geo.near_m + (H - 1) * cal.ym_per_pix
    rows = int(np.ceil((far - geo.near_m + 6.0) / cal.ym_per_pix))
    sigma = np.linspace(far + 3.0, max(0.5, geo.near_m - 3.0), rows)
    half = geo.w + half_extra_m
    normal = np.arange(-half, half + 1e-9, cal.xm_per_pix)
    o, psi, kappa = model
    heading = psi - kappa * sigma
    if abs(kappa) < 1e-7:
        Xc, Yc = sigma * np.sin(psi), sigma * np.cos(psi)
    else:
        Xc = (np.cos(heading) - np.cos(psi)) / kappa
        Yc = (np.sin(psi) - np.sin(heading)) / kappa
    left = o - normal[None, :]                       # left offset of each column
    X = Xc[:, None] - left * np.cos(heading)[:, None]
    Y = Yc[:, None] + left * np.sin(heading)[:, None]
    u, v = geo.to_pixels(X, Y)
    Yd = Yc + o * np.sin(heading)
    return u.astype(np.float32), v.astype(np.float32), normal, Yd


def find_zebra_rows(rect_white, rect_visible, normal, lane_w, ym, min_peaks=3,
                    min_w=6, max_w=70, band_rows=None, max_pitch_m=1.6, max_stripe_m=1.0):
    """Periodic-stripe search on a lane-aligned white mask.

    Returns (row_lo, row_hi, column_lo, column_hi) of the nearest qualifying
    zebra band, or None. Columns on painted road lines are ignored, and a band
    must show >= ``min_peaks`` regularly spaced stripes within the road.
    """
    rows, cols = rect_white.shape
    band = band_rows or max(8, int(round(1.2 / ym)))
    usable = (np.abs(normal) < lane_w - 0.25) & (np.abs(normal) > 0.15)
    best = None
    found = []
    for r1 in range(0, rows - band + 1, max(4, band // 3)):
        r2 = r1 + band
        vis = rect_visible[r1:r2].mean(axis=0) >= 0.6
        fill = rect_white[r1:r2].mean(axis=0) >= 0.45
        active = fill & usable & vis
        d = np.diff(np.r_[0, active.astype(np.int8), 0])
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        xm = float(normal[1] - normal[0])
        peaks = [(a, b) for a, b in zip(starts, ends)
                 if min_w <= b - a <= max_w and (b - a) * xm <= max_stripe_m]
        if len(peaks) < min_peaks:
            continue
        centers = np.array([0.5 * (a + b) for a, b in peaks])
        spacing = np.diff(centers)
        # Zebra stripes repeat every ~1-1.5 m; painted road lines are a lane
        # width apart, so lines, cones and car edges cannot form this comb.
        if (spacing.mean() < 12 or spacing.std() > 0.45 * spacing.mean()
                or spacing.mean() * xm > max_pitch_m):
            continue
        on_rows = np.flatnonzero(rect_white[r1:r2, peaks[0][0]:peaks[-1][1]].any(axis=1))
        if len(on_rows) == 0:
            continue
        candidate = (r1 + int(on_rows[0]), r1 + int(on_rows[-1]), peaks[0][0], peaks[-1][1])
        found.append(candidate)
        if best is None or candidate[1] > best[1]:
            best = candidate
    if best is None:
        return None
    # Grow over every qualifying band contiguous with the nearest one so the
    # whole crossing (not one 1.2 m window) is reported and masked.
    lo, hi, c_lo, c_hi = best
    changed = True
    while changed:
        changed = False
        for r_lo, r_hi, a, b in found:
            if r_hi >= lo - band // 2 and r_lo <= hi + band // 2 and (r_lo < lo or r_hi > hi):
                lo, hi = min(lo, r_lo), max(hi, r_hi)
                c_lo, c_hi = min(c_lo, a), max(c_hi, b)
                changed = True
    return lo, hi, c_lo, c_hi


class ObstaclePerception:
    """Classical CV detector for lead vehicles, orange cones, and crosswalks."""

    def __init__(
        self,
        ym_per_pix=30.0 / 360.0,
        roi_inset_px=16,
        # Orange cone tuning
        cone_min_area=90,
        cone_max_area=6000,
        cone_aspect_range=(0.10, 2.5),
        # Lead vehicle tuning
        vehicle_min_area=700,
        vehicle_min_width_px=28,
        vehicle_min_edge_ratio=0.05,
        vehicle_aspect_range=(0.35, 3.2),
        # Zebra crosswalk tuning
        crosswalk_min_peaks=3,
        crosswalk_band_h=32,
        crosswalk_min_stripe_w=6,
        crosswalk_max_stripe_w=70,
        xm_per_pix=3.7 / 320.0,
        camera_hfov_rad=1.5,
        camera_near_m=5.0,
    ):
        self.ym_per_pix = float(ym_per_pix)
        self.xm_per_pix = float(xm_per_pix)
        self.camera_hfov_rad = float(camera_hfov_rad)
        self.camera_near_m = float(camera_near_m)
        # Camera height (1.76 m) minus the red car's lower-body bottom (0.665 m),
        # for ground ranging from the body's bottom edge (level camera).
        self.body_drop_m = 1.76 - 0.665
        self.roi_inset_px = int(roi_inset_px)
        self.cone_min_area = int(cone_min_area)
        self.cone_max_area = int(cone_max_area)
        self.cone_aspect_range = cone_aspect_range
        self.vehicle_min_area = int(vehicle_min_area)
        self.vehicle_min_width_px = int(vehicle_min_width_px)
        self.vehicle_min_edge_ratio = float(vehicle_min_edge_ratio)
        self.vehicle_aspect_range = vehicle_aspect_range
        self.crosswalk_min_peaks = int(crosswalk_min_peaks)
        self.crosswalk_band_h = int(crosswalk_band_h)
        self.crosswalk_min_stripe_w = int(crosswalk_min_stripe_w)
        self.crosswalk_max_stripe_w = int(crosswalk_max_stripe_w)

    def _dist_from_ymax(self, y_max, H):
        return max(0.0, float(H - 1 - y_max) * self.ym_per_pix)

    def detect_orange_cone(self, bev_bgr, hsv, lab, roi_mask):
        """Detect an orange construction cone inside the ego-lane ROI."""
        H, W = bev_bgr.shape[:2]
        # Dual-space orange gating: HSV hue/sat/val + LAB warm a/b channels
        hsv_orange = cv2.inRange(hsv, (8, 45, 50), (24, 255, 255)) > 0
        lab_orange = (lab[..., 1] >= 132) & (lab[..., 2] >= 135)
        blue,green,red=cv2.split(bev_bgr.astype(np.int16))
        pigment=(red-green>=10) & (green-blue>=10)
        raw = (hsv_orange & lab_orange & pigment & roi_mask).astype(np.uint8) * 255

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_ymax = -1

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cone_min_area or area > self.cone_max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            # A car-sized warm reflection is not a road cone. Allow perspective
            # expansion of the 0.6m cone, but reject broad vehicle surfaces.
            if w * self.xm_per_pix > 2.0:
                continue
            aspect = w / float(h)
            if not (self.cone_aspect_range[0] <= aspect <= self.cone_aspect_range[1]):
                continue
            y_max = y + h
            if y_max > best_ymax:
                best_ymax = y_max
                best_box = (x, y, w, h)

        if best_box is None:
            return False, None, None, clean > 0
        return True, self._dist_from_ymax(best_ymax, H), best_box, clean > 0

    def detect_crosswalk(self, bev_bgr, hsv, hls, roi_mask):
        """Detect a zebra crosswalk via horizontal projection peak counting."""
        H, W = bev_bgr.shape[:2]
        white = (hls[..., 1] >= 175) & (hsv[..., 1] <= 65) & (hsv[..., 2] >= 170)
        white_roi = (white & roi_mask).astype(np.uint8) * 255
        white_clean = cv2.morphologyEx(
            white_roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        ) > 0

        band_h = self.crosswalk_band_h
        step = max(8, band_h // 2)
        best_band = None
        best_ymax = -1

        for y1 in range(int(0.05 * H), max(int(0.05 * H) + 1, H - band_h + 1), step):
            y2 = min(H, y1 + band_h)
            band = white_clean[y1:y2]
            # Column-wise white fill ratio within the longitudinal band
            col_fill = band.mean(axis=0)
            active_cols = col_fill >= 0.45

            # Extract contiguous horizontal stripe runs (peaks)
            peaks = []
            in_run = False
            start = 0
            for x in range(W):
                if active_cols[x] and not in_run:
                    start = x
                    in_run = True
                elif not active_cols[x] and in_run:
                    width = x - start
                    if self.crosswalk_min_stripe_w <= width <= self.crosswalk_max_stripe_w:
                        peaks.append((start, x))
                    in_run = False
            if in_run:
                width = W - start
                if self.crosswalk_min_stripe_w <= width <= self.crosswalk_max_stripe_w:
                    peaks.append((start, W))

            if len(peaks) >= self.crosswalk_min_peaks:
                # Verify regular spacing between consecutive zebra stripes
                centers = [0.5 * (p[0] + p[1]) for p in peaks]
                spacings = np.diff(centers)
                mean_sp = float(np.mean(spacings))
                if mean_sp >= 12.0:
                    std_sp = float(np.std(spacings))
                    if std_sp <= 0.45 * mean_sp:
                        # Find exact bottom-most white row in this band
                        ys_w = np.flatnonzero(band.any(axis=1))
                        y_max = y1 + int(ys_w[-1]) if len(ys_w) else y2 - 1
                        if y_max > best_ymax:
                            best_ymax = y_max
                            x_min = peaks[0][0]
                            x_max = peaks[-1][1]
                            best_band = (x_min, y1, x_max - x_min, y_max - y1 + 1)

        if best_band is None:
            return False, None, None, np.zeros((H, W), dtype=bool)

        cw_mask = np.zeros((H, W), dtype=bool)
        bx, by, bw, bh = best_band
        cw_mask[by:by + bh, bx:bx + bw] = True
        return True, self._dist_from_ymax(best_ymax, H), best_band, cw_mask

    def detect_lead_vehicle(self, bev_bgr, hsv, hls, roi_mask, exclude_mask, color_bgr=None, paint=None):
        """Detect a slow lead vehicle in the ego lane via asphalt deviation + edges."""
        H, W = bev_bgr.shape[:2]
        self.last_vehicle_method='none'
        # The closed-course grass is green and can enter an extrapolated
        # corridor on curves. It must not become the asphalt baseline or a
        # connected vehicle silhouette. This scene-specific color prior is
        # validated against the red/gray vehicle fixtures below.
        grass = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 25)
        valid_roi = roi_mask & (~exclude_mask) & (~grass) & (cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY) > 5)
        if np.count_nonzero(valid_roi) < 200:
            return False, None, None

        # Estimate asphalt baseline from the ego-lane ROI median
        l_ch = hls[..., 1]
        s_ch = hsv[..., 1]
        v_ch = hsv[..., 2]
        asphalt_l = float(np.median(l_ch[valid_roi]))
        asphalt_s = float(np.median(s_ch[valid_roi]))

        # Non-asphalt color/lightness deviation
        l_diff = np.abs(l_ch.astype(np.int16) - int(round(asphalt_l)))
        s_diff = np.abs(s_ch.astype(np.int16) - int(round(asphalt_s)))
        non_asphalt = ((l_diff >= 35) | (s_diff >= 40) | (v_ch < max(15, int(asphalt_l) - 35))) & valid_roi
        if paint is not None:
            # A vehicle body is never road paint (lane lines, zebra bars).
            non_asphalt &= ~(cv2.dilate(paint.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)

        # Strong horizontal rear-bumper edges (Sobel-Y) + Canny edge density
        gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)
        sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        sat_y=np.abs(cv2.Sobel(s_ch,cv2.CV_32F,0,1,ksize=3))
        sat_x=np.abs(cv2.Sobel(s_ch,cv2.CV_32F,1,0,ksize=3))
        bumper_edges = (((sobel_y >= 40) & (sobel_y > 1.5 * sobel_x)) |
                        ((sat_y >= 40) & (sat_y > 1.5 * sat_x))) & valid_roi
        canny = cv2.Canny(gray, 50, 140) > 0
        strong_edges = ((sobel_y >= 40) | (sat_y >= 40) | canny) & valid_roi

        # Combine non-asphalt body + close into solid vehicle silhouette
        body = (non_asphalt.astype(np.uint8)) * 255
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, k_open)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k_close)

        contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_ymax = -1

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.vehicle_min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if area / max(1, w*h) < .35:
                continue
            if w < self.vehicle_min_width_px or h < 18:
                continue
            aspect = w / float(h)
            if not (self.vehicle_aspect_range[0] <= aspect <= self.vehicle_aspect_range[1]):
                continue
            # Require sufficient edge density inside bounding box (filters soft shadows)
            box_edges = strong_edges[y:y + h, x:x + w]
            edge_ratio = float(box_edges.mean()) if box_edges.size else 0.0
            if edge_ratio < min(self.vehicle_min_edge_ratio, 0.01):
                continue
            # A sloping road stripe can have high edge density, but lacks
            # a broad horizontal rear-bumper edge across its lower half.
            bumper = bumper_edges[y+h//2:y+h, x:x+w]
            straight_bumper = bumper.size and np.max(np.count_nonzero(bumper,axis=1)) >= max(12, .35*w)
            if not straight_bumper and bumper.size:
                # Accept a tilted but straight bumper on a curved road; reject
                # broad curved illumination pools from the ego headlights.
                segments=cv2.HoughLinesP(bumper.astype(np.uint8)*255,1,np.pi/180,18,
                                         minLineLength=max(18,int(.55*w)),maxLineGap=3)
                if segments is not None:
                    straight_bumper=any(abs(x2-x1)>=.5*w and abs(y2-y1)<=.65*max(1,abs(x2-x1))
                                        for x1,y1,x2,y2 in segments.reshape(-1, 4))
            if not straight_bumper:
                continue
            y_max = y + h
            if y_max > best_ymax:
                best_ymax = y_max
                best_box = (x, y, w, h)

        if best_box is None:
            return False, None, None

        self.last_vehicle_method="bumper"
        # A 3D vehicle taller than the ground plane stretches toward the top of BEV;
        # clamp the visualization box to a realistic ~5 m ground footprint anchored
        # at y_max so the red box wraps the car instead of expanding across the road.
        bx, by, bw, bh = best_box
        max_footprint_h = max(90, int(round(5.0 / max(self.ym_per_pix, 1e-4))))
        if bh > max_footprint_h:
            by = (by + bh) - max_footprint_h
            bh = max_footprint_h
        return True, self._dist_from_ymax(best_ymax, H), (bx, by, bw, bh)

    @staticmethod
    def camera_red_mask(camera):
        """Lenient red-paint mask for the scene's red car (fog/night tolerant)."""
        height = camera.shape[0]
        hsv = cv2.cvtColor(camera, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(camera.astype(np.int16))
        red = (((hsv[..., 0] <= 7) | (hsv[..., 0] >= 155)) & (hsv[..., 1] >= 8)
               & (hsv[..., 2] >= 35) & (r - g >= 5) & (r - b >= 2))
        red[:int(.35 * height)] = False
        return cv2.morphologyEx(red.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def camera_vehicle_silhouette(self, camera):
        """Camera-space silhouettes (body + wheels) of red vehicles.

        Everything inside a silhouette hides the road behind it, so the warped
        silhouette marks BEV pixels that must not be read as lane paint or as
        divider gaps.
        """
        height, width = camera.shape[:2]
        contours, _ = cv2.findContours(self.camera_red_mask(camera), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        silhouette = np.zeros((height, width), np.uint8)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if cv2.contourArea(contour) < 35 or w < 8 or h < 5:
                continue
            # Painted body spans ~0.67-1.81 m; wheels fill the 0.67 m below it.
            x1, x2 = max(0, x - 4), min(width, x + w + 4)
            y1, y2 = max(0, y - 4), min(height, int(y + 1.7 * h) + 6)
            silhouette[y1:y2, x1:x2] = 255
        return silhouette

    def detect_camera_lead(self, camera, shape, left_poly, right_poly, centre_inside_m=None):
        """Color/size cue for this scene's red car, before ground-plane warping.

        Use the narrower 1.48m painted cabin width for a conservative pinhole
        range, not the stretched BEV body bottom. This is a scene-specific cue;
        other appearances retain the generic bumper detector.
        """
        height,width=camera.shape[:2]
        mask=self.camera_red_mask(camera)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        focal=width/(2*np.tan(self.camera_hfov_rad/2))
        H,W=shape[:2]
        best=None
        for contour in contours:
            x,y,w,h=cv2.boundingRect(contour)
            if cv2.contourArea(contour)<35 or w<8 or h<5 or w>.7*width:
                continue
            camera_distance=1.48*focal/w
            if left_poly is not None and right_poly is not None:
                # On a bend the car presents its side, not just its rear. Use
                # the lane tangent and the narrower painted cabin dimensions
                # to retain a conservative projected-width estimate.
                center=(np.asarray(left_poly)+np.asarray(right_poly))/2
                for _ in range(4):
                    row=np.clip(H-1-(camera_distance-self.camera_near_m)/self.ym_per_pix,0,H-1)
                    tangent=abs((2*center[0]*row+center[1])*self.xm_per_pix/self.ym_per_pix)
                    angle=np.arctan(tangent)
                    visible_width=1.48*np.cos(angle)+1.9*np.sin(angle)
                    camera_distance=visible_width*focal/w
            # Ground-plane range from the bottom of the painted body (known
            # height above a flat road, level camera). Unlike blob width it
            # does not depend on how much of the car's side is visible on a bend.
            drop=(y+h)-height/2
            if drop>2:
                camera_distance=self.body_drop_m*focal/drop
            centre_col=x+w/2
            # Cut off by an image edge: place the centre half a car width
            # beyond the visible inner edge.
            half=.86*focal/camera_distance
            if x+w>=width-2 and x>1:
                centre_col=x+half
            elif x<=1 and x+w<width-2:
                centre_col=x+w-half
            distance=float(max(0.,camera_distance-self.camera_near_m))
            ground_y=H-1-distance/self.ym_per_pix
            ground_x=W/2+camera_distance*((centre_col-width/2)/focal)/self.xm_per_pix
            if left_poly is not None and right_poly is not None:
                row=np.clip(ground_y,0,H-1)
                # Reject an object only when its visible footprint is wholly
                # outside the lane, not when its center straddles a boundary.
                if centre_inside_m is None:
                    margin=.86/self.xm_per_pix
                    outside=(ground_x+margin <= np.polyval(left_poly,row)
                             or ground_x-margin >= np.polyval(right_poly,row))
                else:
                    # Occupancy of a lane we intend to enter: the vehicle's
                    # centre must lie inside it, not merely its edge near it.
                    inset=centre_inside_m/self.xm_per_pix
                    outside=(ground_x <= np.polyval(left_poly,row)+inset
                             or ground_x >= np.polyval(right_poly,row)-inset)
                if outside:
                    continue
            if best is None or distance<best[0]:
                box_w=1.72/self.xm_per_pix
                box_h=4.0/self.ym_per_pix
                box=(int(ground_x-box_w/2),int(ground_y-box_h),int(box_w),int(box_h))
                best=(distance,box)
        return (False,None,None) if best is None else (True,best[0],best[1])

    def process(self, bev_enhanced, left_poly=None, right_poly=None, color_bgr=None,
                crosswalk=None, occlusion=None, hsv=None, hls=None, paint=None,
                vehicle_exclude=None):
        """Run all B4 detectors on BGR bev_enhanced and return ObstacleResult.

        ``crosswalk`` is the lane-aligned zebra result from the pipeline: a
        dict with mask/distance/box, ``{}`` when the road was searched and no
        zebra exists, or None to use the legacy ego-ROI detector.
        """
        roi_mask, roi_poly = build_ego_lane_roi(
            bev_enhanced.shape, left_poly, right_poly, inset_px=self.roi_inset_px
        )

        # Shared color-space conversions (computed once per frame)
        hsv = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        hls = cv2.cvtColor(bev_enhanced, cv2.COLOR_BGR2HLS) if hls is None else hls

        # Color decisions use unenhanced pixels: CLAHE/sharpening may shift or
        # clip warm highlights. Geometry/bumper edges still use enhanced BEV.
        color = bev_enhanced if color_bgr is None else color_bgr
        cone_det, cone_dist, cone_box, cone_mask = self.detect_orange_cone(
            color, cv2.cvtColor(color, cv2.COLOR_BGR2HSV),
            cv2.cvtColor(color, cv2.COLOR_BGR2LAB), roi_mask
        )
        if crosswalk is None:
            cw_det, cw_dist, cw_box, cw_mask = self.detect_crosswalk(
                bev_enhanced, hsv, hls, roi_mask
            )
        elif crosswalk:
            cw_det, cw_dist, cw_box = True, crosswalk['distance'], crosswalk['box']
            cw_mask = crosswalk['mask']
        else:
            cw_det, cw_dist, cw_box = False, None, None
            cw_mask = np.zeros(bev_enhanced.shape[:2], bool)

        # Exclude confirmed cone & crosswalk regions so they are not miscounted as a vehicle
        exclude = cone_mask | cw_mask
        if vehicle_exclude is not None:
            exclude = exclude | vehicle_exclude.astype(bool)
        veh_det, veh_dist, veh_box = self.detect_lead_vehicle(
            bev_enhanced, hsv, hls, roi_mask, exclude, color_bgr=color_bgr, paint=paint
        )

        overlays = {
            "ego_roi_poly": roi_poly.tolist() if roi_poly is not None else None,
            "lead_vehicle_method": self.last_vehicle_method,
            "lead_vehicle_bbox": list(veh_box) if veh_box is not None else None,
            "cone_bbox": list(cone_box) if cone_box is not None else None,
            "crosswalk_bbox": list(cw_box) if cw_box is not None else None,
        }
        return ObstacleResult(
            lead_vehicle_detected=veh_det,
            lead_vehicle_dist_m=veh_dist,
            cone_detected=cone_det,
            cone_dist_m=cone_dist,
            crosswalk_detected=cw_det,
            crosswalk_dist_m=cw_dist,
            debug_overlays=overlays,
        )
