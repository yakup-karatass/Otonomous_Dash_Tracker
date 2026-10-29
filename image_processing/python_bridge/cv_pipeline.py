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
    # Sırasıyla: Sol Alt, Sağ Alt, Sağ Üst, Sol Üst
    src = np.float32([
        [0.00 * w, 0.25 * h], [1.00 * w, 0.25 * h],
        [0.66 * w, 0.15 * h], [0.34 * w, 0.15 * h],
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
# 3. Lane extraction
# ==========================================================================
def lane_extraction(img, cond="day"):
    """Returns (lx, ly, rx, ry, lane_type, mask)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)       # H 0..179, S,V 0..255
    v_thresh = 130 if cond == "night" else 191
    white = cv2.inRange(hsv, (0, 0, v_thresh), (179, 63, 255))
    yellow = cv2.inRange(hsv, (18, 70 if cond == "night" else 90, 80 if cond == "night" else 102), (36, 255, 255))
    mask = cv2.bitwise_or(white, yellow) > 0
    mask[: round(0.05 * H)] = False

    hist = mask[H // 2:].sum(axis=0)
    mid = W // 2
    xl = int(np.argmax(hist[:mid])); pl = hist[xl]
    xr = int(np.argmax(hist[mid:])) + mid; pr = hist[xr]
    if pl == 0: xl = round(0.25 * W)
    if pr == 0: xr = round(0.75 * W)

    n_win = 9
    win_h = H // n_win
    margin, minpix = round(0.08 * W), 20
    yy, xx = np.nonzero(mask)
    L = np.zeros(yy.shape, bool); R = np.zeros(yy.shape, bool)
    covered = 0
    for k in range(n_win):
        y1, y2 = H - (k + 1) * win_h, H - k * win_h
        in_y = (yy >= y1) & (yy < y2)
        in_l = in_y & (np.abs(xx - xl) < margin)
        in_r = in_y & (np.abs(xx - xr) < margin)
        L |= in_l; R |= in_r
        if in_l.sum() > minpix:
            xl = int(xx[in_l].mean()); covered += 1
        if in_r.sum() > minpix:
            xr = int(xx[in_r].mean())
            
    # --- YENİ EKLENEN ZAMANSAL KANIT (TEMPORAL EVIDENCE) KODU ---
    # Fonksiyonun kendi üzerinde bir hafıza listesi oluştur (yoksa)
    if not hasattr(lane_extraction, 'type_history'):
        lane_extraction.type_history = []
        
    # Sadece bu anlık karedeki durum
    current_type = "Solid" if covered >= 0.8 * n_win else "Dashed"
    
    # Hafızaya ekle ve boyutu 15 karede (0.5 saniye) sabit tut
    lane_extraction.type_history.append(current_type)
    if len(lane_extraction.type_history) > 15:
        lane_extraction.type_history.pop(0)
        
    # Karar mekanizması: Eğer son 15 karenin içinde %30'dan fazla "Solid" varsa, 
    # bu şerit muhtemelen hala düzdür (ufak tefek kopmalar veya kısa kesiklikler yoksayılır).
    solid_count = lane_extraction.type_history.count("Solid")
    if solid_count >= len(lane_extraction.type_history) * 0.3:
        lane_type = "Solid"
    else:
        lane_type = "Dashed"
    # -------------------------------------------------------------

    return xx[L], yy[L], xx[R], yy[R], lane_type, mask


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
                 tau_err=0.10, tau_thr=0.3, thr_slew=1.5):
        self.Kp, self.Ki, self.Kd, self.kh = Kp, Ki, Kd, k_heading
        self.tauE, self.tauT, self.thrSlew = tau_err, tau_thr, thr_slew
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
        xm = (3.7 / 700) * (1280 / W)
        lane_w_px = 3.7 / xm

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
    out = frame_rgb.copy()
    
    # 1. Maskeyi ekrana bindir (Mavi tonunda)
    if 'mask' in telem and telem['mask'] is not None:
        mask_bev = np.zeros((360, 640), dtype=np.uint8)
        mask_bev[telem['mask']] = 255
        mask_cam = cv2.warpPerspective(mask_bev, M, (out.shape[1], out.shape[0]), flags=cv2.WARP_INVERSE_MAP) > 0
        out[mask_cam, 0] = 255  # Maske piksellerini mavi yap

    # 2. Şerit sınırlarını (boundaries) ve koridoru çiz
    if len(ly) > 15 and len(ry) > 15:
        ys = np.arange(360, dtype=np.float64)
        pl = np.polyfit(ly.astype(np.float64), lx.astype(np.float64), 2)
        pr = np.polyfit(ry.astype(np.float64), rx.astype(np.float64), 2)
        poly = np.vstack([np.c_[np.polyval(pl, ys), ys],
                          np.c_[np.polyval(pr, ys), ys][::-1]]).astype(np.int32)
        corridor = np.zeros((360, 640), np.uint8)
        cv2.fillPoly(corridor, [poly], 255)
        
        # Sınır çizgilerini kırmızı ile vurgula
        cv2.polylines(corridor, [poly], True, 150, 4)
        
        back = cv2.warpPerspective(corridor, M, (out.shape[1], out.shape[0]),
                                   flags=cv2.WARP_INVERSE_MAP) > 0
        g = out[..., 1].astype(np.float32)
        g[back] = np.minimum(255, g[back] * 0.5 + 120)
        out[..., 1] = g.astype(np.uint8)
        
    # 3. Metin bilgisini (HUD Text) çizgi tipi (lane_type) ile güncelle
    l_type = telem.get('lane_type', 'Unknown')
    txt = (f"{telem['condition']} | Type: {l_type} | steer {telem['steer']:+.2f} | thr {telem['throttle']:.2f}"
           f" | R {telem['radius']:.0f}m | off {telem['offset']:+.2f}m")
    cv2.rectangle(out, (0, 0), (out.shape[1], 14), (0, 0, 0), -1)
    cv2.putText(out, txt, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
    
    return out


# ==========================================================================
# Orchestrator
# ==========================================================================
class LanePipeline:
    def __init__(self, show_debug=False):
        self.ctrl = LaneController()
        self.show_debug = show_debug

    def reset(self):
        self.ctrl.reset()

    def process(self, frame_rgb, speed, dt):
        """Returns (steer, throttle, radius, offset, condition, loop_ms, target_speed)."""
        t0 = time.perf_counter()
        bev, M = ipm_transform(frame_rgb)
        enh, cond = low_level_enhance(bev)
        
        # YENİ: _lane_type ve _ yerine değişkenleri yakalıyoruz
        lx, ly, rx, ry, lane_type, mask = lane_extraction(enh, cond=cond)
        
        steer, thr, radius, offset, info = self.ctrl.update(
            lx, ly, rx, ry, dt, bev.shape[:2], speed=speed, target_speed=20.0)
            
        if self.show_debug:
            # YENİ: lane_type ve mask değerlerini telem sözlüğüne ekliyoruz
            telem = dict(condition=cond, steer=steer, throttle=thr, radius=radius, 
                         offset=offset, lane_type=lane_type, mask=mask)
            vis = hud_overlay(frame_rgb, M, lx, ly, rx, ry, telem)
            cv2.imshow("lane debug", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
        ms = (time.perf_counter() - t0) * 1000
        return steer, thr, radius, offset, cond, ms, info["target_speed"]
