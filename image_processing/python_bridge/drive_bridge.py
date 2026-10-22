"""
drive_bridge.py  --  [YAKUP / Python]
Adaptive Image Processing for Autonomous Lane Keeping

Socket.IO server for the Udacity Self-Driving Car Simulator (Term 2 build).
  * listens on port 4567 for the `telemetry` event (Base64 JPEG frame + speed ...)
  * applies a synthetic adverse-weather effect (night | fog | glare | normal)
  * hands the frame to MATLAB (matlab.engine) -> process_frame_pipeline.m
  * emits `steer` with the steering_angle / throttle returned by MATLAB

Run:
    python drive_bridge.py --mode night
    python drive_bridge.py --no-matlab          # sim-only smoke test (steer=0)

Live weather switching: while running, type  n / f / g / 0  + Enter in this
console  (n=night, f=fog, g=glare, 0=normal).
"""
import argparse
import array
import os
import sys
import threading
import time
from base64 import b64decode
from functools import lru_cache
from io import BytesIO
# One worker thread owns the MATLAB engine (engine calls then never overlap and
# never block the Socket.IO event loop). Must be set BEFORE importing tpool.
os.environ.setdefault("EVENTLET_THREADPOOL_SIZE", "1")

import cv2
import eventlet
import eventlet.wsgi
from eventlet import tpool
import numpy as np
import socketio
from flask import Flask
from PIL import Image

# NOTE: do NOT call eventlet.monkey_patch(): we use a plain stdin thread
# for keyboard flags and a blocking MATLAB engine call.

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PORT = 4567
MATLAB_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "matlab_pipeline"))
VALID_MODES = ("normal", "night", "fog", "glare")
KEY_TO_MODE = {"n": "night", "f": "fog", "g": "glare", "0": "normal"}

_state = {"mode": "normal", "last_t": None, "eng": None,
          "busy": False, "pending": None, "dropped": 0,
          "fps_ema": None, "last_emit": None, "xfer_warned": False}
_rng = np.random.default_rng(42)
XFER_BUDGET_MS = 10.0            # Python->MATLAB transfer overhead target


@lru_cache(maxsize=4)
def _fog_transmission(h):
    """Per-row transmission t(y): far (top) -> low, near (bottom) -> high."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    return np.exp(-2.2 * (1.0 - 0.75 * ys))


@lru_cache(maxsize=4)
def _glare_maps(h, w):
    """Headlight blob + bloom (depends only on the image size -> cached)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = 0.72 * w, 0.52 * h
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (0.28 * w) ** 2)
    bloom = cv2.GaussianBlur(blob, (0, 0), 0.12 * w)
    return (1.1 * blob + 0.5 * bloom)[..., None].astype(np.float32)


# --------------------------------------------------------------------------
# Synthetic Weather Generator
# --------------------------------------------------------------------------
def apply_synthetic_weather(img, mode="normal"):
    """
    Apply a synthetic adverse-weather effect to an RGB uint8 image (H,W,3).

    mode : 'normal' -> unchanged
           'night'  -> gamma darkening + brightness scale + sensor noise
           'fog'    -> atmospheric scattering  I = J*t + A*(1-t), where the
                       transmission t decays towards the horizon (image top)
           'glare'  -> oncoming headlight: bright radial blob + bloom
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if mode == "normal":
        return img

    f = img.astype(np.float32) / 255.0
    h, w = f.shape[:2]

    if mode == "night":
        f = np.power(f, 2.2) * 0.35                      # darken, crush mids
        f += _rng.normal(0, 0.012, f.shape).astype(np.float32)  # sensor noise

    elif mode == "fog":
        airlight = 0.82
        t = _fog_transmission(h)                         # I = J*t + A*(1-t)
        f = f * t + airlight * (1.0 - t)

    elif mode == "glare":
        f = f * 0.85 + _glare_maps(h, w)

    return (np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)


# --------------------------------------------------------------------------
# Python <-> MATLAB helpers
# --------------------------------------------------------------------------
def init_matlab():
    """Start MATLAB once (slow, ~10 s), add the pipeline folder to the path
    and pick the fastest working frame-transfer method."""
    import matlab.engine
    print("[bridge] starting MATLAB engine ...")
    eng = matlab.engine.start_matlab()
    eng.addpath(MATLAB_DIR, nargout=0)
    print("[bridge] MATLAB ready, pipeline dir:", MATLAB_DIR)
    _state["pack"] = select_packer(eng)
    return eng


# --- frame packers: RGB (H,W,3) -> flat 1xN uint8 that MATLAB can reshape ---
# The image is flattened ONCE in C (row-major) order; MATLAB rebuilds it with
# reshape(flat,[C W H]) + permute([3 2 1]) (see process_frame_pipeline.m).
def _pack_numpy(flat):            # NumPy array handed straight to the engine
    return flat


def _pack_array(flat):            # array.array('B') over the raw bytes
    import matlab
    return matlab.uint8(array.array("B", flat.tobytes()))


def _pack_list(flat):             # flat Python list (still ~10x faster than nested)
    import matlab
    return matlab.uint8(flat.tolist())


PACKERS = ("numpy", _pack_numpy), ("array", _pack_array), ("list", _pack_list)


def select_packer(eng, n_trials=3):
    """Benchmark every packer on a dummy frame, keep the fastest one whose
    data arrives intact (numel and checksum verified inside MATLAB)."""
    dummy = _rng.integers(0, 256, (160, 320, 3), dtype=np.uint8).ravel()
    best = None
    for name, fn in PACKERS:
        try:
            t0 = time.perf_counter()
            for _ in range(n_trials):
                eng.workspace["tmp_chk"] = fn(dummy)
            ms = (time.perf_counter() - t0) / n_trials * 1000
            eng.eval("chk_=[numel(tmp_chk) sum(double(tmp_chk(:)))];", nargout=0)
            chk = eng.workspace["chk_"][0]
            ok = int(chk[0]) == dummy.size and int(chk[1]) == int(dummy.sum(dtype=np.int64))
        except Exception as exc:
            print(f"[bridge] packer '{name}' unavailable ({type(exc).__name__})")
            continue
        print(f"[bridge] packer '{name}': {ms:6.1f} ms/frame  {'OK' if ok else 'CORRUPT'}")
        if ok and (best is None or ms < best[1]):
            best = (name, ms, fn)
    if best is None:
        raise RuntimeError("no working Python->MATLAB frame packer")
    print(f"[bridge] using '{best[0]}' transfer ({best[1]:.1f} ms/frame)")
    if best[1] > XFER_BUDGET_MS:
        print(f"[bridge] WARNING: transfer {best[1]:.1f} ms exceeds the "
              f"{XFER_BUDGET_MS:.0f} ms budget (benchmark includes workspace write)")
    return best[2]


def reset_matlab_state():
    """Clear PID / temporal-smoothing memory (call on every simulator restart)."""
    if _state["eng"] is not None:
        _state["eng"].reset_pid_state(nargout=0)


def run_pipeline(img, speed, dt):
    """Call MATLAB orchestrator (runs on the engine thread).
    Returns (steer, throttle, radius, offset, cond, matlab_ms, target_speed)."""
    eng = _state["eng"]
    if eng is None:  # --no-matlab smoke test
        return 0.0, 0.2, float("inf"), 0.0, "n/a", 0.0, 0.0
    h, w, c = img.shape
    flat = np.ascontiguousarray(img, dtype=np.uint8).ravel()   # 1-D, row-major
    steer, throttle, radius, offset, cond, ml_ms, tgt = eng.process_frame_pipeline(
        _state["pack"](flat), float(h), float(w), float(c),
        float(speed), float(dt), False, False, nargout=7)
    return (float(steer), float(throttle), float(radius), float(offset),
            str(cond), float(ml_ms), float(tgt))


def compute(data, dt, mode):
    """Everything heavy for one frame; executed on the single engine thread so
    the Socket.IO loop stays responsive (and can drop stale frames)."""
    speed = float(data["speed"])
    img = np.array(Image.open(BytesIO(b64decode(data["image"]))).convert("RGB"))
    img = apply_synthetic_weather(img, mode)
    t_call = time.perf_counter()
    try:
        out = run_pipeline(img, speed, dt)
    except Exception as exc:          # never let one bad frame kill the loop
        print("[bridge] pipeline error:", exc)
        out = (0.0, 0.1, float("inf"), 0.0, "err", 0.0, 0.0)
    call_ms = (time.perf_counter() - t_call) * 1000   # transfer + MATLAB
    return speed, out, call_ms


# --------------------------------------------------------------------------
# Socket.IO server
# --------------------------------------------------------------------------
sio = socketio.Server()
app = Flask(__name__)


def send_control(steering_angle, throttle):
    sio.emit("steer",
             data={"steering_angle": str(steering_angle),
                   "throttle": str(throttle)},
             skip_sid=True)


@sio.on("connect")
def connect(sid, environ):
    print("[bridge] simulator connected:", sid)
    _state.update(last_t=None, fps_ema=None, last_emit=None,
                  pending=None, dropped=0)
    if _state["eng"] is not None:     # fresh PID / smoothing memory
        tpool.execute(reset_matlab_state)
    send_control(0.0, 0.0)


def handle_frame(t_rx, data):
    """Process one frame and emit the command. t_rx = arrival time."""
    now = time.perf_counter()
    dt = 0.05 if _state["last_t"] is None else max(now - _state["last_t"], 1e-3)
    _state["last_t"] = now
    mode = _state["mode"]

    speed, (steer, thr, radius, offset, cond, ml_ms, tgt), call_ms = \
        tpool.execute(compute, data, dt, mode)
    send_control(steer, thr)

    t_tx = time.perf_counter()
    latency_ms = (t_tx - t_rx) * 1000                 # arrival -> command sent
    xfer_ms = max(call_ms - ml_ms, 0.0)               # engine call overhead
    if _state["last_emit"] is not None:               # effective control rate
        fps = 1.0 / max(t_tx - _state["last_emit"], 1e-3)
        prev = _state["fps_ema"]
        _state["fps_ema"] = fps if prev is None else 0.8 * prev + 0.2 * fps
    _state["last_emit"] = t_tx

    if xfer_ms > XFER_BUDGET_MS and not _state["xfer_warned"] and ml_ms > 0:
        _state["xfer_warned"] = True
        print(f"[bridge] WARNING: engine call overhead {xfer_ms:.1f} ms > "
              f"{XFER_BUDGET_MS:.0f} ms")

    fps_txt = "  --" if _state["fps_ema"] is None else f"{_state['fps_ema']:4.1f}"
    print(f"[{mode:<6}|{cond:<5}] {fps_txt} FPS | lat {latency_ms:5.1f} ms "
          f"(ml {ml_ms:5.1f} xf {xfer_ms:4.1f}) | steer {steer:+.3f} | "
          f"thr {thr:.2f} | v {speed:4.1f}/{tgt:4.1f} mph | "
          f"drop {_state['dropped']}")


@sio.on("telemetry")
def telemetry(sid, data):
    if not data:                      # manual-mode ping from simulator
        sio.emit("manual", data={}, skip_sid=True)
        return
    item = (time.perf_counter(), data)
    if _state["busy"]:
        # MATLAB is still working: keep ONLY the newest frame, drop older ones.
        if _state["pending"] is not None:
            _state["dropped"] += 1
        _state["pending"] = item
        return
    _state["busy"] = True
    try:
        while item is not None:
            handle_frame(*item)
            item, _state["pending"] = _state["pending"], None   # newest frame only
    finally:
        _state["busy"] = False


# --------------------------------------------------------------------------
# Keyboard flags (console)
# --------------------------------------------------------------------------
def keyboard_thread():
    print("[bridge] weather keys: n=night f=fog g=glare 0=normal (+Enter)")
    for line in sys.stdin:
        key = line.strip().lower()
        if key in KEY_TO_MODE:
            _state["mode"] = KEY_TO_MODE[key]
            print("[bridge] weather ->", _state["mode"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", default="normal", choices=VALID_MODES)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-matlab", action="store_true",
                    help="skip MATLAB (steer=0), for connectivity tests")
    args = ap.parse_args()

    _state["mode"] = args.mode
    if not args.no_matlab:
        # create the engine ON the worker thread that will keep using it
        _state["eng"] = tpool.execute(init_matlab)

    threading.Thread(target=keyboard_thread, daemon=True).start()

    wsgi_app = socketio.WSGIApp(sio, app)
    print(f"[bridge] listening on port {args.port}; start the simulator "
          f"(Autonomous Mode)")
    eventlet.wsgi.server(eventlet.listen(("", args.port)), wsgi_app)


if __name__ == "__main__":
    main()
