"""
bench_pipeline.py -- offline per-stage latency / FPS benchmark (no simulator).

    python bench_pipeline.py                 # synthetic road frame
    python bench_pipeline.py --image road.jpg --n 300
"""
import argparse
import statistics as st
import time
from base64 import b64decode, b64encode
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

import cv_pipeline as cp
from weather import apply_synthetic_weather, VALID_MODES


def synth_road(h=160, w=320):
    """Perspective road: grey asphalt, two white edge lines, dashed centre."""
    img = np.full((h, w, 3), (95, 95, 100), np.uint8)
    img[:78] = (150, 180, 220)                              # sky
    for y in range(78, h):
        t = (y - 78) / (h - 78)
        cx = w / 2
        half = 20 + t * 130
        for off, wd in ((-half, 2 + 4 * t), (half, 2 + 4 * t)):
            x = int(cx + off)
            img[y, max(0, x - int(wd)):x + int(wd)] = 255
        if int(y / 6) % 2 == 0:
            img[y, int(cx - 1 - 2 * t):int(cx + 1 + 2 * t)] = (255, 255, 255)
    return img


def timed(fn, n):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1000)
    return ts


def row(name, ts):
    ts = sorted(ts)
    print(f"  {name:<18} mean {st.mean(ts):6.2f}  p50 {ts[len(ts)//2]:6.2f}  "
          f"p95 {ts[int(len(ts)*.95)]:6.2f}  max {ts[-1]:6.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    rgb = (np.array(Image.open(a.image).convert("RGB").resize((320, 160)))
           if a.image else synth_road())
    buf = BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=90)
    b64 = b64encode(buf.getvalue())
    print(f"frame {rgb.shape[1]}x{rgb.shape[0]}, jpeg {len(b64)/1024:.1f} KiB, n={a.n}")

    for mode in VALID_MODES:
        print(f"\n[{mode}]")
        pipe = cp.LanePipeline()
        dec = lambda: np.array(Image.open(BytesIO(b64decode(b64))).convert("RGB"))
        wx = apply_synthetic_weather(rgb, mode)
        for _ in range(10): pipe.process(wx, 10.0, 0.05)       # warm-up

        row("jpeg decode", timed(dec, a.n))
        row("weather fx", timed(lambda: apply_synthetic_weather(rgb, mode), a.n))
        bev, _ = cp.ipm_transform(wx)
        row("IPM", timed(lambda: cp.ipm_transform(wx), a.n))
        enh, cond = cp.low_level_enhance(bev)
        row(f"enhance({cond})", timed(lambda: cp.low_level_enhance(bev), a.n))
        lx, ly, rx, ry, lt, _ = cp.lane_extraction(enh, cond=cond)
        row("lane extract", timed(lambda: cp.lane_extraction(enh, cond=cond), a.n))
        row("poly+PID", timed(lambda: pipe.ctrl.update(lx, ly, rx, ry, 0.05, bev.shape[:2], 10.0), a.n))

        tot = timed(lambda: pipe.process(wx, 10.0, 0.05), a.n)
        row("PIPELINE total", tot)
        e2e = timed(lambda: pipe.process(apply_synthetic_weather(dec(), mode), 10.0, 0.05), a.n)
        row("END-TO-END", e2e)
        print(f"  lane pts L/R {len(lx)}/{len(rx)}  type {lt}  "
              f"-> max rate {1000/st.mean(e2e):.1f} FPS (pipeline only {1000/st.mean(tot):.1f})")


if __name__ == "__main__":
    main()
