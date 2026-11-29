import os
# OpenCV (cv2) import edilmeden once Qt font uyarilarini susturur
os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"

import argparse
from pathlib import Path

import cv2
import numpy as np

WIN = "IPM Calibration"
BEV_W, BEV_H = 640, 360


def _noop(_val):
    pass


def format_ipm_snippet(ux, uy, ax, ay):
    return (
        "\n--- EN IYI DEGERLER (cv_pipeline.py -> _ipm_matrix) ---\n"
        "src = np.float32([\n"
        f"    [{ax:.2f} * w, {ay:.2f} * h], [{1.0 - ax:.2f} * w, {ay:.2f} * h],\n"
        f"    [{1.0 - ux:.2f} * w, {uy:.2f} * h], [{ux:.2f} * w, {uy:.2f} * h],\n"
        "])\n"
    )


def build_canvas(img, ux, uy, ax, ay):
    h, w = img.shape[:2]
    src = np.float32([
        [ax * w, ay * h],           # Sol Alt (Bottom-Left)
        [(1.0 - ax) * w, ay * h],   # Sag Alt (Bottom-Right)
        [(1.0 - ux) * w, uy * h],   # Sag Ust (Top-Right)
        [ux * w, uy * h],           # Sol Ust (Top-Left)
    ])
    dst = np.float32([[160, BEV_H], [480, BEV_H], [480, 0], [160, 0]])

    preview = img.copy()
    pts = src.astype(np.int32)
    cv2.polylines(preview, [pts], True, (0, 255, 0), 2)
    for label, (px, py) in zip(("BL", "BR", "TR", "TL"), pts):
        cv2.circle(preview, (int(px), int(py)), 4, (0, 200, 255), -1)
        cv2.putText(preview, label, (int(px) + 5, max(12, int(py) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    invalid_geom = uy >= ay or ux >= 0.49 or ax >= 0.49
    if invalid_geom:
        bev = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
        cv2.putText(bev, "Invalid trapezoid: ensure Top Y < Bot Y",
                    (40, BEV_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (60, 60, 255), 2, cv2.LINE_AA)
    else:
        try:
            M = cv2.getPerspectiveTransform(src, dst)
            bev = cv2.warpPerspective(img, M, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)
        except cv2.error:
            bev = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)

    # Side-by-side 640x360 tiles (total width 1280 gives trackbars plenty of room)
    left_tile = cv2.resize(preview, (BEV_W, BEV_H), interpolation=cv2.INTER_AREA)
    right_tile = bev

    for tile, title in (
        (left_tile, "1. Original Camera (Green Trapezoid)"),
        (right_tile, "2. Bird's-Eye View (640x360)"),
    ):
        cv2.rectangle(tile, (0, 0), (BEV_W, 28), (20, 20, 20), -1)
        cv2.putText(tile, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    top_row = np.hstack((left_tile, right_tile))

    # Spacious bottom status bar with clear, readable parameter values
    bar_h = 74
    bar = np.full((bar_h, BEV_W * 2, 3), (28, 28, 32), dtype=np.uint8)
    line1 = (
        f"Top Y: {uy:.2f} ({int(round(uy * 100))}%)   |   "
        f"Bot Y: {ay:.2f} ({int(round(ay * 100))}%)   |   "
        f"Top X Margin: {ux:.2f} ({int(round(ux * 100))}%)   |   "
        f"Bot X Margin: {ax:.2f} ({int(round(ax * 100))}%)"
    )
    line2 = (
        "Controls:  [Q / ESC / Enter / Close X / Ctrl+C] Exit & print values   |   "
        "[S] Print current values now"
    )
    cv2.putText(bar, line1, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (120, 255, 160), 2, cv2.LINE_AA)
    cv2.putText(bar, line2, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (210, 210, 220), 1, cv2.LINE_AA)

    return np.vstack((top_row, bar))


def main():
    default_img = Path(__file__).resolve().parent / "kalibrasyon.png"
    ap = argparse.ArgumentParser(description="Interactive IPM trapezoid calibration tool")
    ap.add_argument("--image", default=str(default_img), help="Path to camera frame image")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not load calibration image: {args.image}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    # Trackbar yazilarinin WSL/Qt arayuzunde duzgun gorunmesi icin once olusturup sonra boyutlandiriyoruz
    cv2.createTrackbar("Top Y (%)", WIN, 25, 100, _noop)
    cv2.createTrackbar("Bot Y (%)", WIN, 58, 100, _noop)
    cv2.createTrackbar("Top X (%)", WIN, 30, 49, _noop)
    cv2.createTrackbar("Bot X (%)", WIN, 0, 49, _noop)

    uy, ay, ux, ax = 0.25, 0.58, 0.30, 0.00
    cv2.imshow(WIN, build_canvas(img, ux, uy, ax, ay))
    cv2.resizeWindow(WIN, 1280, 620)

    print("IPM Calibration penceresi acildi.")
    print("Cikmak ve degerleri yazdirmak icin 'q', 'ESC', 'Enter', pencereyi kapatma veya Ctrl+C kullanin.")

    try:
        while True:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break

            uy = cv2.getTrackbarPos("Top Y (%)", WIN) / 100.0
            ay = cv2.getTrackbarPos("Bot Y (%)", WIN) / 100.0
            ux = cv2.getTrackbarPos("Top X (%)", WIN) / 100.0
            ax = cv2.getTrackbarPos("Bot X (%)", WIN) / 100.0

            canvas = build_canvas(img, ux, uy, ax, ay)
            cv2.imshow(WIN, canvas)

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q"), 13, 10):
                break
            if key in (ord("s"), ord("S")):
                print(format_ipm_snippet(ux, uy, ax, ay), flush=True)
    except KeyboardInterrupt:
        print("\nCtrl+C algilandi, mevcut degerler yazdiriliyor...")
    finally:
        cv2.destroyAllWindows()
        print(format_ipm_snippet(ux, uy, ax, ay), flush=True)


if __name__ == "__main__":
    main()