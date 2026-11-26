"""Capture training images of the hamper items with a laptop webcam (or any
USB camera). Pour a random mix into the tray, press SPACE to save a frame,
reshuffle, repeat. Aim for ~300 frames across different lighting and mixes.

    pip install opencv-python
    python tools/capture_images.py --out data/raw --cam 0

Keys: SPACE save, a toggle auto-save every 2 s, q quit.
"""
import argparse, os, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/raw")
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--size", type=int, default=1280, help="capture width")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cap = cv2.VideoCapture(a.cam)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.size)
n = len([f for f in os.listdir(a.out) if f.endswith(".jpg")])
auto, last = False, 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        print("camera read failed"); break
    view = frame.copy()
    cv2.putText(view, f"saved {n}  auto {'ON' if auto else 'off'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("capture", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("a"):
        auto = not auto
    if k == ord(" ") or (auto and time.time() - last > 2):
        cv2.imwrite(os.path.join(a.out, f"img_{n:04d}.jpg"), frame)
        n += 1; last = time.time()
cap.release(); cv2.destroyAllWindows()
