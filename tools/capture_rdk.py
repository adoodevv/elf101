"""Capture training photos with the RDK X5 camera module, on the board.

Takes frames from the same camera, at the same 960x544 size, that Elf-101 uses
when it runs, so the item detector is trained on exactly what it will see.

    # terminal 1 (SSH): camera + JPEG stream + web view
    source /opt/tros/humble/setup.bash
    ros2 launch mipi_cam mipi_cam_websocket.launch.py
    # watch the view at http://<board-ip>:8000 while you set up each shot

    # terminal 2 (SSH)
    source /opt/tros/humble/setup.bash
    python3 ~/elf101/tools/capture_rdk.py

Commands (type, then Enter):
  (just Enter)  save the current frame
  a             auto-save every --every seconds; type a again to stop
  q             quit

Photos go to ~/elf101/data/raw/ as rdk_0000.jpg, rdk_0001.jpg, ... Numbering
carries on from what's already there, so you can capture over several sessions.
Copy them to the laptop for labelling with:
    scp -r sunrise@<board-ip>:~/elf101/data/raw ./elf_photos
"""
import argparse
import os
import struct
import sys
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jpeg_size(data: bytes):
    """(width, height) from a JPEG's SOF marker, without decoding it."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None


class Capture(Node):
    def __init__(self, topic):
        super().__init__("elf_capture")
        self.lock = threading.Lock()
        self.latest = None          # (receive time, jpeg bytes)
        self.create_subscription(CompressedImage, topic, self.on_image, qos_profile_sensor_data)

    def on_image(self, msg):
        with self.lock:
            self.latest = (time.monotonic(), bytes(msg.data))

    def frame(self, max_age=1.0):
        with self.lock:
            if self.latest and time.monotonic() - self.latest[0] < max_age:
                return self.latest[1]
        return None


def next_index(out):
    nums = [int(f[4:8]) for f in os.listdir(out)
            if f.startswith("rdk_") and f.endswith(".jpg") and f[4:8].isdigit()]
    return max(nums) + 1 if nums else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--topic", default="/image_jpeg",
                    help="JPEG topic (mipi_cam_websocket.launch.py publishes /image_jpeg; "
                         "elf101.launch.py publishes /image)")
    ap.add_argument("--out", default=os.path.join(REPO, "data", "raw"))
    ap.add_argument("--every", type=float, default=2.0, help="seconds between auto-saves")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rclpy.init()
    node = Capture(a.topic)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    print(f"waiting for images on {a.topic} ...")
    t0 = time.monotonic()
    while node.frame() is None:
        if time.monotonic() - t0 > 10:
            sys.exit(f"no images on {a.topic} after 10 s: is mipi_cam_websocket.launch.py running?")
        time.sleep(0.1)
    size = jpeg_size(node.frame())
    print(f"camera OK, {size[0]}x{size[1]}" if size else "camera OK")
    if size and size != (960, 544):
        print("  note: Elf-101 runs the camera at 960x544; photos at another size still work "
              "for training, but matching sizes is best")

    n = next_index(a.out)
    saved = 0
    auto = threading.Event()

    def save():
        nonlocal n, saved
        data = node.frame()
        if data is None:
            print("  no fresh frame (camera stopped?)")
            return
        path = os.path.join(a.out, f"rdk_{n:04d}.jpg")
        with open(path, "wb") as f:
            f.write(data)
        n += 1
        saved += 1
        print(f"  saved {os.path.basename(path)}  ({saved} this session)")

    def auto_loop():
        while True:
            auto.wait()
            save()
            time.sleep(a.every)

    threading.Thread(target=auto_loop, daemon=True).start()
    print(f"saving to {a.out}, starting at rdk_{n:04d}.jpg")
    print("Enter = save, a = auto on/off, q = quit")
    try:
        while True:
            cmd = input().strip().lower()
            if cmd == "q":
                break
            if cmd == "a":
                if auto.is_set():
                    auto.clear()
                    print("  auto off")
                else:
                    print(f"  auto on, every {a.every:g} s (type a to stop)")
                    auto.set()
            elif cmd == "":
                save()
    except (KeyboardInterrupt, EOFError):
        pass
    print(f"{saved} photos saved this session in {a.out} (next: rdk_{n:04d}.jpg)")
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
