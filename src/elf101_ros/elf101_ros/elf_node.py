"""Elf-101's own ROS 2 node: the packing loop.

The other three nodes are D-Robotics' C++ nodes, unchanged:
  mipi_cam               camera -> /hbmem_img (shared memory)
  dnn_node_example       item YOLO on the BPU -> /hobot_dnn_detection
  mono2d_body_detection  body/hand boxes on the BPU -> /hobot_mono2d_body_detection

This node subscribes to both detection topics, runs the motion gate (hand pause +
GPIO stop button), drives the SO-101 through LeRobot and keeps the hamper ledger.

Topics out:  /elf/status (std_msgs/String), /elf/hampers (std_msgs/String, JSON),
             /elf/workspace_clear (std_msgs/Bool)
Services:    /elf/start, /elf/pause, /elf/reset_stop, /elf/reset_ledger (std_srvs/Trigger)
Parameters:  repo_dir (where elf101 is cloned), config (default <repo>/config/elf.json),
             arm_backend: "lerobot" or "sim" (sim = everything but the arm moving),
             autostart: start packing as soon as the arm is ready.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

try:
    from ai_msgs.msg import PerceptionTargets
except ImportError:  # pragma: no cover - only on machines without TogetheROS
    PerceptionTargets = None


class ElfNode(Node):
    def __init__(self):
        super().__init__("elf_node")
        repo = os.path.expanduser(self.declare_parameter(
            "repo_dir", os.getenv("ELF101_DIR", "~/elf101")).value)
        sys.path.insert(0, repo)
        from elf_core import config as C
        from elf_core.arm import ElfArm
        from elf_core.guard import MotionGate
        from elf_core.ledger import Ledger
        from elf_core.packer import Packer
        from elf_core.table import TableModel

        self.cfg = cfg = C.load(self.declare_parameter("config", "").value or None)
        backend_kind = self.declare_parameter("arm_backend", "lerobot").value
        self.running = bool(self.declare_parameter("autostart", False).value)
        files = cfg["files"]

        hg = cfg["hand_guard"]
        # both BPU models watch for hands: D-Robotics' body/hand model and our own detector
        self.gate = MotionGate(max_age=hg["max_age_s"], resume_delay=hg["resume_s"], sources=("hand", "item"))
        self.item_hand_conf = hg.get("item_min_conf", 0.3)
        self.hand_types = hg["types"]
        self.item_hand_px = hg.get("item_min_px", 16)
        self.hamper_px = hg.get("hamper_px", [])
        self.hamper_conf = hg.get("hamper_min_conf", 0.75)
        self.classes = cfg["items"]["classes"]

        os.makedirs(C.repo_path(files["log_dir"]), exist_ok=True)
        self.log_file = open(os.path.join(C.repo_path(files["log_dir"]),
                                          time.strftime("run-%Y%m%d-%H%M%S.jsonl")), "a")
        self._last_hand_seen: float | None = None
        self.at_rest = False
        self._hand_was_present = {"hand": False, "item": False}

        # ---- arm
        if backend_kind == "sim":
            from elf_core.sim import SimBackend
            self.backend = SimBackend(cfg["poses"].get("rest") or None)
            self.backend.object_width_pct = 30.0
        else:
            from elf_hw.so101 import LeRobotBackend
            a = cfg["arm"]
            self.backend = LeRobotBackend(a["port"], a["id"], a.get("calibration_dir"))
            self.backend.connect()
        self.arm = ElfArm(self.backend, C.arm_config(cfg), C.kinematics(cfg), gate=self.gate,
                          on_pause=self._on_pause)

        # ---- ledger, table, packer
        self.ledger = Ledger.from_config(C.repo_path(files["recipe"]), C.repo_path(files["ledger_state"]))
        table = TableModel.load(C.repo_path(files["table"]))
        self.packer = Packer(self.ledger, self.arm, table, C.packer_config(cfg),
                             log=lambda m: self.get_logger().info(m))

        # ---- stop button
        self.button = None
        e = cfg["estop"]
        try:
            if not e.get("enabled", True):
                raise LookupError
            from elf_hw.estop import EStopButton
            self.button = EStopButton(e["pin"], e["pressed_level"], on_press=self._on_button)
            self.button.start()
        except LookupError:
            self.get_logger().warn("NO STOP BUTTON (estop.enabled is false in config/elf.json). To stop: "
                                   "put a hand in view, call /elf/pause, or switch off the arm's power.")
        except ImportError:
            self.get_logger().warn("Hobot.GPIO not available: no stop button (fine on a laptop)")

        # ---- ROS interfaces
        self._det_lock = threading.Lock()
        self._dets: list[tuple[float, list]] = []     # (receive time, detections), newest last
        self._jpeg: tuple[float, bytes] | None = None  # (receive time, newest camera picture)
        self.pub_status = self.create_publisher(String, "/elf/status", 10)
        self.pub_hampers = self.create_publisher(String, "/elf/hampers", 10)
        self.pub_clear = self.create_publisher(Bool, "/elf/workspace_clear", 10)
        if PerceptionTargets is None:
            raise RuntimeError("ai_msgs not found: source /opt/tros/humble/setup.bash")
        self.create_subscription(PerceptionTargets, cfg["detector"]["topic"], self._on_items, 10)
        self.create_subscription(PerceptionTargets, hg["topic"], self._on_hands, 10)
        self.create_subscription(CompressedImage, cfg["detector"].get("image_topic", "/image"),
                                 self._on_image, qos_profile_sensor_data)
        for name, fn in (("start", self._srv_start), ("pause", self._srv_pause),
                         ("reset_stop", self._srv_reset_stop), ("reset_ledger", self._srv_reset_ledger)):
            self.create_service(Trigger, f"/elf/{name}", fn)
        self.status("Ready. Call /elf/start to begin." if not self.running else "Starting.")

    # ------------------------------------------------------------ callbacks
    def _on_items(self, msg):
        from elf_core.perception import detections
        with self._det_lock:
            self._dets.append((time.monotonic(), detections(msg, self.classes)))
            del self._dets[:-10]
        self._hand_report(msg, "item", self.item_hand_conf, self.item_hand_px, self.hamper_px)

    def _on_image(self, msg):
        self._jpeg = (time.monotonic(), bytes(msg.data))

    def _on_hands(self, msg):
        self._hand_report(msg, "hand", 0.0)

    def _hand_report(self, msg, source: str, min_conf: float, min_px: float = 0.0, zones=()) -> None:
        from elf_core.perception import hand_present
        now = time.monotonic()
        present = hand_present(msg, self.hand_types, min_conf, min_px, zones, self.hamper_conf)
        self.gate.update(not present, now, source)
        if present and not self._hand_was_present[source]:
            self._last_hand_seen = now
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.event("hand_in", seen_by=source, image_stamp=stamp, wall=time.time())
            self.packer.tray_changed()          # someone is reaching into the tray
        if not present and self._hand_was_present[source]:
            self.event("hand_out", seen_by=source)
        self._hand_was_present[source] = present
        self.pub_clear.publish(Bool(data=not any(self._hand_was_present.values())))

    def _on_pause(self, t):
        lat = None if self._last_hand_seen is None else round((t - self._last_hand_seen) * 1000, 1)
        self.event("arm_paused", ms_after_hand_msg=lat, estop=self.gate.estop)

    def _on_button(self, t):
        self.gate.press_estop()
        self.event("stop_button")
        self.status("STOPPED by the stop button. Release it and call /elf/reset_stop.")

    # ------------------------------------------------------------ services
    def _srv_start(self, req, res):
        if self.gate.estop:
            res.success, res.message = False, "Stop button latched: call /elf/reset_stop first."
        else:
            self.running = True
            res.success, res.message = True, "Packing."
        return res

    def _srv_pause(self, req, res):
        self.running = False
        res.success, res.message = True, "Will pause after the current item."
        return res

    def _srv_reset_stop(self, req, res):
        if self.button is not None and self.button.pressed():
            res.success, res.message = False, "The button is still pressed."
            return res
        self.gate.reset()
        self.event("stop_reset")
        res.success, res.message = True, "Stop reset. Call /elf/start to carry on."
        return res

    def _srv_reset_ledger(self, req, res):
        if self.running:
            res.success, res.message = False, "Pause first."
            return res
        self.ledger.counts = [{k: 0 for k in self.ledger.recipe} for _ in range(self.ledger.hampers)]
        self.ledger.save()
        self.publish_hampers([])
        res.success, res.message = True, "Counts cleared for a new set of hampers."
        return res

    # ------------------------------------------------------------ helpers
    def status(self, text: str) -> None:
        self.get_logger().info(text)
        self.pub_status.publish(String(data=text))

    def event(self, kind: str, **kw) -> None:
        self.log_file.write(json.dumps({"t": round(time.monotonic(), 3), "event": kind, **kw}) + "\n")
        self.log_file.flush()

    def publish_hampers(self, dets) -> None:
        tray: dict[str, int] = {}
        for l in self.packer.locate(dets):
            tray[l.item.label] = tray.get(l.item.label, 0) + 1
        self.pub_hampers.publish(String(data=json.dumps(self.ledger.summary(tray))))

    def fresh_detections(self, after: float, timeout: float = 3.0):
        """Newest detection list received after `after` while the workspace is clear."""
        deadline = time.monotonic() + timeout
        need = self.cfg["detector"].get("frames", 3)
        while time.monotonic() < deadline and rclpy.ok():
            with self._det_lock:
                fresh = [d for t, d in self._dets if t > after]
            if len(fresh) >= need:
                return fresh[-1]
            time.sleep(0.03)
        return None

    def camera_picture(self, after: float, timeout: float = 1.0):
        """Newest camera picture (BGR) received after `after`: shows which way the toys lie."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and rclpy.ok():
            j = self._jpeg
            if j and j[0] > after:
                import cv2
                import numpy as np
                return cv2.imdecode(np.frombuffer(j[1], np.uint8), cv2.IMREAD_COLOR)
            time.sleep(0.03)
        self.get_logger().warn("no camera picture: guessing which way the toys lie from their boxes")
        return None

    # ------------------------------------------------------------ main loop
    def run(self) -> None:
        from elf_core.arm import EStopError
        at_rest = False
        while rclpy.ok():
            if self.gate.estop or not (self.running or self.arm.at_hamper):
                time.sleep(0.1)
                continue
            try:
                if not self.running:            # paused while over a hamper: fold to rest first
                    self.arm.rest()
                    at_rest = self.at_rest = True
                    continue
                if not at_rest:
                    self.status("Moving to rest.")
                    self.arm.rest()
                    at_rest = self.at_rest = True
                # the arm is out of the camera's view now; wait for a clear, settled frame
                # (at rest, or over a hamper after a drop: see motion.look_from_hamper)
                settle = 0.1 if self.arm.at_hamper else self.cfg["detector"]["settle_s"]
                t0 = time.monotonic() + settle
                warn_at = time.monotonic() + 3.0
                while not self.gate.may_move(time.monotonic()) or time.monotonic() < t0:
                    if self.gate.estop or not rclpy.ok():
                        break
                    time.sleep(0.05)
                    if time.monotonic() > warn_at:
                        warn_at = time.monotonic() + 5.0
                        self.status(self.gate.why_blocked(time.monotonic()))
                    if not self.gate.may_move(time.monotonic()):
                        t0 = time.monotonic() + settle
                dets = self.fresh_detections(after=t0)
                if dets is None:
                    self.status("No detections from the item detector. Is it running?")
                    continue
                image = self.camera_picture(after=t0) if self.packer.cfg.size_mm else None
                self.at_rest = False
                result = self.packer.step(dets, image)     # ends at rest or over a hamper
                self.at_rest = not self.arm.at_hamper
                self.event("cycle", **{k: v for k, v in result.items()},
                           pick=self.packer.history[-1] if result["action"] not in ("idle", "done") else None)
                self.status(result["message"])
                self.publish_hampers(dets)
                if result["action"] in ("idle", "done"):
                    time.sleep(1.0)
            except EStopError:
                at_rest = False
                self.at_rest = False
                self.running = False
                self.status("STOPPED by the stop button. Release it and call /elf/reset_stop.")
            except Exception as e:  # keep the node alive, stop packing, report
                self.running = False
                at_rest = False
                self.at_rest = False
                self.get_logger().error(f"packing stopped: {e!r}")
                self.status(f"Packing stopped: {e}")

    def shutdown(self) -> None:
        """Back to rest if the hand guard is still live, then release torque. If the arm
        can't get to rest safely, leave the servos holding where they are rather than
        letting the arm drop."""
        self.running = False
        if self.button:
            self.button.close()
        if not self.gate.estop and rclpy.ok():
            timer = threading.Timer(15.0, self.arm.abort.set)
            timer.start()
            try:
                self.arm.rest()
                self.at_rest = True
            except Exception as e:
                self.get_logger().warn(f"couldn't return to rest: {e}")
            timer.cancel()
        if hasattr(self.backend, "disconnect"):
            if not self.at_rest:
                self.get_logger().warn("Arm not at rest: leaving torque on so it doesn't drop.")
            self.backend.disconnect(release_torque=self.at_rest)
        self.log_file.close()


def main():
    rclpy.init()
    node = ElfNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
