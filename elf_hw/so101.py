"""The real SO-101, through LeRobot's SO101Follower (the class the official Hugging
Face SO-101 guide uses for lerobot-calibrate and lerobot-teleoperate).

It reuses the calibration you already made with lerobot-calibrate: same port, same
robot id. Nothing here recalibrates; if the motors and the calibration file disagree
it stops and tells you to run the official calibration again.

On the RDK X5 (Ubuntu 22.04, Python 3.10, ROS 2 Humble) install LeRobot 0.4.4, the
newest release that still supports Python 3.10; it has the same SO101Follower API
as the current release. See docs/ARM_SETUP.md.
"""
from __future__ import annotations

import os
from pathlib import Path

from elf_core.arm import MOTORS


def find_calibration_dir(robot_id: str, configured: str | None = None) -> Path | None:
    """LeRobot >= 0.4 keeps follower calibrations in .../robots/so_follower/; older
    versions used .../robots/so101_follower/. Use whichever holds <id>.json."""
    if configured:
        return Path(os.path.expanduser(configured))
    root = Path(os.getenv("HF_LEROBOT_CALIBRATION",
                          Path(os.getenv("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")) / "calibration"))
    root = root.expanduser()
    for sub in ("so_follower", "so101_follower"):
        d = root / "robots" / sub
        if (d / f"{robot_id}.json").is_file():
            return d
    return None


class LeRobotBackend:
    def __init__(self, port: str, robot_id: str, calibration_dir: str | None = None,
                 max_joint_step_deg: float = 20.0):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        cal_dir = find_calibration_dir(robot_id, calibration_dir)
        if cal_dir is None:
            raise FileNotFoundError(
                f"No calibration file '{robot_id}.json' found. Copy it from the laptop "
                f"(~/.cache/huggingface/lerobot/calibration/robots/...) or run the official "
                f"calibration: lerobot-calibrate --robot.type=so101_follower "
                f"--robot.port={port} --robot.id={robot_id}")
        # LeRobot's own safety clamp, as a second line behind ElfArm's smooth moves:
        # no joint target more than max_joint_step_deg from where the joint is now.
        # The gripper is left free so it can keep squeezing an item.
        cap = {m: float(max_joint_step_deg) for m in MOTORS}
        cap["gripper"] = 100.0
        self.config = SO101FollowerConfig(port=port, id=robot_id, calibration_dir=cal_dir,
                                          use_degrees=True, max_relative_target=cap)
        self.robot = SO101Follower(self.config)
        self._last: dict | None = None

    def connect(self) -> None:
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            self.robot.disconnect()
            raise RuntimeError(
                "The motors' calibration doesn't match the calibration file. Run "
                "lerobot-calibrate --robot.type=so101_follower "
                f"--robot.port={self.config.port} --robot.id={self.config.id}")

    def read(self) -> dict:
        obs = self.robot.get_observation()
        return {m: float(obs[f"{m}.pos"]) for m in MOTORS}

    def write(self, goal: dict) -> None:
        # always send all six motors: LeRobot's clamp expects the full set
        full = dict(self._last or self.read())
        full.update(goal)
        self._last = full
        self.robot.send_action({f"{m}.pos": float(full[m]) for m in MOTORS})

    def torque(self, on: bool) -> None:
        bus = self.robot.bus
        if on:
            # aim every servo at where it already is before powering it, so nothing jumps
            bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
            bus.enable_torque()
        else:
            bus.disable_torque()
        self._last = None

    def disconnect(self, release_torque: bool = True) -> None:
        """release_torque=False leaves the servos holding their last target, so an arm
        that isn't folded at rest doesn't fall."""
        if self.robot.is_connected:
            self.robot.config.disable_torque_on_disconnect = release_torque
            self.robot.disconnect()
