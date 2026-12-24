"""Loads config/elf.json and builds the objects the tools and the ROS node share."""
from __future__ import annotations

import json
import os

from .arm import ArmConfig
from .kinematics import URDF_TCP, SO101Kinematics
from .packer import PackerConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(REPO, "config", "elf.json")


def load(path: str | None = None) -> dict:
    with open(path or DEFAULT_PATH) as f:
        cfg = json.load(f)
    cfg["_path"] = os.path.abspath(path or DEFAULT_PATH)
    return cfg


def save(cfg: dict) -> None:
    data = {k: v for k, v in cfg.items() if not k.startswith("_")}
    tmp = cfg["_path"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, cfg["_path"])


def repo_path(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(REPO, rel)


def kinematics(cfg: dict) -> SO101Kinematics:
    tcp = cfg["arm"].get("tcp")
    return SO101Kinematics(tuple(map(tuple, tcp)) if tcp else URDF_TCP)


def arm_config(cfg: dict) -> ArmConfig:
    return ArmConfig.from_dict(cfg["arm"], cfg["gripper"], cfg["motion"], cfg["poses"])


def packer_config(cfg: dict) -> PackerConfig:
    it = cfg["items"]
    return PackerConfig(min_conf=it.get("min_conf", 0.6), grasp_height_m=it.get("grasp_height_m", {}),
                        look_from_hamper=cfg["motion"].get("look_from_hamper", False),
                        open_pct=it.get("open_pct", {}), size_mm=it.get("size_mm", {}),
                        floor_px=cfg.get("tray", {}).get("floor_px", []),
                        jaw_mm_per_pct=cfg["gripper"].get("max_opening_mm", 54) / 100,
                        default_open_pct=cfg["gripper"].get("open_pct", 70))
