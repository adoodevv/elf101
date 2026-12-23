"""Elf-101: camera, item detector, hand detector and the packing node.

    source /opt/tros/humble/setup.bash
    source ~/elf101/install/setup.bash
    ros2 launch elf101_ros elf101.launch.py               # real arm
    ros2 launch elf101_ros elf101.launch.py arm_backend:=sim   # everything but the arm
    ros2 launch elf101_ros elf101.launch.py packing:=false     # vision only (calibration)

Browse to http://<board-ip>:8000 to see the camera with item boxes drawn on it.
"""
import json
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ITEM_TOPIC = "/hobot_dnn_detection"
HAND_TOPIC = "/hobot_mono2d_body_detection"


def _include(pkg, path, args=None):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory(pkg), path)),
        launch_arguments=(args or {}).items())


def _item_detector(context):
    """Write dnn_node_example's config with absolute paths into a temp file."""
    repo = os.path.expanduser(LaunchConfiguration("repo_dir").perform(context))
    # the newest model on the board: toys + hands, then hands, then sweets only
    name = LaunchConfiguration("item_config").perform(context)
    if not name:
        name = next((f"{m}_workconfig.json" for m in ("elf_items_toys", "elf_items_hand")
                     if os.path.isfile(os.path.join(repo, "models", f"{m}_bayese_640x640_nv12.bin"))),
                    "elf_items_workconfig.json")
    print(f"item detector config: {name}")
    with open(os.path.join(repo, "models", name)) as f:
        cfg = json.load(f)
    for key in ("model_file", "cls_names_list"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(repo, cfg[key])
    if not os.path.isfile(cfg["model_file"]):
        raise FileNotFoundError(f"item model not found: {cfg['model_file']}")
    parser = LaunchConfiguration("item_parser").perform(context)
    if parser:
        cfg["dnn_Parser"] = parser
    fd, path = tempfile.mkstemp(prefix="elf_items_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f)
    return [Node(
        package="dnn_node_example", executable="example", name="item_detector", output="screen",
        parameters=[{"config_file": path}, {"dump_render_img": 0}, {"feed_type": 1},
                    {"is_shared_mem_sub": 1}, {"msg_pub_topic_name": ITEM_TOPIC}],
        arguments=["--ros-args", "--log-level", "warn"])]


def generate_launch_description():
    tros = os.path.join("/opt/tros", os.getenv("TROS_DISTRO", "humble"))
    hand_dir = os.path.join(tros, "lib/mono2d_body_detection")
    hand_model = os.path.join(hand_dir, "config/multitask_body_head_face_hand_kps_960x544.hbm")
    return LaunchDescription([
        DeclareLaunchArgument("repo_dir", default_value=os.getenv("ELF101_DIR", "~/elf101")),
        DeclareLaunchArgument("arm_backend", default_value="lerobot"),
        DeclareLaunchArgument("packing", default_value="true"),
        DeclareLaunchArgument("autostart", default_value="false"),
        DeclareLaunchArgument("item_config", default_value="",
                              description="file in models/, e.g. elf_items_workconfig.json for items only"),
        DeclareLaunchArgument("item_parser", default_value="",
                              description="override dnn_Parser, e.g. yolov8"),
        DeclareLaunchArgument("mipi_channel", default_value="0"),
        DeclareLaunchArgument("hand_model", default_value=hand_model),

        # zero-copy shared memory for the image
        _include("hobot_shm", "launch/hobot_shm.launch.py"),
        # 1. camera: 960x544 NV12, the size the hand model expects
        _include("mipi_cam", "launch/mipi_cam.launch.py", {
            "mipi_image_width": "960", "mipi_image_height": "544",
            "mipi_io_method": "shared_mem", "mipi_frame_ts_type": "realtime",
            "mipi_channel": LaunchConfiguration("mipi_channel")}),
        # web view (JPEG for the browser, not one of the 4 working nodes)
        _include("hobot_codec", "launch/hobot_codec_encode.launch.py", {
            "codec_in_mode": "shared_mem", "codec_out_mode": "ros",
            "codec_sub_topic": "/hbmem_img", "codec_pub_topic": "/image"}),
        _include("websocket", "launch/websocket.launch.py", {
            "websocket_image_topic": "/image", "websocket_image_type": "mjpeg",
            "websocket_smart_topic": ITEM_TOPIC}),
        # 2. item detector on the BPU
        OpaqueFunction(function=_item_detector),
        # 3. hand detector on the BPU (D-Robotics' body/head/face/hand model). It opens its
        #    tracker configs as relative paths (config/iou2_*.json), so run it from its
        #    install directory instead of copying config/ into the current directory.
        Node(package="mono2d_body_detection", executable="mono2d_body_detection",
             name="hand_detector", output="screen", cwd=hand_dir,
             respawn=True, respawn_delay=2.0,      # the arm holds still until it is back
             # model_type 0 = this body/head/face/hand model. The node's own default is 1,
             # which reads the outputs as another model's and crashes on the first image.
             parameters=[{"model_file_name": LaunchConfiguration("hand_model")},
                         {"model_type": 0}, {"track_mode": 1},
                         {"is_shared_mem_sub": 1},
                         {"ai_msg_pub_topic_name": HAND_TOPIC}],
             arguments=["--ros-args", "--log-level", "warn"]),
        # 4. packing node
        Node(package="elf101_ros", executable="elf_node", name="elf_node", output="screen",
             condition=IfCondition(LaunchConfiguration("packing")),
             parameters=[{"repo_dir": LaunchConfiguration("repo_dir")},
                         {"arm_backend": LaunchConfiguration("arm_backend")},
                         {"autostart": LaunchConfiguration("autostart")}]),
    ])
