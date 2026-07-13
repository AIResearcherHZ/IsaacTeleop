# 完整双臂+双手重定向示例:两个 SE3 重定向器控制左右臂末端位姿,两个灵巧手重定向器控制手指,
# 最后用 TensorReorderer 拼成 Isaac Lab 需要的单个动作向量。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python full_bimanual_reordering_example.py,戴上 VR 头显后终端打印动作张量,
# 浏览器打开 http://localhost:8090(--viz-port 可改)查看实时手部骨骼与关节可视化。

import sys
import time
import argparse
import contextlib
from types import SimpleNamespace
from pathlib import Path
import numpy as np

from isaacteleop.retargeting_engine.deviceio_source_nodes import HandsSource
from isaacteleop.retargeters import (
    DexHandRetargeter,
    DexHandRetargeterConfig,
    Se3AbsRetargeter,
    Se3RetargeterConfig,
    TensorReorderer,
)
from isaacteleop.retargeting_engine.interface import OutputCombiner
from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig
from isaacteleop.retargeting_engine_ui import MultiRetargeterTuningUIImGui
from isaacteleop.retargeting_engine.tensor_types import HandInputIndex

from debug_viz_server import DebugVizServer


def extract_hand_skeleton(group):
    if group.is_none:
        return None
    return {
        "pos": np.from_dlpack(group[HandInputIndex.JOINT_POSITIONS]).tolist(),
        "valid": np.from_dlpack(group[HandInputIndex.JOINT_VALID]).tolist(),
    }


def main():
    print("\n" + "=" * 80)
    print("  Full Bimanual Retargeting Example (Arms + Hands)")
    print("=" * 80)
    print("Demonstrates flattening 4 retargeters (2 arms, 2 hands) into one tensor.")
    print("=" * 80 + "\n")

    parser = argparse.ArgumentParser(description="Full Bimanual Retargeting Example")
    parser.add_argument("--left-urdf", type=str, help="Path to left hand URDF")
    parser.add_argument("--right-urdf", type=str, help="Path to right hand URDF")
    parser.add_argument(
        "--left-config", type=str, help="Path to left hand retargeting config (YAML)"
    )
    parser.add_argument(
        "--right-config", type=str, help="Path to right hand retargeting config (YAML)"
    )
    parser.add_argument(
        "--enable-tuning", action="store_true", help="Enable retargeting tuning UI"
    )
    parser.add_argument(
        "--viz-port",
        type=int,
        default=8090,
        help="Port for the live debug visualization web page",
    )
    args = parser.parse_args()

    config_dir = Path(__file__).parent / "config" / "dex_retargeting"
    left_yaml = (
        Path(args.left_config)
        if args.left_config
        else config_dir / "hand_left_config.yml"
    )
    right_yaml = (
        Path(args.right_config)
        if args.right_config
        else config_dir / "hand_right_config.yml"
    )
    left_urdf_path = (
        Path(args.left_urdf) if args.left_urdf else config_dir / "left_robot_hand.urdf"
    )
    right_urdf_path = (
        Path(args.right_urdf)
        if args.right_urdf
        else config_dir / "right_robot_hand.urdf"
    )


    hands = HandsSource(name="hands")


    left_hand_cfg = DexHandRetargeterConfig(
        hand_retargeting_config=str(left_yaml),
        hand_urdf=str(left_urdf_path),
        hand_side="left",
        parameter_config_path="/tmp/left_hand_params.json",
    )
    left_hand_retargeter = DexHandRetargeter(left_hand_cfg, name="left_hand")

    right_hand_cfg = DexHandRetargeterConfig(
        hand_retargeting_config=str(right_yaml),
        hand_urdf=str(right_urdf_path),
        hand_side="right",
        parameter_config_path="/tmp/right_hand_params.json",
    )
    right_hand_retargeter = DexHandRetargeter(right_hand_cfg, name="right_hand")


    left_arm_cfg = Se3RetargeterConfig(
        input_device="hand_left",
        target_offset_roll=0.0,
        target_offset_pitch=0.0,
        target_offset_yaw=0.0,
    )
    left_arm_retargeter = Se3AbsRetargeter(left_arm_cfg, name="left_arm")

    right_arm_cfg = Se3RetargeterConfig(
        input_device="hand_right",
        target_offset_roll=0.0,
        target_offset_pitch=0.0,
        target_offset_yaw=0.0,
    )
    right_arm_retargeter = Se3AbsRetargeter(right_arm_cfg, name="right_arm")


    left_hand_connected = left_hand_retargeter.connect(
        {HandsSource.LEFT: hands.output(HandsSource.LEFT)}
    )
    right_hand_connected = right_hand_retargeter.connect(
        {HandsSource.RIGHT: hands.output(HandsSource.RIGHT)}
    )

    left_arm_connected = left_arm_retargeter.connect(
        {"hand_left": hands.output(HandsSource.LEFT)}
    )
    right_arm_connected = right_arm_retargeter.connect(
        {"hand_right": hands.output(HandsSource.RIGHT)}
    )


    left_arm_elements = [
        f"left_ee_{x}" for x in ["px", "py", "pz", "rx", "ry", "rz", "rw"]
    ]
    right_arm_elements = [
        f"right_ee_{x}" for x in ["px", "py", "pz", "rx", "ry", "rz", "rw"]
    ]


    full_action_order = []
    full_action_order.extend(left_arm_elements)

    full_action_order.extend(left_hand_retargeter._hand_joint_names)

    full_action_order.extend(right_arm_elements)

    full_action_order.extend(right_hand_retargeter._hand_joint_names)

    print(f"Total Action Dimension: {len(full_action_order)}")

    reorderer = TensorReorderer(
        input_config={
            "left_arm_pose": left_arm_elements,
            "right_arm_pose": right_arm_elements,
            "left_hand_joints": left_hand_retargeter._hand_joint_names,
            "right_hand_joints": right_hand_retargeter._hand_joint_names,
        },
        output_order=full_action_order,
        name="final_flatten",
        input_types={
            "left_arm_pose": "array",
            "right_arm_pose": "array",
        },
    )

    reorderer_connected = reorderer.connect(
        {
            "left_arm_pose": left_arm_connected.output("ee_pose"),
            "right_arm_pose": right_arm_connected.output("ee_pose"),
            "left_hand_joints": left_hand_connected.output("hand_joints"),
            "right_hand_joints": right_hand_connected.output("hand_joints"),
        }
    )

    pipeline = OutputCombiner(
        {
            "action": reorderer_connected.output("output"),
            "left_hand_raw": hands.output(HandsSource.LEFT),
            "right_hand_raw": hands.output(HandsSource.RIGHT),
        }
    )


    session_config = TeleopSessionConfig(
        app_name="FullBimanualExample",
        trackers=[],
        pipeline=pipeline,
    )

    retargeters_to_tune = [
        left_hand_retargeter,
        right_hand_retargeter,
        left_arm_retargeter,
        right_arm_retargeter,
    ]

    if args.enable_tuning:
        print("Opening Retargeting UI...")
        ui_context = MultiRetargeterTuningUIImGui(
            retargeters_to_tune, title="Full Bimanual Tuning"
        )
    else:
        ui_context = contextlib.nullcontext(SimpleNamespace(is_running=lambda: True))

    left_names = left_arm_elements + list(left_hand_retargeter._hand_joint_names)
    right_names = right_arm_elements + list(right_hand_retargeter._hand_joint_names)
    left_dim = len(left_names)

    with DebugVizServer(port=args.viz_port) as viz, ui_context as ui:
        with TeleopSession(session_config) as session:
            start_time = time.time()

            print("\nStarting Loop. Press Ctrl+C to exit (or close UI window).")
            print("Outputting flattened 'action' tensor...")

            while time.time() - start_time < 360.0 and ui.is_running():
                result = session.step()

                action_tensor = result["action"][0]

                viz.publish(
                    session.frame_count,
                    session.get_elapsed_time(),
                    left_names,
                    right_names,
                    [float(v) for v in action_tensor[:left_dim]],
                    [float(v) for v in action_tensor[left_dim:]],
                    extract_hand_skeleton(result["left_hand_raw"]),
                    extract_hand_skeleton(result["right_hand_raw"]),
                )

                if session.frame_count % 60 == 0:
                    elapsed = session.get_elapsed_time()
                    l_pos = action_tensor[0:3]
                    r_start_idx = 7 + len(left_hand_retargeter._hand_joint_names)
                    r_pos = action_tensor[r_start_idx : r_start_idx + 3]

                    l_hand_start = 7
                    l_hand_joints = action_tensor[l_hand_start : l_hand_start + 3]

                    r_hand_start = r_start_idx + 7
                    r_hand_joints = action_tensor[r_hand_start : r_hand_start + 3]

                    print(
                        f"[{elapsed:5.1f}s] Action Shape: {action_tensor.shape} | "
                        f"L_Arm: {np.round(l_pos, 3)} | L_Hand(3): {np.round(l_hand_joints, 3)} | "
                        f"R_Arm: {np.round(r_pos, 3)} | R_Hand(3): {np.round(r_hand_joints, 3)}"
                    )

                time.sleep(0.016)

    return 0


if __name__ == "__main__":
    sys.exit(main())
