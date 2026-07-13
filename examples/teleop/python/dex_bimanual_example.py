# 双手灵巧手重定向示例:把左右手的手部追踪数据同时重定向成机器人双手的关节角度。
# 测试:先另开终端跑 python -m isaacteleop.cloudxr --accept-eula 启动 CloudXR 运行时,
# 再运行 python dex_bimanual_example.py,戴上 VR 头显连接后终端打印双手关节值,
# 浏览器打开 http://localhost:8090(--viz-port 可改)查看实时骨骼与关节可视化。

import sys
import time
import argparse
import contextlib
from types import SimpleNamespace
from pathlib import Path

from isaacteleop.retargeting_engine.deviceio_source_nodes import HandsSource
from isaacteleop.retargeters import (
    DexHandRetargeter,
    DexHandRetargeterConfig,
)
from isaacteleop.retargeting_engine.interface import OutputCombiner
from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig
from isaacteleop.retargeting_engine_ui import MultiRetargeterTuningUIImGui

import numpy as np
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
    print("  Dex BiManual Retargeting Example")
    print("=" * 80)
    print("Requires dex-retargeting library and config files.")
    print("This example assumes a robot with both left and right hands.")
    print("=" * 80 + "\n")

    parser = argparse.ArgumentParser(description="Dex BiManual Retargeting Example")
    parser.add_argument("--left-urdf", type=str, help="Path to left hand URDF")
    parser.add_argument("--right-urdf", type=str, help="Path to right hand URDF")
    parser.add_argument(
        "--left-config", type=str, help="Path to left hand retargeting config (YAML)"
    )
    parser.add_argument(
        "--right-config", type=str, help="Path to right hand retargeting config (YAML)"
    )
    parser.add_argument(
        "--left-params", type=str, help="Path to left hand tunable parameters (JSON)"
    )
    parser.add_argument(
        "--right-params", type=str, help="Path to right hand tunable parameters (JSON)"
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

    if not left_yaml.exists():
        print(f"Warning: Config file {left_yaml} not found. Example may fail.")


    hands = HandsSource(name="hands")

    left_param_path = (
        args.left_params
        if args.left_params
        else "/tmp/dex_bimanual_example_left_params.json"
    )
    right_param_path = (
        args.right_params
        if args.right_params
        else "/tmp/dex_bimanual_example_right_params.json"
    )

    print(
        f"Parameter persistence enabled. Configs will be saved to:\n  - {left_param_path}\n  - {right_param_path}"
    )

    left_cfg = DexHandRetargeterConfig(
        hand_retargeting_config=str(left_yaml),
        hand_urdf=str(left_urdf_path),
        hand_side="left",
        handtracking_to_baselink_frame_transform=(1, 0, 0, 0, 1, 0, 0, 0, 1),
        parameter_config_path=left_param_path,
    )

    right_cfg = DexHandRetargeterConfig(
        hand_retargeting_config=str(right_yaml),
        hand_urdf=str(right_urdf_path),
        hand_side="right",
        handtracking_to_baselink_frame_transform=(1, 0, 0, 0, 1, 0, 0, 0, 1),
        parameter_config_path=right_param_path,
    )

    left_retargeter = DexHandRetargeter(left_cfg, name="left_hand")
    right_retargeter = DexHandRetargeter(right_cfg, name="right_hand")

    connected_left = left_retargeter.connect(
        {HandsSource.LEFT: hands.output(HandsSource.LEFT)}
    )
    connected_right = right_retargeter.connect(
        {HandsSource.RIGHT: hands.output(HandsSource.RIGHT)}
    )

    pipeline = OutputCombiner(
        {
            "left_hand_joints": connected_left.output("hand_joints"),
            "right_hand_joints": connected_right.output("hand_joints"),
            "left_hand_raw": hands.output(HandsSource.LEFT),
            "right_hand_raw": hands.output(HandsSource.RIGHT),
        }
    )


    session_config = TeleopSessionConfig(
        app_name="DexBiManualExample",
        trackers=[],
        pipeline=pipeline,
    )

    retargeters_to_tune = [left_retargeter, right_retargeter]

    if args.enable_tuning:
        print("Opening Retargeting UI...")
        ui_context = MultiRetargeterTuningUIImGui(
            retargeters_to_tune, title="Hand Retargeting Tuning"
        )
    else:
        ui_context = contextlib.nullcontext(SimpleNamespace(is_running=lambda: True))

    with DebugVizServer(port=args.viz_port) as viz, ui_context as ui:
        with TeleopSession(session_config) as session:
            start_time = time.time()

            while time.time() - start_time < 360.0 and ui.is_running():
                result = session.step()

                left_vals = list(result["left_hand_joints"])
                right_vals = list(result["right_hand_joints"])

                viz.publish(
                    session.frame_count,
                    session.get_elapsed_time(),
                    left_retargeter._hand_joint_names,
                    right_retargeter._hand_joint_names,
                    left_vals,
                    right_vals,
                    extract_hand_skeleton(result["left_hand_raw"]),
                    extract_hand_skeleton(result["right_hand_raw"]),
                )

                if session.frame_count % 30 == 0:
                    elapsed = session.get_elapsed_time()
                    left_names = left_retargeter._hand_joint_names
                    right_names = right_retargeter._hand_joint_names
                    name_w = max(len(n) for n in left_names + right_names)
                    print(f"\n[{elapsed:6.1f}s] joint angles (rad)")
                    print(f"  {'joint':<{name_w}}  {'L':>8}  {'R':>8}")
                    print(f"  {'-' * name_w}  {'-' * 8}  {'-' * 8}")
                    for i in range(max(len(left_vals), len(right_vals))):
                        name = (
                            left_names[i] if i < len(left_names) else right_names[i]
                        )
                        l_str = (
                            f"{left_vals[i]:8.3f}" if i < len(left_vals) else " " * 8
                        )
                        r_str = (
                            f"{right_vals[i]:8.3f}" if i < len(right_vals) else " " * 8
                        )
                        print(f"  {name:<{name_w}}  {l_str}  {r_str}")

                time.sleep(0.016)

    return 0


if __name__ == "__main__":
    sys.exit(main())
