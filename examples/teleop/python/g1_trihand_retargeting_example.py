# G1 三指手示例:把 VR 手柄的扳机/摇杆输入重定向成宇树 G1 机器人三指手的关节角度。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python g1_trihand_retargeting_example.py,手持手柄按扳机看终端打印的手指关节值。

import sys
import time
from pathlib import Path

from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaacteleop.retargeters import (
    TriHandMotionControllerRetargeter,
    TriHandMotionControllerConfig,
)
from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig
from isaacteleop.retargeting_engine.interface import OutputCombiner


PLUGIN_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "plugins"
PLUGIN_NAME = "controller_synthetic_hands"
PLUGIN_ROOT_ID = "synthetic_hands"


def example_trihand_motion_controller():
    print("\n" + "=" * 80)
    print("  TriHandMotionControllerRetargeter Example")
    print("=" * 80)
    print("\nMapping VR controller inputs to G1 TriHand joints...")
    print("- Trigger: Controls index finger")
    print("- Squeeze: Controls middle finger")
    print("- Both: Controls thumb\n")

    controllers = ControllersSource(name="controllers")

    hand_joint_names = [
        "thumb_rotation",
        "thumb_proximal",
        "thumb_distal",
        "index_proximal",
        "index_distal",
        "middle_proximal",
        "middle_distal",
    ]

    left_config = TriHandMotionControllerConfig(
        hand_joint_names=hand_joint_names,
        controller_side="left",
    )
    left_controller = TriHandMotionControllerRetargeter(
        left_config, name="trihand_motion_left"
    )

    connected_left = left_controller.connect(
        {ControllersSource.LEFT: controllers.output(ControllersSource.LEFT)}
    )

    right_config = TriHandMotionControllerConfig(
        hand_joint_names=hand_joint_names,
        controller_side="right",
    )
    right_controller = TriHandMotionControllerRetargeter(
        right_config, name="trihand_motion_right"
    )

    connected_right = right_controller.connect(
        {ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT)}
    )


    combined_pipeline = OutputCombiner(
        {
            "left_hand": connected_left.output("hand_joints"),
            "right_hand": connected_right.output("hand_joints"),
        }
    )

    session_config = TeleopSessionConfig(
        app_name="TriHandMotionControllerRetargeterExample",
        trackers=[],
        pipeline=combined_pipeline,
    )

    plugins = []
    if PLUGIN_ROOT_DIR.exists():
        from isaacteleop.teleop_session_manager import PluginConfig

        plugins.append(
            PluginConfig(
                plugin_name=PLUGIN_NAME,
                plugin_root_id=PLUGIN_ROOT_ID,
                search_paths=[PLUGIN_ROOT_DIR],
            )
        )
    session_config.plugins = plugins

    with TeleopSession(session_config) as session:

        run_motion_controller_loop(session)

    return 0


def run_motion_controller_loop(session):
    start_time = time.time()
    frame_count = 0

    print("Running for 20 seconds...")
    print("=" * 80)

    while time.time() - start_time < 20.0:
        result = session.step()

        joints_left = result["left_hand"]
        joints_right = result["right_hand"]

        if frame_count % 30 == 0:
            elapsed = session.get_elapsed_time()

            l_thumb = joints_left[0]
            l_index = joints_left[3]
            l_middle = joints_left[5]

            r_thumb = joints_right[0]
            r_index = joints_right[3]
            r_middle = joints_right[5]

            print(
                f"[{elapsed:5.1f}s] L: T={l_thumb:5.2f} I={l_index:5.2f} M={l_middle:5.2f} | R: T={r_thumb:5.2f} I={r_index:5.2f} M={r_middle:5.2f}"
            )

        frame_count += 1
        time.sleep(0.016)

    print("=" * 80)
    print(f"✓ Completed {frame_count} frames in {time.time() - start_time:.1f}s")


def main():
    return example_trihand_motion_controller()


if __name__ == "__main__":
    sys.exit(main())
