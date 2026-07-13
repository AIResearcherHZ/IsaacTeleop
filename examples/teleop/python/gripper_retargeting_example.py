# 完整夹爪重定向示例:手动搭建重定向图,把手部追踪同时接到 SE3(末端位姿)和夹爪重定向器,
# 输出合并成「位姿+夹爪」的统一动作向量。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python gripper_retargeting_example.py,移动手并捏合,终端打印动作向量。

import sys
import time
from pathlib import Path

import numpy as np
from isaacteleop.retargeting_engine.deviceio_source_nodes import (
    ControllersSource,
    HandsSource,
)
from isaacteleop.retargeters import (
    GripperRetargeter,
    GripperRetargeterConfig,
    Se3AbsRetargeter,
    Se3RetargeterConfig,
)
from isaacteleop.retargeting_engine.interface import OutputCombiner

from isaacteleop.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
    PluginConfig,
)


PLUGIN_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "plugins"
PLUGIN_NAME = "controller_synthetic_hands"
PLUGIN_ROOT_ID = "synthetic_hands"


def main():
    controllers = ControllersSource(name="controllers")
    hands = HandsSource(name="hands")

    gripper_left = GripperRetargeter(
        GripperRetargeterConfig(hand_side="left"), name="gripper_left"
    )
    connected_gripper_left = gripper_left.connect(
        {
            ControllersSource.LEFT: controllers.output(ControllersSource.LEFT),
            HandsSource.LEFT: hands.output(HandsSource.LEFT),
        }
    )

    gripper_right = GripperRetargeter(
        GripperRetargeterConfig(hand_side="right"), name="gripper_right"
    )
    connected_gripper_right = gripper_right.connect(
        {
            ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT),
            HandsSource.RIGHT: hands.output(HandsSource.RIGHT),
        }
    )

    se3_left = Se3AbsRetargeter(
        Se3RetargeterConfig(input_device=ControllersSource.LEFT), name="se3_left"
    )
    connected_se3_left = se3_left.connect(
        {ControllersSource.LEFT: controllers.output(ControllersSource.LEFT)}
    )

    se3_right = Se3AbsRetargeter(
        Se3RetargeterConfig(input_device=ControllersSource.RIGHT), name="se3_right"
    )
    connected_se3_right = se3_right.connect(
        {ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT)}
    )

    pipeline = OutputCombiner(
        {
            "gripper_left": connected_gripper_left.output("gripper_command"),
            "gripper_right": connected_gripper_right.output("gripper_command"),
            "pose_left": connected_se3_left.output("ee_pose"),
            "pose_right": connected_se3_right.output("ee_pose"),
        }
    )

    plugins = []
    if PLUGIN_ROOT_DIR.exists():
        plugins.append(
            PluginConfig(
                plugin_name=PLUGIN_NAME,
                plugin_root_id=PLUGIN_ROOT_ID,
                search_paths=[PLUGIN_ROOT_DIR],
            )
        )

    config = TeleopSessionConfig(
        app_name="GripperRetargetingExample",
        trackers=[],
        pipeline=pipeline,
        plugins=plugins,
    )

    with TeleopSession(config) as session:
        run_loop(session)

    return 0


def run_loop(session):
    start_time = time.time()

    print("Starting gripper retargeting (20 seconds)...")
    print("=" * 60)

    while time.time() - start_time < 20.0:
        result = session.step()


        left_gripper = result["gripper_left"][0]
        left_pose = result["pose_left"][0]
        left_action = np.concatenate([left_pose, [left_gripper]])

        right_gripper = result["gripper_right"][0]
        right_pose = result["pose_right"][0]
        right_action = np.concatenate([right_pose, [right_gripper]])

        if session.frame_count % 30 == 0:
            elapsed = session.get_elapsed_time()
            print(
                f"[{elapsed:5.1f}s] Left Action: {left_action[:3]}... G:{left_action[7]:.2f}"
            )
            print(
                f"         Right Action: {right_action[:3]}... G:{right_action[7]:.2f}"
            )

        time.sleep(0.016)

    print("=" * 60)
    print(f"Completed {session.frame_count} frames in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
