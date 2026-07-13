# 简化版夹爪重定向示例:用 TeleopSession 最少的代码跑通夹爪控制,适合入门参考。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python gripper_retargeting_example_simple.py,捏合手指看终端打印的夹爪状态。

import sys
import time
from pathlib import Path
import isaacteleop.deviceio as deviceio

from isaacteleop.retargeters import (
    GripperRetargeter,
    GripperRetargeterConfig,
)
from isaacteleop.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
    PluginConfig,
    create_standard_inputs,
)


PLUGIN_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "plugins"
PLUGIN_NAME = "controller_synthetic_hands"
PLUGIN_ROOT_ID = "synthetic_hands"


def main():

    hand_tracker = deviceio.HandTracker()
    controller_tracker = deviceio.ControllerTracker()
    trackers = [hand_tracker, controller_tracker]
    sources = create_standard_inputs(trackers)
    hands = sources["hands"]
    controllers = sources["controllers"]


    retargeter_config = GripperRetargeterConfig()
    gripper = GripperRetargeter(retargeter_config, name="gripper")
    pipeline = gripper.connect(
        {
            "hand_right": hands.output(hands.RIGHT),
            "controller_right": controllers.output(controllers.RIGHT),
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
        app_name="GripperRetargetingSimple",
        trackers=[],
        pipeline=pipeline,
        plugins=plugins,
    )

    with TeleopSession(config) as session:

        print("\n" + "=" * 60)
        print("Gripper Retargeting - Squeeze triggers to control grippers")
        print("=" * 60 + "\n")

        start_time = time.time()

        while time.time() - start_time < 20.0:
            result = session.step()

            right = result["gripper_command"][0]

            if session.frame_count % 30 == 0:
                elapsed = session.get_elapsed_time()
                print(f"[{elapsed:5.1f}s] Right: {right:.2f}")

            time.sleep(0.016)

    return 0


if __name__ == "__main__":
    sys.exit(main())
