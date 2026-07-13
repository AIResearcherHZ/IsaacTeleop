# 移动控制重定向示例:把 VR 手柄摇杆输入重定向成机器人底盘的移动指令(前进/转向)。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python locomotion_retargeting_example.py,推手柄摇杆看终端打印的底盘速度指令。

import sys
import time
from pathlib import Path
import isaacteleop.deviceio as deviceio

from isaacteleop.retargeters import (
    LocomotionRootCmdRetargeter,
    LocomotionRootCmdRetargeterConfig,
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
    print("\n" + "=" * 80)
    print("  Locomotion Retargeting Example")
    print("=" * 80)
    print("Controls:")
    print("  Left Stick X/Y  : Linear Velocity (Forward/Backward/Left/Right)")
    print("  Right Stick X   : Angular Velocity (Turn)")
    print("  Right Stick Y   : Hip Height Adjustment")
    print("=" * 80 + "\n")


    controller_tracker = deviceio.ControllerTracker()
    trackers = [controller_tracker]
    sources = create_standard_inputs(trackers)
    controllers = sources["controllers"]


    config = LocomotionRootCmdRetargeterConfig(
        initial_hip_height=0.72,
        movement_scale=1.0,
        rotation_scale=0.5,
    )

    locomotion = LocomotionRootCmdRetargeter(config, name="locomotion")

    pipeline = locomotion.connect(
        {
            "controller_left": controllers.output(controllers.LEFT),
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


    session_config = TeleopSessionConfig(
        app_name="LocomotionExample",
        trackers=[],
        pipeline=pipeline,
        plugins=plugins,
    )

    with TeleopSession(session_config) as session:

        start_time = time.time()

        while time.time() - start_time < 30.0:
            result = session.step()

            cmd = result["root_command"][0]

            if session.frame_count % 12 == 0:
                elapsed = session.get_elapsed_time()
                print(
                    f"[{elapsed:5.1f}s] Vel: ({cmd[0]:5.2f}, {cmd[1]:5.2f})  Rot: {cmd[2]:5.2f}  Height: {cmd[3]:.3f}"
                )

            time.sleep(0.016)

        print("\nTime limit reached.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
