# 脚踏板移动控制示例:用三轴脚踏板(左/右踏板+方向舵)生成机器人底盘的移动指令。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 并运行 foot_pedal_reader/pedal_pusher 推送踏板数据,再 python foot_pedal_locomotion_example.py 看终端输出。

import sys
import time
from pathlib import Path

from isaacteleop.retargeters import (
    FootPedalRootCmdRetargeter,
    FootPedalRootCmdRetargeterConfig,
)
from isaacteleop.retargeting_engine.deviceio_source_nodes import Generic3AxisPedalSource
from isaacteleop.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
    PluginConfig,
)


PLUGIN_ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "plugins"
PLUGIN_NAME = "controller_synthetic_hands"
PLUGIN_ROOT_ID = "synthetic_hands"


def main():
    print("\n" + "=" * 80)
    print("  Foot Pedal Locomotion Example")
    print("=" * 80)
    print("Controls (3-axis pedal):")
    print("  Left/Right pedals : Forward/backward (horizontal mode)")
    print("  Left pedal       : Squat height (vertical mode)")
    print("  Rudder           : Yaw when no pedal pressed; strafe when pedal pressed")
    print("=" * 80)
    print("Note: Run foot_pedal_reader or pedal_pusher so pedal data is available.")
    print("=" * 80 + "\n")

    pedals_source = Generic3AxisPedalSource(name="pedals")


    config = FootPedalRootCmdRetargeterConfig(
        mode="horizontal",
    )

    foot_pedal_retargeter = FootPedalRootCmdRetargeter(config, name="foot_pedal")

    pipeline = foot_pedal_retargeter.connect(
        {
            "pedals": pedals_source.output("pedals"),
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
        app_name="FootPedalLocomotionExample",
        trackers=[],
        pipeline=pipeline,
        plugins=plugins,
    )

    with TeleopSession(session_config) as session:
        start_time = time.time()

        while time.time() - start_time < 30.0:
            result = session.step()

            cmd = result["root_command"][0]

            elapsed = session.get_elapsed_time()
            print(
                f"[{elapsed:5.1f}s] Vel: ({cmd[0]:5.2f}, {cmd[1]:5.2f})  "
                f"Rot: {cmd[2]:5.2f}  Height: {cmd[3]:.3f}",
                end="\r",
                flush=True,
            )

            time.sleep(0.01)

        print("\nTime limit reached.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
