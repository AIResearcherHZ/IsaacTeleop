# IsaacLab 夹爪示例:用手部追踪的拇指-食指捏合距离控制夹爪开合(从 IsaacLab 移植)。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python isaac_lab_gripper_example.py,捏合/张开拇指食指看终端打印。

import sys
import time
import isaacteleop.deviceio as deviceio

from isaacteleop.retargeters import (
    GripperRetargeter,
    GripperRetargeterConfig,
)
from isaacteleop.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
    create_standard_inputs,
)


def main():
    print("\n" + "=" * 80)
    print("  Pinch Gripper Retargeting (Right Hand)")
    print("=" * 80)
    print("Controls:")
    print("  Pinch Thumb & Index : Close Gripper")
    print("  Open Fingers        : Open Gripper")
    print("=" * 80 + "\n")


    hand_tracker = deviceio.HandTracker()
    controller_tracker = deviceio.ControllerTracker()
    trackers = [hand_tracker, controller_tracker]
    sources = create_standard_inputs(trackers)
    hands = sources["hands"]
    controllers = sources["controllers"]


    config = GripperRetargeterConfig(
        hand_side="right",
        gripper_close_meters=0.03,
        gripper_open_meters=0.05,
    )

    gripper = GripperRetargeter(config, name="gripper")

    pipeline = gripper.connect(
        {
            "hand_right": hands.output(hands.RIGHT),
            "controller_right": controllers.output(controllers.RIGHT),
        }
    )


    session_config = TeleopSessionConfig(
        app_name="IsaacLabGripperExample",
        trackers=[],
        pipeline=pipeline,
    )

    with TeleopSession(session_config) as session:

        start_time = time.time()

        while time.time() - start_time < 30.0:
            result = session.step()

            cmd = result["gripper_command"][0]
            state = "CLOSED" if cmd < 0 else "OPEN"

            if session.frame_count % 12 == 0:
                elapsed = session.get_elapsed_time()
                print(f"[{elapsed:5.1f}s] Gripper Command: {cmd:.1f} ({state})")

            time.sleep(0.016)

        print("\nTime limit reached.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
