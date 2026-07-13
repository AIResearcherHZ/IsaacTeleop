# SE3 末端位姿重定向示例:把手部追踪数据转成机械臂末端执行器的位姿(演示绝对式和相对式两种)。
# 测试:先启动 CloudXR 运行时(python -m isaacteleop.cloudxr --accept-eula),
# 再 python se3_retargeting_example.py,移动手看终端打印的末端位姿。

import sys
import time
import numpy as np

from isaacteleop.retargeting_engine.deviceio_source_nodes import (
    HandsSource,
    ControllersSource,
)
from isaacteleop.retargeters import (
    Se3AbsRetargeter,
    Se3RelRetargeter,
    Se3RetargeterConfig,
)
from isaacteleop.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
)


def run_abs_example(use_controller=False):
    print("\n" + "=" * 80)
    source_type = "Controller" if use_controller else "Hand"
    print(f"  SE3 Absolute Retargeting (Right {source_type})")
    print("=" * 80)
    print(f"Maps {source_type.lower()} pose directly to End-Effector pose.")
    if not use_controller:
        print("Using 'pinch' center (midpoint of thumb/index) for position.")
    print("=" * 80 + "\n")

    if use_controller:
        source = ControllersSource(name="controllers")
        input_device = ControllersSource.RIGHT
    else:
        source = HandsSource(name="hands")
        input_device = HandsSource.RIGHT

    config = Se3RetargeterConfig(
        input_device=input_device,
        use_wrist_position=False,
        zero_out_xy_rotation=False,
    )

    retargeter = Se3AbsRetargeter(config, name="se3_abs")

    pipeline = retargeter.connect({input_device: source.output(input_device)})

    session_config = TeleopSessionConfig(
        app_name="Se3AbsExample",
        trackers=[],
        pipeline=pipeline,
    )

    with TeleopSession(session_config) as session:

        start_time = time.time()
        while time.time() - start_time < 20.0:
            result = session.step()

            pose = result["ee_pose"][0]
            pos = pose[:3]
            rot = pose[3:]

            if session.frame_count % 30 == 0:
                elapsed = session.get_elapsed_time()
                print(
                    f"[{elapsed:5.1f}s] Pos: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})  Rot: ({rot[0]:.2f}, {rot[1]:.2f}, {rot[2]:.2f}, {rot[3]:.2f})"
                )

            time.sleep(0.016)


def run_rel_example(use_controller=False):
    print("\n" + "=" * 80)
    source_type = "Controller" if use_controller else "Hand"
    print(f"  SE3 Relative Retargeting (Right {source_type})")
    print("=" * 80)
    print(f"Maps {source_type.lower()} movement DELTAS to End-Effector deltas.")
    print(f"Move your {source_type.lower()} to generate velocity commands.")
    print("=" * 80 + "\n")

    if use_controller:
        source = ControllersSource(name="controllers")
        input_device = ControllersSource.RIGHT
    else:
        source = HandsSource(name="hands")
        input_device = HandsSource.RIGHT

    config = Se3RetargeterConfig(
        input_device=input_device,
        use_wrist_position=use_controller,
        use_wrist_rotation=use_controller,
        zero_out_xy_rotation=True,
        delta_pos_scale_factor=5.0,
        delta_rot_scale_factor=2.0,
    )

    retargeter = Se3RelRetargeter(config, name="se3_rel")

    pipeline = retargeter.connect({input_device: source.output(input_device)})

    session_config = TeleopSessionConfig(
        app_name="Se3RelExample",
        trackers=[],
        pipeline=pipeline,
    )

    with TeleopSession(session_config) as session:

        start_time = time.time()
        while time.time() - start_time < 20.0:
            result = session.step()

            delta = result["ee_delta"][0]
            dpos = delta[:3]
            drot = delta[3:]

            if session.frame_count % 30 == 0:
                elapsed = session.get_elapsed_time()
                vel_mag = np.linalg.norm(dpos)
                rot_mag = np.linalg.norm(drot)
                print(
                    f"[{elapsed:5.1f}s] Vel Mag: {vel_mag:.4f}  Rot Mag: {rot_mag:.4f} | dPos: ({dpos[0]:.3f}, ...)"
                )

            time.sleep(0.016)


def main():
    print("=" * 80)
    print("  SE3 Retargeting Examples")
    print("=" * 80)
    print("1. Absolute Positioning (Hand -> Pose)")
    print("2. Absolute Positioning (Controller -> Pose)")
    print("3. Relative Positioning (Hand Delta -> Delta)")
    print("4. Relative Positioning (Controller Delta -> Delta)")

    choice = input("\nEnter choice (1-4): ").strip()

    if choice == "1":
        run_abs_example(use_controller=False)
    elif choice == "2":
        run_abs_example(use_controller=True)
    elif choice == "3":
        run_rel_example(use_controller=False)
    elif choice == "4":
        run_rel_example(use_controller=True)
    else:
        print("Invalid choice")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
