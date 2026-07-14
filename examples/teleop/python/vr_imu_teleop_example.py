# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end teleop test combining VR controllers with a simulated-IMU posture stack.

VR side:  CloudXR controllers -> ControllersSource -> left/right Se3AbsRetargeter
          (end-effector pose, the primary task).
IMU side: an embedded SlimeVR simulation stack -> imu_posture plugin ->
          ImuPostureSource -> PostureRetargeter (waist + both elbow target points
          solved with Pinocchio IK).
Both paths are flattened by TensorReorderer into one action vector, verifying that
VR and simulated IMU coexist in a single TeleopSession.

Prerequisites: build and install this repo's wheel; build the imu_posture plugin
(build/src/plugins/imu_posture/imu_posture_plugin). The SolarXR Python bindings at
~/tools/solarxr_py are added to sys.path automatically.

Run: python vr_imu_teleop_example.py --accept-eula
A connected Quest headset activates the controllers; without one they report
inactive while the IMU joint targets still track the scripted motion.
"""

import argparse
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from isaacteleop.cloudxr import CloudXRLauncher
from isaacteleop.retargeting_engine.deviceio_source_nodes import (
    ControllersSource,
    ImuPostureSource,
)
from isaacteleop.retargeting_engine.interface import OutputCombiner
from isaacteleop.retargeting_engine.tensor_types import (
    ControllerInputIndex,
    ImuPostureInputIndex,
)
from isaacteleop.retargeters import (
    PostureRetargeter,
    PostureRetargeterConfig,
    Se3AbsRetargeter,
    Se3RetargeterConfig,
    TensorReorderer,
)
from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig

_SIM_DIR = Path(__file__).resolve().parents[2] / "imu_posture" / "sim"
sys.path.insert(0, str(_SIM_DIR))

_SOLARXR_PY = Path.home() / "tools" / "solarxr_py"
if _SOLARXR_PY.is_dir():
    sys.path.insert(0, str(_SOLARXR_PY))

from posture_viz_server import PostureVizServer  # noqa: E402
from sim_imu_stack import SimImuStack  # noqa: E402
from sim_trackers import quat_identity, quat_rx  # noqa: E402

_URDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "imu_posture"
    / "config"
    / "posture_test_robot.urdf"
)

EE_ELEMENTS = ["px", "py", "pz", "qx", "qy", "qz", "qw"]
ELBOW_SWING_MAX_DEG = 90.0
ELBOW_SWING_FREQ_HZ = 0.25
WAIST_LEAN_MAX_DEG = 15.0
WAIST_FREQ_HZ = 0.1


def demo_program(t: float, motion: bool) -> dict:
    if not motion:
        return {
            "waist": quat_identity(),
            "left_arm": quat_identity(),
            "right_arm": quat_identity(),
        }
    elbow = quat_rx(
        np.radians(ELBOW_SWING_MAX_DEG / 2.0)
        * (1.0 - np.cos(2.0 * np.pi * ELBOW_SWING_FREQ_HZ * t))
    )
    waist = quat_rx(
        np.radians(WAIST_LEAN_MAX_DEG) * np.sin(2.0 * np.pi * WAIST_FREQ_HZ * t)
    )
    return {"waist": waist, "left_arm": elbow, "right_arm": elbow}


def build_arm_retargeter(name: str, input_device: str) -> Se3AbsRetargeter:
    config = Se3RetargeterConfig(
        input_device=input_device,
        use_wrist_position=True,
        use_wrist_rotation=True,
        zero_out_xy_rotation=False,
    )
    return Se3AbsRetargeter(config, name=name)


def controller_report(group) -> str:
    if group.is_none:
        return "inactive"
    valid = bool(group[ControllerInputIndex.GRIP_IS_VALID])
    if not valid:
        return "grip-invalid"
    pos = np.from_dlpack(group[ControllerInputIndex.GRIP_POSITION])
    return f"pos=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f})"


def _terminate_process_tree() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = psutil.Process(os.getpid())
    children = parent.children(recursive=True)
    for child in children:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(children, timeout=5)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


_VIZ_ARM = 0.26


def _viz_payload(result, action, frame, elapsed, fps, calib):
    def ctrl_valid(name):
        g = result[name]
        return (not g.is_none) and bool(g[ControllerInputIndex.GRIP_IS_VALID])

    def offset(elbow, shoulder):
        v = np.asarray(elbow[:3], dtype=float) - np.asarray(shoulder, dtype=float)
        n = np.linalg.norm(v)
        if n < 1e-6:
            return None
        return [float(x) for x in (v / n * _VIZ_ARM)]

    j = [float(x) for x in action[14:19]]
    joints = {
        "waist": j[0],
        "l_pitch": j[1],
        "l_roll": j[2],
        "r_pitch": j[3],
        "r_roll": j[4],
    }
    ee = {
        "left": [float(x) for x in action[0:7]],
        "right": [float(x) for x in action[7:14]],
        "left_valid": ctrl_valid("controller_left"),
        "right_valid": ctrl_valid("controller_right"),
    }
    targets = {"left": None, "right": None}
    waist_frame = None
    group = result["imu_posture"]
    if not group.is_none:
        valid = np.from_dlpack(group[ImuPostureInputIndex.VALID])
        waist_pose = np.from_dlpack(group[ImuPostureInputIndex.WAIST_POSE])
        left_pose = np.from_dlpack(group[ImuPostureInputIndex.LEFT_ELBOW_POSE])
        right_pose = np.from_dlpack(group[ImuPostureInputIndex.RIGHT_ELBOW_POSE])
        if valid[0]:
            waist_frame = [float(x) for x in waist_pose[3:7]]
        if valid[1]:
            targets["left"] = offset(left_pose, calib["human_left_shoulder"])
        if valid[2]:
            targets["right"] = offset(right_pose, calib["human_right_shoulder"])
    return {
        "frame": int(frame),
        "elapsed": round(float(elapsed), 2),
        "fps": round(float(fps), 1),
        "joints": joints,
        "ee": ee,
        "targets": targets,
        "waist_frame": waist_frame,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="VR controllers + simulated-IMU posture teleop test"
    )
    parser.add_argument(
        "--duration", type=float, default=60.0, help="Run time in seconds"
    )
    parser.add_argument(
        "--plugin-bin",
        type=str,
        default=str(
            Path(__file__).resolve().parents[3]
            / "build/src/plugins/imu_posture/imu_posture_plugin"
        ),
        help="Path to the built imu_posture_plugin binary",
    )
    parser.add_argument(
        "--urdf",
        type=str,
        default=str(_URDF_PATH),
        help="Robot URDF for the posture retargeter IK",
    )
    parser.add_argument(
        "--runtime-json",
        dest="runtime_json",
        type=str,
        default=str(Path.home() / ".cloudxr" / "openxr_cloudxr.json"),
        help="OpenXR runtime manifest handed to the imu_posture plugin subprocess",
    )
    parser.add_argument(
        "--viz-port", type=int, default=8091, help="Port for the 3D web visualizer"
    )
    CloudXRLauncher.add_launcher_arguments(parser)
    args = parser.parse_args()

    if not Path(args.plugin_bin).exists():
        print(
            f"error: imu_posture plugin not found at {args.plugin_bin}; build it first",
            file=sys.stderr,
        )
        return 2

    print("=" * 80)
    print("  VR Controllers + Simulated-IMU Posture Teleop Test")
    print("=" * 80)
    print(
        "  VR  : CloudXR controllers -> Se3AbsRetargeter (left/right end-effector pose)"
    )
    print(
        "  IMU : SlimeVR sim stack   -> PostureRetargeter (waist + both elbows via IK)"
    )
    print("  Fused action = [left_ee(7), right_ee(7), posture_joints(5)]")
    print("=" * 80 + "\n")

    try:
        with CloudXRLauncher.launch_context(args) as launcher:
            if launcher is not None:
                print(
                    "[cloudxr] runtime started; connect a headset to activate controllers\n"
                )

            with SimImuStack(
                plugin_bin=args.plugin_bin,
                runtime_json=args.runtime_json,
                program=demo_program,
            ) as imu:
                print(f"[sim-imu] calibration: {imu.calibration}\n")

                controllers = ControllersSource(name="controllers")
                left_arm = build_arm_retargeter("left_arm", ControllersSource.LEFT)
                right_arm = build_arm_retargeter("right_arm", ControllersSource.RIGHT)
                left_arm_connected = left_arm.connect(
                    {ControllersSource.LEFT: controllers.output(ControllersSource.LEFT)}
                )
                right_arm_connected = right_arm.connect(
                    {
                        ControllersSource.RIGHT: controllers.output(
                            ControllersSource.RIGHT
                        )
                    }
                )

                posture_source = ImuPostureSource(name="imu_posture_src")
                posture_config = PostureRetargeterConfig(
                    urdf_path=args.urdf,
                    human_left_shoulder=tuple(imu.calibration["human_left_shoulder"]),
                    human_right_shoulder=tuple(imu.calibration["human_right_shoulder"]),
                    human_upper_arm_length=imu.calibration["human_upper_arm_length"],
                )
                posture = PostureRetargeter("posture_retargeter", posture_config)
                posture_connected = posture.connect(
                    {"imu_posture": posture_source.output(ImuPostureSource.IMU_POSTURE)}
                )

                left_ee_elements = [f"left_ee_{x}" for x in EE_ELEMENTS]
                right_ee_elements = [f"right_ee_{x}" for x in EE_ELEMENTS]
                joint_names = list(posture_config.joint_names)
                action_order = left_ee_elements + right_ee_elements + joint_names

                reorderer = TensorReorderer(
                    input_config={
                        "left_ee": left_ee_elements,
                        "right_ee": right_ee_elements,
                        "posture_joints": joint_names,
                    },
                    output_order=action_order,
                    name="action_flatten",
                    input_types={"left_ee": "array", "right_ee": "array"},
                )
                reorderer_connected = reorderer.connect(
                    {
                        "left_ee": left_arm_connected.output("ee_pose"),
                        "right_ee": right_arm_connected.output("ee_pose"),
                        "posture_joints": posture_connected.output("posture_joints"),
                    }
                )

                pipeline = OutputCombiner(
                    {
                        "action": reorderer_connected.output("output"),
                        "controller_left": controllers.output(ControllersSource.LEFT),
                        "controller_right": controllers.output(ControllersSource.RIGHT),
                        "imu_posture": posture_source.output(
                            ImuPostureSource.IMU_POSTURE
                        ),
                    }
                )

                session_config = TeleopSessionConfig(
                    app_name="VrImuTeleopTest",
                    trackers=[],
                    pipeline=pipeline,
                )

                print(f"[session] action dim = {len(action_order)}: {action_order}\n")

                with TeleopSession(session_config) as session:
                    imu.enable_motion()
                    print("[session] running; simulated IMU motion enabled\n")
                    viz = PostureVizServer(args.viz_port).start()

                    try:
                        start = time.time()
                        while time.time() - start < args.duration:
                            result = session.step()
                            action = result["action"][0]
                            _elapsed = session.get_elapsed_time()
                            viz.publish(
                                _viz_payload(
                                    result,
                                    action,
                                    session.frame_count,
                                    _elapsed,
                                    session.frame_count / max(_elapsed, 1e-6),
                                    imu.calibration,
                                )
                            )

                            if session.frame_count % 30 == 0:
                                elapsed = session.get_elapsed_time()
                                joints_deg = np.degrees(action[14:19])
                                print(
                                    f"[{elapsed:6.1f}s] "
                                    f"L-ctrl {controller_report(result['controller_left'])} | "
                                    f"R-ctrl {controller_report(result['controller_right'])} | "
                                    f"waist={joints_deg[0]:+6.1f} "
                                    f"Lsh=({joints_deg[1]:+6.1f},{joints_deg[2]:+6.1f}) "
                                    f"Rsh=({joints_deg[3]:+6.1f},{joints_deg[4]:+6.1f}) deg"
                                )

                            time.sleep(0.016)

                        fps = session.frame_count / max(args.duration, 1e-6)
                        print(
                            f"\n[session] done: {session.frame_count} frames ({fps:.1f} FPS)"
                        )
                    except KeyboardInterrupt:
                        _terminate_process_tree()
                        os._exit(0)

        print("\nVR + simulated-IMU teleop test completed.")
    finally:
        _terminate_process_tree()
    return 0


if __name__ == "__main__":
    sys.exit(main())
