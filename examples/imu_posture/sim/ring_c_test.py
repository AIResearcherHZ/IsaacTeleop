# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sim_trackers
from ring_a_test import (
    resolve_java,
    BODY_PART_HEAD,
    BODY_PART_LEFT_UPPER_ARM,
    BODY_PART_RIGHT_UPPER_ARM,
    BODY_PART_WAIST,
    RESET_TYPE_FULL,
    check,
    find_tracker,
    find_unassigned_vmc,
    launch_slimevr,
)
import ring_a_test
from sim_head import SimHead
from sim_trackers import SimTrackerFleet
from solarxr_client import (
    SolarXRClient,
    build_add_known_device,
    build_assign_tracker,
    build_enable_vmc,
    build_reset_request,
)

T_WAIST_START = 3.0
T_ARMS_START = 11.0
T_KILL_START = 23.0
T_END = 28.0

WAIST_LEAN_DEG = -20.0
SWING_MAX_DEG = 90.0
SWING_FREQ_HZ = 0.25


def ring_c_program(t: float, motion: bool) -> dict:
    if not motion or t < T_WAIST_START:
        return {
            "waist": sim_trackers.quat_identity(),
            "left_arm": sim_trackers.quat_identity(),
            "right_arm": sim_trackers.quat_identity(),
        }
    if t < T_ARMS_START:
        return {
            "waist": sim_trackers.quat_rx(np.radians(WAIST_LEAN_DEG)),
            "left_arm": sim_trackers.quat_identity(),
            "right_arm": sim_trackers.quat_identity(),
        }
    theta = np.radians(SWING_MAX_DEG / 2.0) * (
        1.0 - np.cos(2.0 * np.pi * SWING_FREQ_HZ * (t - T_ARMS_START))
    )
    arm = sim_trackers.quat_rx(theta)
    if t < T_KILL_START:
        return {
            "waist": sim_trackers.quat_identity(),
            "left_arm": arm,
            "right_arm": arm,
        }
    return {"waist": sim_trackers.quat_identity(), "left_arm": None, "right_arm": arm}


def measure_human_calibration(client: SolarXRClient) -> dict:
    frame = client.latest
    left = frame.bones[BODY_PART_LEFT_UPPER_ARM]
    right = frame.bones[BODY_PART_RIGHT_UPPER_ARM]
    return {
        "human_left_shoulder": list(left.head_position),
        "human_right_shoulder": list(right.head_position),
        "human_upper_arm_length": float((left.length + right.length) / 2.0),
    }


def record(args, mcap_path: Path, calib_path: Path) -> None:
    from isaacteleop.deviceio import McapRecordingConfig
    from isaacteleop.retargeting_engine.interface import OutputCombiner
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ImuPostureSource
    from isaacteleop.retargeting_engine.tensor_types import ImuPostureInputIndex
    from isaacteleop.teleop_session_manager import TeleopSession, TeleopSessionConfig

    print("== [record] launching SlimeVR headless ==")
    server = launch_slimevr(args.java, args.jar, Path(args.scratch))
    client = None
    fleet = None
    head = None
    plugin = None
    try:
        client = SolarXRClient()
        client.start_feed(10)
        client.send(build_enable_vmc())

        fleet = SimTrackerFleet(program=ring_c_program)
        for tracker in fleet.trackers.values():
            client.send(
                build_add_known_device(":".join(f"{b:02X}" for b in tracker.mac))
            )
        time.sleep(0.5)
        fleet.start()
        head = SimHead()
        head.start()

        client.wait_for(
            lambda f: (
                find_tracker(f, BODY_PART_WAIST)
                and find_tracker(f, BODY_PART_LEFT_UPPER_ARM)
                and find_tracker(f, BODY_PART_RIGHT_UPPER_ARM)
                and find_unassigned_vmc(f)
            ),
            timeout_s=30.0,
        )

        frame = client.latest
        vmc = find_unassigned_vmc(frame)
        client.send(
            build_assign_tracker(
                vmc.device_id, vmc.tracker_num, BODY_PART_HEAD, "SimHead"
            )
        )
        for part, name in [
            (BODY_PART_WAIST, "waist"),
            (BODY_PART_LEFT_UPPER_ARM, "left_upper_arm"),
            (BODY_PART_RIGHT_UPPER_ARM, "right_upper_arm"),
        ]:
            tracker = find_tracker(frame, part)
            client.send(
                build_assign_tracker(
                    tracker.device_id,
                    tracker.tracker_num,
                    part,
                    name,
                    identity_mounting=True,
                )
            )
        time.sleep(1.0)
        client.wait_for(lambda f: BODY_PART_HEAD in f.bones, timeout_s=15.0)

        print("== [record] full reset at neutral ==")
        client.send(build_reset_request(RESET_TYPE_FULL))
        time.sleep(6.0)

        calibration = measure_human_calibration(client)
        calib_path.write_text(json.dumps(calibration, indent=2))
        print(f"== [record] calibration: {calibration} ==")

        print("== [record] starting imu_posture_plugin ==")
        env = dict(os.environ, XR_RUNTIME_JSON=args.runtime_json)
        plugin_log = open("/tmp/ring_c_plugin.log", "w")
        plugin = subprocess.Popen(
            [args.plugin_bin, "127.0.0.1", "21110", "imu_posture"],
            stdout=plugin_log,
            stderr=subprocess.STDOUT,
            env=env,
        )

        os.environ["XR_RUNTIME_JSON"] = args.runtime_json
        source = ImuPostureSource("imu_posture_src")
        pipeline = OutputCombiner(
            {"imu_posture": source.output(ImuPostureSource.IMU_POSTURE)}
        )
        config = TeleopSessionConfig(
            app_name="RingCRecorder",
            pipeline=pipeline,
            mcap_config=McapRecordingConfig(str(mcap_path)),
        )

        print("== [record] recording teleop session ==")
        with TeleopSession(config) as session:
            deadline_wait = time.monotonic() + 20.0
            while time.monotonic() < deadline_wait:
                result = session.step()
                group = result["imu_posture"]
                if not group.is_none:
                    break
                time.sleep(0.01)
            else:
                raise TimeoutError("imu_posture data never arrived in TeleopSession")

            print("== [record] posture data flowing, enabling motion program ==")
            fleet.enable_motion()
            t0 = time.monotonic()
            last_log = 0.0
            while time.monotonic() - t0 < T_END:
                result = session.step()
                elapsed = time.monotonic() - t0
                if elapsed - last_log > 2.0:
                    group = result["imu_posture"]
                    valid = (
                        list(np.from_dlpack(group[ImuPostureInputIndex.VALID]))
                        if not group.is_none
                        else None
                    )
                    print(f"[record] t={elapsed:5.1f}s valid={valid}")
                    last_log = elapsed
        print(f"== [record] wrote {mcap_path} ==")
    finally:
        if plugin:
            plugin.terminate()
            try:
                plugin.wait(timeout=5)
            except subprocess.TimeoutExpired:
                plugin.kill()
        if head:
            head.stop()
        if fleet:
            fleet.stop()
        if client:
            client.close()
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def replay_and_assert(args, mcap_path: Path, calib_path: Path) -> None:
    from isaacteleop.deviceio import McapReplayConfig
    from isaacteleop.retargeting_engine.interface import OutputCombiner
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ImuPostureSource
    from isaacteleop.retargeting_engine.tensor_types import ImuPostureInputIndex
    from isaacteleop.retargeters import PostureRetargeter, PostureRetargeterConfig
    from isaacteleop.teleop_session_manager import (
        SessionMode,
        TeleopSession,
        TeleopSessionConfig,
    )

    calibration = json.loads(calib_path.read_text())
    retargeter_config = PostureRetargeterConfig(
        urdf_path=str(
            Path(__file__).resolve().parent.parent / "config/posture_test_robot.urdf"
        ),
        human_left_shoulder=tuple(calibration["human_left_shoulder"]),
        human_right_shoulder=tuple(calibration["human_right_shoulder"]),
        human_upper_arm_length=calibration["human_upper_arm_length"],
    )

    source = ImuPostureSource("imu_posture_src")
    retargeter = PostureRetargeter("posture_retargeter", retargeter_config)
    subgraph = retargeter.connect(
        {"imu_posture": source.output(ImuPostureSource.IMU_POSTURE)}
    )
    pipeline = OutputCombiner(
        {
            "posture_joints": subgraph.output("posture_joints"),
            "imu_posture": source.output(ImuPostureSource.IMU_POSTURE),
        }
    )

    config = TeleopSessionConfig(
        app_name="RingCReplay",
        pipeline=pipeline,
        mode=SessionMode.REPLAY,
        mcap_config=McapReplayConfig(str(mcap_path)),
    )

    from mcap.reader import make_reader

    with open(mcap_path, "rb") as f:
        stats = make_reader(f).get_summary().statistics
        duration_s = (stats.message_end_time - stats.message_start_time) / 1e9
    print(
        f"== [replay] mcap duration {duration_s:.1f}s, {stats.message_count} messages =="
    )

    frames = []
    print("== [replay] replaying through PostureRetargeter ==")
    with TeleopSession(config) as session:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s + 2.0:
            time.sleep(0.005)
            result = session.step()
            joints = [float(result["posture_joints"][i]) for i in range(5)]
            group = result["imu_posture"]
            if group.is_none:
                frames.append({"joints": joints, "valid": None})
                continue
            valid = np.from_dlpack(group[ImuPostureInputIndex.VALID]).copy()
            waist_pose = np.from_dlpack(group[ImuPostureInputIndex.WAIST_POSE]).copy()
            left_pose = np.from_dlpack(
                group[ImuPostureInputIndex.LEFT_ELBOW_POSE]
            ).copy()
            right_pose = np.from_dlpack(
                group[ImuPostureInputIndex.RIGHT_ELBOW_POSE]
            ).copy()
            frames.append(
                {
                    "joints": joints,
                    "valid": valid,
                    "waist_quat": waist_pose[3:7],
                    "left_elbow": left_pose[:3],
                    "right_elbow": right_pose[:3],
                }
            )

    print(f"== [replay] {len(frames)} frames ==")
    posture_frames = [f for f in frames if f["valid"] is not None]
    check(
        "replay/posture_frames",
        len(posture_frames) > 200,
        f"{len(posture_frames)} frames with posture data",
    )

    def waist_input_deg(f):
        return np.degrees(Rotation.from_quat(f["waist_quat"]).as_rotvec()[0])

    def expected_pitch_deg(f, key, shoulder):
        v = f[key] - np.asarray(shoulder)
        return np.degrees(np.arctan2(-v[2], -v[1]))

    def expected_roll_deg(f, key, shoulder):
        v = f[key] - np.asarray(shoulder)
        return np.degrees(np.arcsin(np.clip(v[0] / np.linalg.norm(v), -1.0, 1.0)))

    all_valid = [f for f in posture_frames if f["valid"].all()]

    waist_phase = [
        f for f in all_valid if abs(waist_input_deg(f) - WAIST_LEAN_DEG) < 1.0
    ]
    check("waist_phase/frames", len(waist_phase) > 50, f"{len(waist_phase)} frames")
    if waist_phase:
        waist_joint = np.degrees([f["joints"][0] for f in waist_phase])
        check(
            "waist_phase/joint_tracks",
            float(np.max(np.abs(waist_joint - WAIST_LEAN_DEG))) < 1.0,
            f"waist joint mean={waist_joint.mean():+.3f}deg vs {WAIST_LEAN_DEG}deg",
        )

    arms_phase = [f for f in all_valid if abs(waist_input_deg(f)) < 1.0]
    check("arms_phase/frames", len(arms_phase) > 100, f"{len(arms_phase)} frames")
    if arms_phase:
        left_expected = np.array(
            [
                expected_pitch_deg(
                    f, "left_elbow", retargeter_config.human_left_shoulder
                )
                for f in arms_phase
            ]
        )
        left_actual = np.degrees([f["joints"][1] for f in arms_phase])
        right_expected = np.array(
            [
                expected_pitch_deg(
                    f, "right_elbow", retargeter_config.human_right_shoulder
                )
                for f in arms_phase
            ]
        )
        right_actual = np.degrees([f["joints"][3] for f in arms_phase])
        left_err = np.abs(left_actual - left_expected)
        right_err = np.abs(right_actual - right_expected)
        check(
            "arms_phase/left_ik_tracks",
            float(np.percentile(left_err, 95)) < 1.0,
            f"p95 |Lp-theta*|={np.percentile(left_err, 95):.3f}deg",
        )
        check(
            "arms_phase/right_ik_tracks",
            float(np.percentile(right_err, 95)) < 1.0,
            f"p95 |Rp-theta*|={np.percentile(right_err, 95):.3f}deg",
        )
        swing_range = float(np.max(left_expected) - np.min(left_expected))
        check(
            "arms_phase/full_swing",
            swing_range > 80.0,
            f"input swing range={swing_range:.1f}deg (expect ~90)",
        )
        left_roll_expected = np.array(
            [
                expected_roll_deg(
                    f, "left_elbow", retargeter_config.human_left_shoulder
                )
                for f in arms_phase
            ]
        )
        left_roll_actual = np.degrees([f["joints"][2] for f in arms_phase])
        roll_err = np.abs(left_roll_actual - left_roll_expected)
        check(
            "arms_phase/left_roll_tracks",
            float(np.percentile(roll_err, 95)) < 1.0,
            f"p95 |Lr-roll*|={np.percentile(roll_err, 95):.3f}deg (roll absorbs skeleton x-drift)",
        )

    kill_phase = [f for f in posture_frames if f["valid"][1] == 0]
    check(
        "kill_phase/frames",
        len(kill_phase) > 50,
        f"{len(kill_phase)} left-invalid frames",
    )
    if len(kill_phase) > 10:
        stable = kill_phase[5:]
        left_joint = np.degrees([f["joints"][1] for f in stable])
        right_joint = np.degrees([f["joints"][3] for f in stable])
        check(
            "kill_phase/left_held_not_extrapolated",
            float(np.ptp(left_joint)) < 0.5,
            f"left pitch ptp={np.ptp(left_joint):.4f}deg while invalid",
        )
        check(
            "kill_phase/right_still_tracking",
            float(np.ptp(right_joint)) > 20.0,
            f"right pitch ptp={np.ptp(right_joint):.1f}deg",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--java", default=resolve_java())
    parser.add_argument("--jar", default=str(Path.home() / "tools/slimevr/slimevr.jar"))
    parser.add_argument("--scratch", default="/tmp/slimevr_ring_c")
    parser.add_argument(
        "--runtime-json", default=str(Path.home() / ".cloudxr/openxr_cloudxr.json")
    )
    parser.add_argument(
        "--plugin-bin",
        default=str(
            Path(__file__).resolve().parents[3]
            / "build/src/plugins/imu_posture/imu_posture_plugin"
        ),
    )
    parser.add_argument("--mcap", default="/tmp/ring_c_posture.mcap")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()

    mcap_path = Path(args.mcap)
    calib_path = mcap_path.with_suffix(".calib.json")

    if not args.replay_only:
        record(args, mcap_path, calib_path)

    replay_and_assert(args, mcap_path, calib_path)

    if ring_a_test.FAILURES:
        print(
            f"\nRING C FAILED: {len(ring_a_test.FAILURES)} assertion(s): {ring_a_test.FAILURES}"
        )
        sys.exit(1)
    print(
        "\nRING C PASSED: MCAP replay drives PostureRetargeter IK matching analytic expectations"
    )


if __name__ == "__main__":
    main()
