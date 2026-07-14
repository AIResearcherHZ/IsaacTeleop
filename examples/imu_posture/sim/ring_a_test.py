# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import sim_head
from sim_head import SimHead, head_pose_slime
from sim_trackers import (
    ELBOW_SWING_FREQ_HZ,
    ELBOW_SWING_MAX_DEG,
    WAIST_LEAN_DEG,
    SimTrackerFleet,
)
from solarxr_client import (
    SolarXRClient,
    build_add_known_device,
    build_assign_tracker,
    build_enable_vmc,
    build_reset_request,
)


def resolve_java() -> str:
    candidates = sorted(
        {
            p.resolve()
            for p in Path.home().glob("tools/jdk-21*/bin/java")
            if os.access(p, os.X_OK)
        }
    )
    if not candidates:
        raise FileNotFoundError(
            "no executable JRE 21 found under ~/tools/jdk-21*/bin/java; "
            "install one (see examples/imu_posture/README.md)"
        )
    return str(candidates[-1])


BODY_PART_HEAD = 1
BODY_PART_WAIST = 4
BODY_PART_LEFT_UPPER_ARM = 16
BODY_PART_RIGHT_UPPER_ARM = 17
BODY_PART_LEFT_LOWER_ARM = 14
BODY_PART_RIGHT_LOWER_ARM = 15
RESET_TYPE_FULL = 1

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    if not condition:
        FAILURES.append(name)


def wait_port(port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"port {port} not listening after {timeout_s}s")


def launch_slimevr(java: str, jar: str, scratch: Path) -> subprocess.Popen:
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "config").mkdir(parents=True)
    log = open(scratch / "server.log", "w")
    proc = subprocess.Popen(
        [java, "-Djava.awt.headless=true", "-jar", jar, "run"],
        cwd=scratch,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    wait_port(21110, 90.0)
    return proc


def angle_about_x(quat: np.ndarray) -> float:
    return float(np.degrees(Rotation.from_quat(quat).as_rotvec()[0]))


def fit_sinusoid(t: np.ndarray, y: np.ndarray, freq_hz: float):
    omega = 2.0 * np.pi * freq_hz
    basis = np.column_stack([np.sin(omega * t), np.cos(omega * t), np.ones_like(t)])
    coeffs, _, _, _ = np.linalg.lstsq(basis, y, rcond=None)
    fit = basis @ coeffs
    residual = y - fit
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    amplitude = float(np.hypot(coeffs[0], coeffs[1]))
    phase = float(np.arctan2(coeffs[0], -coeffs[1]))
    return amplitude, phase, float(coeffs[2]), r2


def assert_elbow_swing(frames, part_id: int, label: str, t_motion0: float) -> None:
    samples = [
        (f.recv_time - t_motion0, f.bones[part_id])
        for f in frames
        if part_id in f.bones and f.recv_time - t_motion0 > 2.0
    ]
    check(f"{label}/samples", len(samples) > 100, f"{len(samples)} samples")
    if len(samples) <= 100:
        return
    t = np.array([s[0] for s in samples])
    theta = np.array([angle_about_x(s[1].rotation) for s in samples])

    amplitude, phase, offset, r2 = fit_sinusoid(t, theta, ELBOW_SWING_FREQ_HZ)
    half = ELBOW_SWING_MAX_DEG / 2.0
    check(
        f"{label}/amplitude",
        abs(amplitude - half) < 5.0,
        f"{amplitude:.2f}deg vs {half}deg",
    )
    check(f"{label}/offset", abs(offset - half) < 5.0, f"{offset:.2f}deg vs {half}deg")
    check(f"{label}/phase", abs(phase) < 0.6, f"{phase:.3f}rad vs 0")
    check(f"{label}/waveform_r2", r2 > 0.95, f"r2={r2:.4f} at {ELBOW_SWING_FREQ_HZ}Hz")

    axes = []
    for _, bone in samples:
        rotvec = Rotation.from_quat(bone.rotation).as_rotvec()
        angle = np.linalg.norm(rotvec)
        if np.degrees(angle) > 15.0:
            axes.append(rotvec / angle)
    if axes:
        mean_axis = np.mean(axes, axis=0)
        mean_axis /= np.linalg.norm(mean_axis)
        check(
            f"{label}/axis",
            float(mean_axis[0]) > 0.95,
            f"mean axis=({mean_axis[0]:+.3f},{mean_axis[1]:+.3f},{mean_axis[2]:+.3f}) vs +X",
        )
    else:
        check(f"{label}/axis", False, "no samples above 15deg")


def assert_waist_lean(frames, t_motion0: float) -> None:
    samples = [
        f.bones[BODY_PART_WAIST]
        for f in frames
        if BODY_PART_WAIST in f.bones and f.recv_time - t_motion0 > 2.0
    ]
    check("waist/samples", len(samples) > 100, f"{len(samples)} samples")
    if len(samples) <= 100:
        return
    rotvecs = np.array(
        [np.degrees(Rotation.from_quat(s.rotation).as_rotvec()) for s in samples]
    )
    mean = rotvecs.mean(axis=0)
    std = rotvecs.std(axis=0)
    check(
        "waist/pitch",
        abs(mean[0] - WAIST_LEAN_DEG) < 3.0,
        f"mean_x={mean[0]:+.2f}deg vs {WAIST_LEAN_DEG}deg",
    )
    check(
        "waist/other_axes",
        abs(mean[1]) < 3.0 and abs(mean[2]) < 3.0,
        f"mean_y={mean[1]:+.2f} mean_z={mean[2]:+.2f}",
    )
    check("waist/steady", float(np.max(std)) < 1.5, f"std={std}")


def assert_head_follow(frames, head: SimHead, t_motion0: float) -> None:
    samples = [
        (f.recv_time, f.bones[BODY_PART_HEAD])
        for f in frames
        if BODY_PART_HEAD in f.bones and f.recv_time - t_motion0 > 2.0
    ]
    check("head/samples", len(samples) > 100, f"{len(samples)} samples")
    if len(samples) <= 100:
        return
    errors = []
    for recv_time, bone in samples:
        expected_pos, _ = head_pose_slime(recv_time - head.t0)
        errors.append(abs(bone.head_position[0] - expected_pos[0]))
    max_err = float(np.max(errors))
    check(
        "head/x_follow",
        max_err < 0.05,
        f"max |x err|={max_err * 100:.2f}cm (drift wave)",
    )
    heights = np.array([b.head_position[1] for _, b in samples])
    check(
        "head/height",
        1.3 < float(heights.mean()) < 1.9,
        f"mean y={heights.mean():.3f}m for hmd at {sim_head.HEAD_HEIGHT_M}m",
    )


def assert_elbow_fk(
    frames, upper_id: int, lower_id: int, label: str, t_motion0: float
) -> None:
    errors = []
    for f in frames:
        if f.recv_time - t_motion0 < 2.0:
            continue
        upper = f.bones.get(upper_id)
        lower = f.bones.get(lower_id)
        if upper is None or lower is None:
            continue
        down = np.array([0.0, -upper.length, 0.0])
        predicted = upper.head_position + Rotation.from_quat(upper.rotation).apply(down)
        errors.append(np.linalg.norm(predicted - lower.head_position))
    check(f"{label}/fk_samples", len(errors) > 100, f"{len(errors)} samples")
    if errors:
        max_err = float(np.max(errors))
        check(
            f"{label}/elbow_fk",
            max_err < 0.02,
            f"max |p_elbow err|={max_err * 100:.2f}cm",
        )


def find_tracker(frame, body_part: int):
    for tracker in frame.trackers:
        if tracker.body_part == body_part and tracker.device_id is not None:
            return tracker
    return None


def find_unassigned_vmc(frame):
    for tracker in frame.trackers:
        if tracker.body_part == 0 and tracker.name.startswith("VMC"):
            return tracker
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--java", default=resolve_java())
    parser.add_argument("--jar", default=str(Path.home() / "tools/slimevr/slimevr.jar"))
    parser.add_argument("--scratch", default="/tmp/slimevr_ring_a")
    parser.add_argument("--record-seconds", type=float, default=18.0)
    args = parser.parse_args()

    print("== launching SlimeVR server headless ==")
    server = launch_slimevr(args.java, args.jar, Path(args.scratch))
    client = None
    fleet = None
    head = None
    try:
        client = SolarXRClient()
        client.start_feed(10)

        print("== enabling VMC input via RPC ==")
        client.send(build_enable_vmc())
        time.sleep(1.0)

        print("== pairing simulated tracker MACs ==")
        fleet = SimTrackerFleet()
        for tracker in fleet.trackers.values():
            client.send(
                build_add_known_device(":".join(f"{b:02X}" for b in tracker.mac))
            )
        time.sleep(0.5)

        print("== starting simulated trackers (neutral) ==")
        fleet.start()

        print("== starting simulated head via VMC ==")
        head = SimHead()
        head.start()

        print("== waiting for trackers in data feed ==")
        client.wait_for(
            lambda f: (
                find_tracker(f, BODY_PART_WAIST)
                and find_tracker(f, BODY_PART_LEFT_UPPER_ARM)
                and find_tracker(f, BODY_PART_RIGHT_UPPER_ARM)
                and find_unassigned_vmc(f)
            ),
            timeout_s=30.0,
        )

        print("== assigning VMC head + identity mounting on IMU trackers ==")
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

        print("== full reset at neutral pose ==")
        client.send(build_reset_request(RESET_TYPE_FULL))
        time.sleep(6.0)

        print("== enabling scripted motion, recording ==")
        client.start_recording()
        t_motion0 = fleet.enable_motion()
        time.sleep(args.record_seconds)
        frames = client.stop_recording()
        print(f"recorded {len(frames)} feed frames")

        print("== assertions ==")
        assert_elbow_swing(frames, BODY_PART_LEFT_UPPER_ARM, "left_arm", t_motion0)
        assert_elbow_swing(frames, BODY_PART_RIGHT_UPPER_ARM, "right_arm", t_motion0)
        assert_waist_lean(frames, t_motion0)
        assert_head_follow(frames, head, t_motion0)
        assert_elbow_fk(
            frames,
            BODY_PART_LEFT_UPPER_ARM,
            BODY_PART_LEFT_LOWER_ARM,
            "left_arm",
            t_motion0,
        )
        assert_elbow_fk(
            frames,
            BODY_PART_RIGHT_UPPER_ARM,
            BODY_PART_RIGHT_LOWER_ARM,
            "right_arm",
            t_motion0,
        )
    finally:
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

    if FAILURES:
        print(f"\nRING A FAILED: {len(FAILURES)} assertion(s): {FAILURES}")
        sys.exit(1)
    print("\nRING A PASSED: probe waveforms match injected tracker waveforms")


if __name__ == "__main__":
    main()
