# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reusable simulated-IMU stack.

Brings up the full no-hardware SlimeVR posture pipeline behind a context manager:
headless SlimeVR server, three firmware-protocol simulated trackers (waist + both
upper arms), a VMC-injected head anchor, tracker assignment / identity mounting /
full reset, and the ``imu_posture`` plugin that republishes SlimeVR skeleton bones
as ``ImuPostureOutput`` tensors for consumption by an IsaacTeleop session.

``__enter__`` returns the stack once posture data is being pushed; ``calibration``
then holds the measured human shoulder positions and upper-arm length for a
``PostureRetargeterConfig``. Call ``enable_motion()`` to start the scripted motion
program.
"""

import os
import subprocess
import time
from pathlib import Path

from ring_a_test import (
    resolve_java,
    BODY_PART_HEAD,
    BODY_PART_LEFT_UPPER_ARM,
    BODY_PART_RIGHT_UPPER_ARM,
    BODY_PART_WAIST,
    RESET_TYPE_FULL,
    find_tracker,
    find_unassigned_vmc,
    launch_slimevr,
)
from sim_head import SimHead
from sim_trackers import SimTrackerFleet, default_program
from solarxr_client import (
    SolarXRClient,
    build_add_known_device,
    build_assign_tracker,
    build_enable_vmc,
    build_reset_request,
)


def measure_human_calibration(client: SolarXRClient) -> dict:
    frame = client.latest
    left = frame.bones[BODY_PART_LEFT_UPPER_ARM]
    right = frame.bones[BODY_PART_RIGHT_UPPER_ARM]
    return {
        "human_left_shoulder": list(left.head_position),
        "human_right_shoulder": list(right.head_position),
        "human_upper_arm_length": float((left.length + right.length) / 2.0),
    }


class SimImuStack:
    def __init__(
        self,
        plugin_bin: str,
        runtime_json: str,
        program=default_program,
        java: str | None = None,
        jar: str | None = None,
        scratch: str = "/tmp/slimevr_sim_stack",
        collection_id: str = "imu_posture",
        neutral_reset_seconds: float = 6.0,
        plugin_log_path: str = "/tmp/sim_imu_plugin.log",
    ):
        self.plugin_bin = plugin_bin
        self.runtime_json = runtime_json
        self.program = program
        self.java = java or resolve_java()
        self.jar = jar or str(Path.home() / "tools/slimevr/slimevr.jar")
        self.scratch = scratch
        self.collection_id = collection_id
        self.neutral_reset_seconds = neutral_reset_seconds
        self.plugin_log_path = plugin_log_path

        self.calibration: dict | None = None
        self._server = None
        self._client = None
        self._fleet = None
        self._head = None
        self._plugin = None
        self._plugin_log = None

    def enable_motion(self) -> float:
        return self._fleet.enable_motion()

    def __enter__(self) -> "SimImuStack":
        self._server = launch_slimevr(self.java, self.jar, Path(self.scratch))
        self._client = SolarXRClient()
        self._client.start_feed(10)
        self._client.send(build_enable_vmc())

        self._fleet = SimTrackerFleet(program=self.program)
        for tracker in self._fleet.trackers.values():
            self._client.send(
                build_add_known_device(":".join(f"{b:02X}" for b in tracker.mac))
            )
        time.sleep(0.5)
        self._fleet.start()

        self._head = SimHead()
        self._head.start()

        self._client.wait_for(
            lambda f: (
                find_tracker(f, BODY_PART_WAIST)
                and find_tracker(f, BODY_PART_LEFT_UPPER_ARM)
                and find_tracker(f, BODY_PART_RIGHT_UPPER_ARM)
                and find_unassigned_vmc(f)
            ),
            timeout_s=30.0,
        )

        frame = self._client.latest
        vmc = find_unassigned_vmc(frame)
        self._client.send(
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
            self._client.send(
                build_assign_tracker(
                    tracker.device_id,
                    tracker.tracker_num,
                    part,
                    name,
                    identity_mounting=True,
                )
            )
        time.sleep(1.0)
        self._client.wait_for(lambda f: BODY_PART_HEAD in f.bones, timeout_s=15.0)

        self._client.send(build_reset_request(RESET_TYPE_FULL))
        time.sleep(self.neutral_reset_seconds)

        self.calibration = measure_human_calibration(self._client)

        env = dict(os.environ, XR_RUNTIME_JSON=self.runtime_json)
        self._plugin_log = open(self.plugin_log_path, "w")
        self._plugin = subprocess.Popen(
            [self.plugin_bin, "127.0.0.1", "21110", self.collection_id],
            stdout=self._plugin_log,
            stderr=subprocess.STDOUT,
            env=env,
        )
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._plugin:
            self._plugin.terminate()
            try:
                self._plugin.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._plugin.kill()
        if self._plugin_log:
            self._plugin_log.close()
        if self._head:
            self._head.stop()
        if self._fleet:
            self._fleet.stop()
        if self._client:
            self._client.close()
        if self._server:
            self._server.terminate()
            try:
                self._server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._server.kill()
