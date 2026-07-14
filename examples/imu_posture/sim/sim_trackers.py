# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import select
import socket
import struct
import threading
import time

import numpy as np

from slimevr_math import quat_identity, quat_rx, slime_to_firmware_quat

SLIMEVR_PORT = 6969
BOARD_TYPE_CUSTOM = 4
MCU_TYPE_ESP32 = 2
IMU_TYPE_BNO085 = 4
PROTOCOL_VERSION = 19

POSITION_WAIST = 5
POSITION_LEFT_UPPER_ARM = 15
POSITION_RIGHT_UPPER_ARM = 16

ELBOW_SWING_MAX_DEG = 90.0
ELBOW_SWING_FREQ_HZ = 0.25
WAIST_LEAN_DEG = -20.0


class SimTracker:
    def __init__(self, name: str, mac: bytes, position_id: int, server_ip: str):
        self.name = name
        self.mac = mac
        self.position_id = position_id
        self.server_addr = (server_ip, SLIMEVR_PORT)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 0))
        self.sock.settimeout(0.5)
        self.packet_id = 1
        self.connected = False

    def _next_id(self) -> int:
        pid = self.packet_id
        self.packet_id += 1
        return pid

    def _handshake_packet(self) -> bytes:
        fw = b"IsaacTeleop SimTracker"
        pkt = struct.pack(
            ">iqiii3ii",
            3,
            0,
            BOARD_TYPE_CUSTOM,
            IMU_TYPE_BNO085,
            MCU_TYPE_ESP32,
            0,
            0,
            0,
            PROTOCOL_VERSION,
        )
        pkt += struct.pack(">B", len(fw)) + fw + self.mac
        return pkt.ljust(128, b"\x00")

    def _sensor_info_packet(self) -> bytes:
        pkt = struct.pack(
            ">iqBBBhBBB",
            15,
            self._next_id(),
            0,
            1,
            IMU_TYPE_BNO085,
            0,
            0,
            self.position_id,
            0,
        )
        return pkt.ljust(128, b"\x00")

    def _rotation_packet(self, q_slime: np.ndarray) -> bytes:
        q_fw = slime_to_firmware_quat(q_slime)
        pkt = struct.pack(
            ">iqBBffffB",
            17,
            self._next_id(),
            0,
            1,
            float(q_fw[0]),
            float(q_fw[1]),
            float(q_fw[2]),
            float(q_fw[3]),
            0,
        )
        return pkt.ljust(128, b"\x00")

    def handshake(self, timeout_s: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.sock.sendto(self._handshake_packet(), self.server_addr)
            try:
                data, addr = self.sock.recvfrom(1024)
            except socket.timeout:
                continue
            if b"Hey OVR =D 5" in data:
                self.server_addr = addr
                self.connected = True
                self.sock.sendto(self._sensor_info_packet(), self.server_addr)
                return
        raise TimeoutError(f"{self.name}: SlimeVR server handshake timed out")

    def send_rotation(self, q_slime: np.ndarray) -> None:
        self.sock.sendto(self._rotation_packet(q_slime), self.server_addr)

    def send_heartbeat(self) -> None:
        self.sock.sendto(struct.pack(">i", 0).ljust(28, b"\x00"), self.server_addr)

    def drain(self) -> None:
        while select.select([self.sock], [], [], 0)[0]:
            try:
                self.sock.recvfrom(1024)
            except OSError:
                return


def waist_quat(t: float, motion: bool) -> np.ndarray:
    if not motion:
        return quat_identity()
    return quat_rx(np.radians(WAIST_LEAN_DEG))


def elbow_quat(t: float, motion: bool) -> np.ndarray:
    if not motion:
        return quat_identity()
    theta = np.radians(ELBOW_SWING_MAX_DEG / 2.0) * (
        1.0 - np.cos(2.0 * np.pi * ELBOW_SWING_FREQ_HZ * t)
    )
    return quat_rx(theta)


def default_program(t: float, motion: bool) -> dict:
    return {
        "waist": waist_quat(t, motion),
        "left_arm": elbow_quat(t, motion),
        "right_arm": elbow_quat(t, motion),
    }


class SimTrackerFleet:
    def __init__(
        self,
        server_ip: str = "127.0.0.1",
        rate_hz: float = 100.0,
        program=default_program,
    ):
        self.trackers = {
            "waist": SimTracker(
                "waist", b"\xde\xad\x01\x02\x03\x01", POSITION_WAIST, server_ip
            ),
            "left_arm": SimTracker(
                "left_arm",
                b"\xde\xad\x01\x02\x03\x02",
                POSITION_LEFT_UPPER_ARM,
                server_ip,
            ),
            "right_arm": SimTracker(
                "right_arm",
                b"\xde\xad\x01\x02\x03\x03",
                POSITION_RIGHT_UPPER_ARM,
                server_ip,
            ),
        }
        self.rate_hz = rate_hz
        self.program = program
        self.motion_enabled = threading.Event()
        self.motion_t0 = None
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        for tracker in self.trackers.values():
            tracker.handshake()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enable_motion(self) -> float:
        self.motion_t0 = time.monotonic()
        self.motion_enabled.set()
        return self.motion_t0

    def _run(self) -> None:
        period = 1.0 / self.rate_hz
        last_heartbeat = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            motion = self.motion_enabled.is_set()
            t = (now - self.motion_t0) if motion else 0.0
            quats = self.program(t, motion)
            for name, tracker in self.trackers.items():
                if quats.get(name) is not None:
                    tracker.send_rotation(quats[name])
            if now - last_heartbeat > 0.8:
                for name, tracker in self.trackers.items():
                    if quats.get(name) is not None:
                        tracker.send_heartbeat()
                        tracker.drain()
                last_heartbeat = now
            time.sleep(period)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        for tracker in self.trackers.values():
            tracker.sock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-ip", default="127.0.0.1")
    parser.add_argument("--neutral-seconds", type=float, default=10.0)
    args = parser.parse_args()

    fleet = SimTrackerFleet(server_ip=args.server_ip)
    fleet.start()
    print("trackers connected, holding neutral pose")
    time.sleep(args.neutral_seconds)
    fleet.enable_motion()
    print("motion enabled: elbow sine swing + waist lean")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        fleet.stop()


if __name__ == "__main__":
    main()
