# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import socket
import threading
import time

import numpy as np
from pythonosc.udp_client import SimpleUDPClient

from slimevr_math import quat_identity, slime_to_unity_pos, slime_to_unity_quat

VMC_PORT_IN = 39540

HEAD_HEIGHT_M = 1.70
DRIFT_AMPLITUDE_M = 0.10
DRIFT_FREQ_HZ = 0.05


def head_pose_slime(t: float) -> tuple[np.ndarray, np.ndarray]:
    x = DRIFT_AMPLITUDE_M * np.sin(2.0 * np.pi * DRIFT_FREQ_HZ * t)
    return np.array([x, HEAD_HEIGHT_M, 0.0]), quat_identity()


class SimHead:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = VMC_PORT_IN,
        rate_hz: float = 60.0,
        vmc_out_port: int = 39541,
    ):
        self.client = SimpleUDPClient(host, port)
        self.rate_hz = rate_hz
        self._stop = threading.Event()
        self._thread = None
        self.t0 = time.monotonic()
        self._vmc_out_sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._vmc_out_sink.bind(("127.0.0.1", vmc_out_port))
        except OSError:
            self._vmc_out_sink = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period = 1.0 / self.rate_hz
        while not self._stop.is_set():
            t = time.monotonic() - self.t0
            pos_slime, quat_slime = head_pose_slime(t)
            pos_unity = slime_to_unity_pos(pos_slime)
            quat_unity = slime_to_unity_quat(quat_slime)
            self.client.send_message(
                "/VMC/Ext/Hmd/Pos",
                [
                    "Head",
                    float(pos_unity[0]),
                    float(pos_unity[1]),
                    float(pos_unity[2]),
                    float(quat_unity[0]),
                    float(quat_unity[1]),
                    float(quat_unity[2]),
                    float(quat_unity[3]),
                ],
            )
            time.sleep(period)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._vmc_out_sink:
            self._vmc_out_sink.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=VMC_PORT_IN)
    args = parser.parse_args()

    head = SimHead(host=args.host, port=args.port)
    head.start()
    print(f"streaming head pose to VMC {args.host}:{args.port}")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        head.stop()


if __name__ == "__main__":
    main()
