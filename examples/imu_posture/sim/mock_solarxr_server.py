# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from dataclasses import dataclass

import all_generated as sx
import flatbuffers
from websockets.sync.server import serve

BODY_PART_WAIST = 4
BODY_PART_LEFT_LOWER_ARM = 14
BODY_PART_RIGHT_LOWER_ARM = 15
BODY_PART_LEFT_UPPER_ARM = 16
BODY_PART_RIGHT_UPPER_ARM = 17


@dataclass
class BoneSpec:
    body_part: int
    rotation: tuple[float, float, float, float]
    head_position: tuple[float, float, float]
    length: float = 0.25


@dataclass
class Phase:
    duration_s: float
    bones: list[BoneSpec] | None
    close_after: bool = False


def build_feed_update(bones: list[BoneSpec]) -> bytes:
    update = sx.DataFeedUpdateT()
    update.bones = []
    for spec in bones:
        bone = sx.BoneT()
        bone.bodyPart = spec.body_part
        quat = sx.QuatT()
        quat.x, quat.y, quat.z, quat.w = spec.rotation
        bone.rotationG = quat
        vec = sx.Vec3fT()
        vec.x, vec.y, vec.z = spec.head_position
        bone.headPositionG = vec
        bone.boneLength = spec.length
        update.bones.append(bone)

    header = sx.DataFeedMessageHeaderT()
    header.messageType = sx.DataFeedMessage.DataFeedUpdate
    header.message = update

    bundle = sx.MessageBundleT()
    bundle.dataFeedMsgs = [header]

    builder = flatbuffers.Builder(2048)
    builder.Finish(bundle.Pack(builder))
    return bytes(builder.Output())


def is_start_data_feed(payload: bytes) -> bool:
    bundle = sx.MessageBundle.GetRootAs(payload, 0)
    for i in range(bundle.DataFeedMsgsLength()):
        header = bundle.DataFeedMsgs(i)
        if header.MessageType() == sx.DataFeedMessage.StartDataFeed:
            return True
    return False


class MockSolarXRServer:
    def __init__(
        self, port: int, first_phases: list[Phase], reconnect_phases: list[Phase]
    ):
        self.port = port
        self.first_phases = first_phases
        self.reconnect_phases = reconnect_phases
        self.connection_count = 0
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    def _handle(self, ws) -> None:
        with self._lock:
            self.connection_count += 1
            count = self.connection_count
        print(f"mock: connection #{count}")
        try:
            while True:
                msg = ws.recv(timeout=30.0)
                if isinstance(msg, bytes) and is_start_data_feed(msg):
                    break
        except Exception:
            return
        print(f"mock: StartDataFeed received on connection #{count}")

        phases = self.first_phases if count == 1 else self.reconnect_phases
        for phase in phases:
            deadline = time.monotonic() + phase.duration_s
            while time.monotonic() < deadline:
                if phase.bones is not None:
                    try:
                        ws.send(build_feed_update(phase.bones))
                    except Exception:
                        return
                time.sleep(0.02)
            if phase.close_after:
                print(f"mock: closing connection #{count}")
                try:
                    ws.close()
                except Exception:
                    pass
                return

    def start(self) -> None:
        self._server = serve(self._handle, "127.0.0.1", self.port)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
