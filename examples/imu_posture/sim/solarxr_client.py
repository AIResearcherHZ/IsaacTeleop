# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time
from dataclasses import dataclass, field

import all_generated as sx
import flatbuffers
import numpy as np
from websockets.sync.client import connect


@dataclass
class BoneSample:
    rotation: np.ndarray
    head_position: np.ndarray
    length: float


@dataclass
class TrackerSample:
    body_part: int
    name: str
    rotation: np.ndarray | None
    position: np.ndarray | None
    device_id: int | None
    tracker_num: int


@dataclass
class FeedFrame:
    recv_time: float
    bones: dict[int, BoneSample] = field(default_factory=dict)
    trackers: list[TrackerSample] = field(default_factory=list)


def _pack_bundle(bundle: sx.MessageBundleT) -> bytes:
    builder = flatbuffers.Builder(1024)
    builder.Finish(bundle.Pack(builder))
    return bytes(builder.Output())


def build_start_data_feed(interval_ms: int = 10) -> bytes:
    tracker_mask = sx.TrackerDataMaskT()
    tracker_mask.info = True
    tracker_mask.status = True
    tracker_mask.rotation = True
    tracker_mask.position = True
    tracker_mask.rotationReferenceAdjusted = True

    device_mask = sx.DeviceDataMaskT()
    device_mask.deviceData = True
    device_mask.trackerData = tracker_mask

    config = sx.DataFeedConfigT()
    config.minimumTimeSinceLast = interval_ms
    config.boneMask = True
    config.syntheticTrackersMask = tracker_mask
    config.dataMask = device_mask

    start = sx.StartDataFeedT()
    start.dataFeeds = [config]

    header = sx.DataFeedMessageHeaderT()
    header.messageType = sx.DataFeedMessage.StartDataFeed
    header.message = start

    bundle = sx.MessageBundleT()
    bundle.dataFeedMsgs = [header]
    return _pack_bundle(bundle)


def _rpc_bundle(msg_type: int, msg) -> bytes:
    header = sx.RpcMessageHeaderT()
    header.messageType = msg_type
    header.message = msg

    bundle = sx.MessageBundleT()
    bundle.rpcMsgs = [header]
    return _pack_bundle(bundle)


def build_add_known_device(mac: str) -> bytes:
    req = sx.AddUnknownDeviceRequestT()
    req.macAddress = mac
    return _rpc_bundle(sx.RpcMessage.AddUnknownDeviceRequest, req)


def build_reset_request(reset_type: int) -> bytes:
    req = sx.ResetRequestT()
    req.resetType = reset_type
    return _rpc_bundle(sx.RpcMessage.ResetRequest, req)


def build_enable_vmc(port_in: int = 39540, port_out: int = 39541) -> bytes:
    osc = sx.OSCSettingsT()
    osc.enabled = True
    osc.portIn = port_in
    osc.portOut = port_out
    osc.address = "127.0.0.1"

    vmc = sx.VMCOSCSettingsT()
    vmc.oscSettings = osc
    vmc.anchorHip = False
    vmc.mirrorTracking = False

    req = sx.ChangeSettingsRequestT()
    req.vmcOsc = vmc
    return _rpc_bundle(sx.RpcMessage.ChangeSettingsRequest, req)


def build_assign_tracker(
    device_id: int | None,
    tracker_num: int,
    body_part: int,
    display_name: str,
    identity_mounting: bool = False,
) -> bytes:
    tracker_id = sx.TrackerIdT()
    if device_id is not None:
        did = sx.DeviceIdT()
        did.id = device_id
        tracker_id.deviceId = did
    tracker_id.trackerNum = tracker_num

    req = sx.AssignTrackerRequestT()
    req.trackerId = tracker_id
    req.bodyPosition = body_part
    req.displayName = display_name
    req.allowDriftCompensation = False
    if identity_mounting:
        quat = sx.QuatT()
        quat.x = 0.0
        quat.y = 0.0
        quat.z = 0.0
        quat.w = 1.0
        req.mountingOrientation = quat
    return _rpc_bundle(sx.RpcMessage.AssignTrackerRequest, req)


def _quat_to_np(quat) -> np.ndarray | None:
    if quat is None:
        return None
    return np.array([quat.X(), quat.Y(), quat.Z(), quat.W()], dtype=np.float64)


def _vec_to_np(vec) -> np.ndarray | None:
    if vec is None:
        return None
    return np.array([vec.X(), vec.Y(), vec.Z()], dtype=np.float64)


def _parse_tracker(tracker_data, default_device_id: int | None) -> TrackerSample:
    body_part = 0
    name = ""
    info = tracker_data.Info()
    if info is not None:
        body_part = info.BodyPart()
        raw_name = info.DisplayName()
        if raw_name:
            name = raw_name.decode()
    device_id = default_device_id
    tracker_num = 0
    tid = tracker_data.TrackerId()
    if tid is not None:
        tracker_num = tid.TrackerNum()
        if tid.DeviceId() is not None:
            device_id = tid.DeviceId().Id()
    return TrackerSample(
        body_part=body_part,
        name=name,
        rotation=_quat_to_np(tracker_data.Rotation()),
        position=_vec_to_np(tracker_data.Position()),
        device_id=device_id,
        tracker_num=tracker_num,
    )


def parse_frame(buf: bytes) -> FeedFrame | None:
    bundle = sx.MessageBundle.GetRootAs(buf, 0)
    frame = FeedFrame(recv_time=time.monotonic())
    got_update = False
    for i in range(bundle.DataFeedMsgsLength()):
        header = bundle.DataFeedMsgs(i)
        if header.MessageType() != sx.DataFeedMessage.DataFeedUpdate:
            continue
        update = sx.DataFeedUpdate()
        update.Init(header.Message().Bytes, header.Message().Pos)
        got_update = True
        for j in range(update.BonesLength()):
            bone = update.Bones(j)
            rotation = _quat_to_np(bone.RotationG())
            head_pos = _vec_to_np(bone.HeadPositionG())
            if rotation is None or head_pos is None:
                continue
            frame.bones[bone.BodyPart()] = BoneSample(
                rotation=rotation, head_position=head_pos, length=bone.BoneLength()
            )
        for j in range(update.SyntheticTrackersLength()):
            frame.trackers.append(_parse_tracker(update.SyntheticTrackers(j), None))
        for j in range(update.DevicesLength()):
            device = update.Devices(j)
            device_id = device.Id().Id() if device.Id() is not None else None
            for k in range(device.TrackersLength()):
                frame.trackers.append(_parse_tracker(device.Trackers(k), device_id))
    return frame if got_update else None


class SolarXRClient:
    def __init__(self, url: str = "ws://127.0.0.1:21110"):
        self.ws = connect(url, max_size=2**22)
        self.frames: list[FeedFrame] = []
        self.latest: FeedFrame | None = None
        self.recording = threading.Event()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self.ws.recv(timeout=1.0)
            except TimeoutError:
                continue
            except Exception:
                return
            if not isinstance(msg, bytes):
                continue
            try:
                frame = parse_frame(msg)
            except Exception as exc:
                print(f"solarxr frame parse error: {exc!r}")
                continue
            if frame is None:
                continue
            with self._lock:
                self.latest = frame
                if self.recording.is_set():
                    self.frames.append(frame)

    def send(self, payload: bytes) -> None:
        self.ws.send(payload)

    def start_feed(self, interval_ms: int = 10) -> None:
        self.send(build_start_data_feed(interval_ms))

    def start_recording(self) -> None:
        with self._lock:
            self.frames = []
        self.recording.set()

    def stop_recording(self) -> list[FeedFrame]:
        self.recording.clear()
        with self._lock:
            return list(self.frames)

    def wait_for(self, predicate, timeout_s: float, poll_s: float = 0.2):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                latest = self.latest
            if latest is not None:
                result = predicate(latest)
                if result:
                    return result
            time.sleep(poll_s)
        raise TimeoutError("condition not met on SolarXR feed")

    def close(self) -> None:
        self._stop.set()
        try:
            self.ws.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)
