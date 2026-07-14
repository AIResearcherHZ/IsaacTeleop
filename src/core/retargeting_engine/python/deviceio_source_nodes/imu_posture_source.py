# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
IMU Posture Source Node - DeviceIO to Retargeting Engine converter.

Converts raw ImuPostureOutput flatbuffer data to standard ImuPostureInput tensor format.
"""

from __future__ import annotations

import numpy as np
from typing import Any, TYPE_CHECKING
from .interface import IDeviceIOSource
from ..interface.retargeter_core_types import RetargeterIO, RetargeterIOType
from ..interface.tensor_group import TensorGroup
from ..tensor_types import ImuPostureInput, ImuPostureInputIndex
from ..interface.tensor_group_type import OptionalType
from .deviceio_tensor_types import DeviceIOImuPostureOutputTracked

if TYPE_CHECKING:
    from isaacteleop.deviceio import ITracker
    from isaacteleop.schema import ImuPostureOutputTrackedT

DEFAULT_IMU_POSTURE_COLLECTION_ID = "imu_posture"


def _pose_to_array(part) -> np.ndarray:
    pose = part.pose
    return np.array(
        [
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ],
        dtype=np.float32,
    )


class ImuPostureSource(IDeviceIOSource):
    """
    Stateless converter: DeviceIO ImuPostureOutput -> ImuPostureInput tensors.

    Inputs:
        - "deviceio_imu_posture": Raw ImuPostureOutput flatbuffer from ImuPostureTracker

    Outputs (Optional — absent when the imu_posture plugin is not pushing data):
        - "imu_posture": OptionalTensorGroup (check ``.is_none`` before access)
    """

    IMU_POSTURE = "imu_posture"

    def __init__(
        self, name: str, collection_id: str = DEFAULT_IMU_POSTURE_COLLECTION_ID
    ) -> None:
        """Initialize stateless IMU posture source node.

        Creates an ImuPostureTracker instance for TeleopSession to discover and use.

        Args:
            name: Unique name for this source node
            collection_id: Tensor collection ID (must match the imu_posture plugin).
        """
        import isaacteleop.deviceio as deviceio

        self._posture_tracker = deviceio.ImuPostureTracker(collection_id)
        self._collection_id = collection_id
        super().__init__(name)

    def get_tracker(self) -> "ITracker":
        """Get the ImuPostureTracker instance.

        Returns:
            The ImuPostureTracker instance for TeleopSession to initialize
        """
        return self._posture_tracker

    def poll_tracker(self, deviceio_session: Any) -> RetargeterIO:
        """Poll posture tracker and return input data.

        Args:
            deviceio_session: The active DeviceIO session.

        Returns:
            Dict with "deviceio_imu_posture" TensorGroup containing ImuPostureOutputTrackedT.
        """
        tracked = self._posture_tracker.get_posture_data(deviceio_session)
        tg = TensorGroup(DeviceIOImuPostureOutputTracked())
        tg[0] = tracked
        return {"deviceio_imu_posture": tg}

    def input_spec(self) -> RetargeterIOType:
        """Declare DeviceIO IMU posture input."""
        return {
            "deviceio_imu_posture": DeviceIOImuPostureOutputTracked(),
        }

    def output_spec(self) -> RetargeterIOType:
        """Declare standard IMU posture output (Optional — may be absent)."""
        return {
            "imu_posture": OptionalType(ImuPostureInput()),
        }

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        """
        Convert DeviceIO ImuPostureOutputTrackedT to standard ImuPostureInput tensors.

        Calls ``set_none()`` on the output when posture data is inactive.

        Args:
            inputs: Dict with "deviceio_imu_posture" containing ImuPostureOutputTrackedT wrapper
            outputs: Dict with "imu_posture" OptionalTensorGroup
            context: Shared ComputeContext for the current step (carries GraphTime).
        """
        tracked: "ImuPostureOutputTrackedT" = inputs["deviceio_imu_posture"][0]
        posture = tracked.data

        out = outputs["imu_posture"]
        if (
            posture is None
            or posture.waist is None
            or posture.left_elbow is None
            or posture.right_elbow is None
        ):
            out.set_none()
            return

        out[ImuPostureInputIndex.WAIST_POSE] = _pose_to_array(posture.waist)
        out[ImuPostureInputIndex.LEFT_ELBOW_POSE] = _pose_to_array(posture.left_elbow)
        out[ImuPostureInputIndex.RIGHT_ELBOW_POSE] = _pose_to_array(posture.right_elbow)
        out[ImuPostureInputIndex.VALID] = np.array(
            [
                1 if posture.waist.is_valid else 0,
                1 if posture.left_elbow.is_valid else 0,
                1 if posture.right_elbow.is_valid else 0,
            ],
            dtype=np.uint8,
        )
