# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Posture Retargeter Module.

Maps IMU posture targets (waist orientation + both elbow target points, e.g. from
SlimeVR via the imu_posture device) to robot joint targets: the waist orientation is
projected onto the robot waist joint axis, and each elbow target point drives the
corresponding arm joints through damped-least-squares position IK (Pinocchio).

Frames with ``is_valid == 0`` for a body part hold the last commanded joints for that
part; they are never extrapolated.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from isaacteleop.retargeting_engine.interface import (
    BaseRetargeter,
    RetargeterIOType,
)
from isaacteleop.retargeting_engine.interface.retargeter_core_types import RetargeterIO
from isaacteleop.retargeting_engine.interface.tensor_group_type import (
    OptionalType,
    TensorGroupType,
)
from isaacteleop.retargeting_engine.tensor_types import (
    FloatType,
    ImuPostureInput,
    ImuPostureInputIndex,
)


@dataclass
class PostureRetargeterConfig:
    """Configuration for PostureRetargeter.

    ``human_*`` fields calibrate the mapping from the human tracking frame to the
    robot: elbow targets are expressed relative to the calibrated human shoulder,
    scaled by robot/human upper-arm length, and re-anchored at the robot shoulder.
    """

    urdf_path: str = ""
    waist_joint: str = "waist_pitch"
    waist_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    left_arm_joints: tuple[str, ...] = ("left_shoulder_pitch", "left_shoulder_roll")
    right_arm_joints: tuple[str, ...] = ("right_shoulder_pitch", "right_shoulder_roll")
    left_elbow_frame: str = "left_elbow_link"
    right_elbow_frame: str = "right_elbow_link"
    human_left_shoulder: tuple[float, float, float] = (0.0, 0.0, 0.0)
    human_right_shoulder: tuple[float, float, float] = (0.0, 0.0, 0.0)
    human_upper_arm_length: float = 0.25
    ik_iterations: int = 50
    ik_damping: float = 1e-6
    ik_tolerance: float = 1e-5
    joint_names: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        self.joint_names = (
            self.waist_joint,
            *self.left_arm_joints,
            *self.right_arm_joints,
        )


class _ArmChain:
    def __init__(self, model, joint_names, frame_name, human_shoulder, scale):
        import pinocchio as pin

        self.q_indices = np.array(
            [model.joints[model.getJointId(name)].idx_q for name in joint_names]
        )
        self.v_indices = np.array(
            [model.joints[model.getJointId(name)].idx_v for name in joint_names]
        )
        self.frame_id = model.getFrameId(frame_name)
        if self.frame_id >= model.nframes:
            raise ValueError(f"frame '{frame_name}' not found in URDF")
        self.human_shoulder = np.asarray(human_shoulder, dtype=np.float64)
        self.scale = scale

        data = model.createData()
        pin.forwardKinematics(model, data, pin.neutral(model))
        pin.updateFramePlacements(model, data)
        self.robot_shoulder = data.oMi[
            model.getJointId(joint_names[0])
        ].translation.copy()

    def map_target(self, human_elbow: np.ndarray) -> np.ndarray:
        return self.robot_shoulder + (human_elbow - self.human_shoulder) * self.scale


class PostureRetargeter(BaseRetargeter):
    """
    Retargets IMU posture targets to robot joint angles.

    Input:
        - "imu_posture": Optional ImuPostureInput (waist/left_elbow/right_elbow poses + valid flags)

    Output:
        - "posture_joints": one float per configured joint, ordered
          (waist_joint, *left_arm_joints, *right_arm_joints)
    """

    def __init__(self, name: str, config: PostureRetargeterConfig):
        import pinocchio as pin

        self._config = config
        self._pin = pin
        self._model = pin.buildModelFromUrdf(config.urdf_path)
        self._data = self._model.createData()
        self._q = pin.neutral(self._model)

        scale = self._arm_length_scale()
        self._left_arm = _ArmChain(
            self._model,
            config.left_arm_joints,
            config.left_elbow_frame,
            config.human_left_shoulder,
            scale,
        )
        self._right_arm = _ArmChain(
            self._model,
            config.right_arm_joints,
            config.right_elbow_frame,
            config.human_right_shoulder,
            scale,
        )
        self._waist_q_index = self._model.joints[
            self._model.getJointId(config.waist_joint)
        ].idx_q
        self._waist_axis = np.asarray(config.waist_axis, dtype=np.float64)
        self._waist_axis /= np.linalg.norm(self._waist_axis)

        super().__init__(name)

    def _arm_length_scale(self) -> float:
        pin = self._pin
        data = self._model.createData()
        q_neutral = pin.neutral(self._model)
        pin.forwardKinematics(self._model, data, q_neutral)
        pin.updateFramePlacements(self._model, data)
        config = self._config
        shoulder_joint = self._model.getJointId(config.left_arm_joints[0])
        elbow_frame = self._model.getFrameId(config.left_elbow_frame)
        robot_length = float(
            np.linalg.norm(
                data.oMf[elbow_frame].translation - data.oMi[shoulder_joint].translation
            )
        )
        return robot_length / config.human_upper_arm_length

    def input_spec(self) -> RetargeterIOType:
        return {"imu_posture": OptionalType(ImuPostureInput())}

    def output_spec(self) -> RetargeterIOType:
        return {
            "posture_joints": TensorGroupType(
                "posture_joints",
                [FloatType(joint_name) for joint_name in self._config.joint_names],
            )
        }

    def _solve_arm(self, arm: _ArmChain, human_elbow: np.ndarray) -> None:
        pin = self._pin
        config = self._config
        target = arm.map_target(human_elbow)
        for _ in range(config.ik_iterations):
            pin.forwardKinematics(self._model, self._data, self._q)
            pin.updateFramePlacements(self._model, self._data)
            error = target - self._data.oMf[arm.frame_id].translation
            if np.linalg.norm(error) < config.ik_tolerance:
                break
            jacobian = pin.computeFrameJacobian(
                self._model,
                self._data,
                self._q,
                arm.frame_id,
                pin.LOCAL_WORLD_ALIGNED,
            )[:3, arm.v_indices]
            gram = jacobian @ jacobian.T + config.ik_damping * np.eye(3)
            delta = jacobian.T @ np.linalg.solve(gram, error)
            self._q[arm.q_indices] += delta

    def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context) -> None:
        if context is not None and context.execution_events.reset:
            self._q = self._pin.neutral(self._model)

        posture = inputs["imu_posture"]
        if not posture.is_none:
            valid = np.from_dlpack(posture[ImuPostureInputIndex.VALID])
            if valid[0]:
                waist_pose = np.from_dlpack(posture[ImuPostureInputIndex.WAIST_POSE])
                rotvec = Rotation.from_quat(waist_pose[3:7]).as_rotvec()
                self._q[self._waist_q_index] = float(rotvec @ self._waist_axis)
            if valid[1]:
                left_pose = np.from_dlpack(
                    posture[ImuPostureInputIndex.LEFT_ELBOW_POSE]
                )
                self._solve_arm(self._left_arm, left_pose[:3].astype(np.float64))
            if valid[2]:
                right_pose = np.from_dlpack(
                    posture[ImuPostureInputIndex.RIGHT_ELBOW_POSE]
                )
                self._solve_arm(self._right_arm, right_pose[:3].astype(np.float64))

        out = outputs["posture_joints"]
        for i, joint_name in enumerate(self._config.joint_names):
            joint = self._model.joints[self._model.getJointId(joint_name)]
            out[i] = float(self._q[joint.idx_q])
