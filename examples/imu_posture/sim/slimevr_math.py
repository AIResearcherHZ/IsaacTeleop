# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from scipy.spatial.transform import Rotation


def quat_rx(angle_rad: float) -> np.ndarray:
    return Rotation.from_rotvec([angle_rad, 0.0, 0.0]).as_quat()


def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (Rotation.from_quat(a) * Rotation.from_quat(b)).as_quat()


def slime_to_firmware_quat(q_slime: np.ndarray) -> np.ndarray:
    axes_offset_inv = Rotation.from_rotvec([np.pi / 2.0, 0.0, 0.0])
    return (axes_offset_inv * Rotation.from_quat(q_slime)).as_quat()


def slime_to_unity_pos(p_slime: np.ndarray) -> np.ndarray:
    return np.array([p_slime[0], p_slime[1], -p_slime[2]])


def slime_to_unity_quat(q_slime: np.ndarray) -> np.ndarray:
    x, y, z, w = q_slime
    return np.array([-x, -y, z, w])


def rotation_angle_about_axis(q_xyzw: np.ndarray, axis: np.ndarray) -> float:
    rotvec = Rotation.from_quat(q_xyzw).as_rotvec()
    return float(np.dot(rotvec, axis / np.linalg.norm(axis)))


def quat_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    delta = Rotation.from_quat(q_a).inv() * Rotation.from_quat(q_b)
    return float(np.degrees(np.linalg.norm(delta.as_rotvec())))
