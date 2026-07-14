# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from mock_solarxr_server import (
    BODY_PART_LEFT_LOWER_ARM,
    BODY_PART_LEFT_UPPER_ARM,
    BODY_PART_RIGHT_LOWER_ARM,
    BODY_PART_RIGHT_UPPER_ARM,
    BODY_PART_WAIST,
    BoneSpec,
    MockSolarXRServer,
    Phase,
)

MOCK_PORT = 21111

WAIST_A = BoneSpec(BODY_PART_WAIST, (0.1, 0.2, 0.3, 0.9273618), (0.011, 1.022, 0.033))
LEFT_UPPER_A = BoneSpec(
    BODY_PART_LEFT_UPPER_ARM, (0.258819, 0.0, 0.0, 0.9659258), (0.25, 1.4, 0.0)
)
LEFT_LOWER_A = BoneSpec(
    BODY_PART_LEFT_LOWER_ARM, (0.0, 0.0, 0.0, 1.0), (0.41, 1.22, -0.31)
)
RIGHT_UPPER_A = BoneSpec(
    BODY_PART_RIGHT_UPPER_ARM, (0.0, 0.258819, 0.0, 0.9659258), (-0.25, 1.4, 0.0)
)
RIGHT_LOWER_A = BoneSpec(
    BODY_PART_RIGHT_LOWER_ARM, (0.0, 0.0, 0.0, 1.0), (-0.42, 1.23, -0.32)
)
PHASE_A_BONES = [WAIST_A, LEFT_UPPER_A, LEFT_LOWER_A, RIGHT_UPPER_A, RIGHT_LOWER_A]

WAIST_B = BoneSpec(
    BODY_PART_WAIST, (0.0, 0.0, 0.3826834, 0.9238795), (0.05, 0.95, -0.05)
)
RIGHT_UPPER_B = BoneSpec(
    BODY_PART_RIGHT_UPPER_ARM, (0.0, 0.0, 0.0, 1.0), (-0.25, 1.4, 0.0)
)
RIGHT_LOWER_B = BoneSpec(
    BODY_PART_RIGHT_LOWER_ARM, (0.0, 0.0, 0.0, 1.0), (-0.5, 1.1, -0.2)
)
PHASE_B_BONES = [WAIST_B, RIGHT_UPPER_B, RIGHT_LOWER_B]

FIRST_PHASES = [
    Phase(6.0, PHASE_A_BONES),
    Phase(6.0, PHASE_B_BONES),
    Phase(0.0, None, close_after=True),
]
RECONNECT_PHASES = [Phase(30.0, PHASE_A_BONES)]

PART_RE = re.compile(
    r"(\w+)=\[pos=\(([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\) "
    r"quat=\(([-\d.eE]+),([-\d.eE]+),([-\d.eE]+),([-\d.eE]+)\) valid=([01])\]"
)

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    if not condition:
        FAILURES.append(name)


def parse_printer_line(line: str) -> dict | None:
    if not line.startswith("sample "):
        return None
    parts = {}
    for match in PART_RE.finditer(line):
        name = match.group(1)
        values = [float(match.group(i)) for i in range(2, 9)]
        parts[name] = {"pose": values, "valid": int(match.group(9))}
    return parts if parts else None


def part_matches(
    part: dict,
    spec: BoneSpec | None,
    elbow_pos: BoneSpec | None = None,
    tol: float = 1e-4,
) -> bool:
    pose = part["pose"]
    pos_src = elbow_pos if elbow_pos is not None else spec
    expected_pos = pos_src.head_position
    expected_quat = spec.rotation
    return all(abs(pose[i] - expected_pos[i]) < tol for i in range(3)) and all(
        abs(pose[3 + i] - expected_quat[i]) < tol for i in range(4)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--build-dir", default=str(Path(__file__).resolve().parents[3] / "build")
    )
    parser.add_argument(
        "--runtime-json", default=str(Path.home() / ".cloudxr/openxr_cloudxr.json")
    )
    args = parser.parse_args()

    build = Path(args.build_dir)
    plugin_bin = build / "src/plugins/imu_posture/imu_posture_plugin"
    printer_bin = build / "examples/schemaio/imu_posture_printer"
    for binary in (plugin_bin, printer_bin):
        if not binary.exists():
            print(f"missing binary: {binary}")
            sys.exit(2)

    env = dict(os.environ, XR_RUNTIME_JSON=args.runtime_json)

    print("== starting mock SolarXR server ==")
    mock = MockSolarXRServer(MOCK_PORT, FIRST_PHASES, RECONNECT_PHASES)
    mock.start()

    print("== starting imu_posture_plugin ==")
    plugin_log = open("/tmp/ring_b_plugin.log", "w")
    plugin = subprocess.Popen(
        [str(plugin_bin), "127.0.0.1", str(MOCK_PORT), "imu_posture"],
        stdout=plugin_log,
        stderr=subprocess.STDOUT,
        env=env,
    )

    print("== starting imu_posture_printer ==")
    printer_log_path = "/tmp/ring_b_printer.log"
    printer_log = open(printer_log_path, "w")
    printer = subprocess.Popen(
        [str(printer_bin), "1000000"],
        stdout=printer_log,
        stderr=subprocess.STDOUT,
        env=env,
    )

    try:
        print(
            "== running phases (A: full data, B: left arm missing, close, reconnect A) =="
        )
        time.sleep(22.0)
    finally:
        printer.terminate()
        plugin.terminate()
        for proc in (printer, plugin):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        mock.stop()
        printer_log.close()
        plugin_log.close()

    lines = Path(printer_log_path).read_text().splitlines()
    samples = []
    events = []
    for line in lines:
        parsed = parse_printer_line(line)
        if parsed:
            samples.append(parsed)
            events.append(("sample", parsed))
        elif line.strip() == "tracked.data=null":
            events.append(("null", None))

    check("printer/samples", len(samples) > 50, f"{len(samples)} samples parsed")

    phase_a = [
        s
        for s in samples
        if s["waist"]["valid"] == 1
        and s["left_elbow"]["valid"] == 1
        and part_matches(s["waist"], WAIST_A)
    ]
    check("phase_a/present", len(phase_a) > 10, f"{len(phase_a)} phase-A samples")
    if phase_a:
        sample = phase_a[-1]
        check(
            "phase_a/waist_fields",
            part_matches(sample["waist"], WAIST_A),
            f"waist={sample['waist']}",
        )
        check(
            "phase_a/left_elbow_fields",
            part_matches(sample["left_elbow"], LEFT_UPPER_A, elbow_pos=LEFT_LOWER_A),
            f"left_elbow={sample['left_elbow']}",
        )
        check(
            "phase_a/right_elbow_fields",
            part_matches(sample["right_elbow"], RIGHT_UPPER_A, elbow_pos=RIGHT_LOWER_A),
            f"right_elbow={sample['right_elbow']}",
        )

    phase_b = [
        s
        for s in samples
        if s["waist"]["valid"] == 1 and part_matches(s["waist"], WAIST_B)
    ]
    check("phase_b/present", len(phase_b) > 10, f"{len(phase_b)} phase-B samples")
    if phase_b:
        sample = phase_b[-1]
        check(
            "phase_b/left_elbow_invalid",
            sample["left_elbow"]["valid"] == 0,
            f"left_elbow valid={sample['left_elbow']['valid']} (left arm bones omitted)",
        )
        check(
            "phase_b/right_elbow_fields",
            part_matches(sample["right_elbow"], RIGHT_UPPER_B, elbow_pos=RIGHT_LOWER_B),
            f"right_elbow={sample['right_elbow']}",
        )

    null_indices = [i for i, (kind, _) in enumerate(events) if kind == "null"]
    check(
        "disconnect/null_seen", bool(null_indices), f"{len(null_indices)} null events"
    )
    if null_indices:
        after_null = [
            payload
            for kind, payload in events[null_indices[-1] :]
            if kind == "sample" and part_matches(payload["waist"], WAIST_A)
        ]
        check(
            "reconnect/data_resumes",
            len(after_null) > 5,
            f"{len(after_null)} phase-A samples after data=null",
        )
    check(
        "mock/reconnected",
        mock.connection_count >= 2,
        f"{mock.connection_count} connections",
    )

    if FAILURES:
        print(f"\nRING B FAILED: {len(FAILURES)} assertion(s): {FAILURES}")
        sys.exit(1)
    print("\nRING B PASSED: printer output matches mock-injected values field by field")


if __name__ == "__main__":
    main()
