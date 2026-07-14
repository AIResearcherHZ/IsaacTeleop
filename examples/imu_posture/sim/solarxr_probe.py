# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import time

import numpy as np
from scipy.spatial.transform import Rotation

from solarxr_client import SolarXRClient

BODY_PART_HEAD = 1
BODY_PART_WAIST = 4
BODY_PART_LEFT_UPPER_ARM = 16
BODY_PART_RIGHT_UPPER_ARM = 17

WATCHED = {
    BODY_PART_HEAD: "head",
    BODY_PART_WAIST: "waist",
    BODY_PART_LEFT_UPPER_ARM: "left_upper_arm",
    BODY_PART_RIGHT_UPPER_ARM: "right_upper_arm",
}


def format_bone(sample) -> str:
    rotvec_deg = np.degrees(Rotation.from_quat(sample.rotation).as_rotvec())
    pos = sample.head_position
    return (
        f"rotvec_deg=({rotvec_deg[0]:+7.2f},{rotvec_deg[1]:+7.2f},{rotvec_deg[2]:+7.2f}) "
        f"head_pos=({pos[0]:+6.3f},{pos[1]:+6.3f},{pos[2]:+6.3f}) len={sample.length:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:21110")
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()

    client = SolarXRClient(url=args.url)
    client.start_feed(10)
    print(f"connected to {args.url}, streaming bones")
    try:
        while True:
            time.sleep(args.interval)
            frame = client.latest
            if frame is None:
                print("no data feed update yet")
                continue
            lines = []
            for part_id, label in WATCHED.items():
                bone = frame.bones.get(part_id)
                lines.append(
                    f"  {label:16s} {format_bone(bone) if bone else 'missing'}"
                )
            trackers = ", ".join(
                f"{t.name or t.tracker_num}(part={t.body_part})" for t in frame.trackers
            )
            print(f"bones={len(frame.bones)} trackers=[{trackers}]")
            print("\n".join(lines))
    except KeyboardInterrupt:
        client.close()


if __name__ == "__main__":
    main()
