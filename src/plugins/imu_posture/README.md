<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# IMU Posture Plugin

Connects to a SlimeVR server's SolarXR WebSocket API (default `ws://127.0.0.1:21110`),
subscribes to the skeleton bone data feed, and pushes `ImuPostureOutput` (waist pose +
left/right elbow target points, SlimeVR world frame: +Y up, -Z forward, right-handed)
via the OpenXR `XR_NVX1_push_tensor` extension.

```
imu_posture_plugin [host] [port] [collection_id]
```

Defaults: `127.0.0.1 21110 imu_posture`.

While the SolarXR connection is down, the tensor collection is destroyed so
`ImuPostureTracker` consumers observe `Tracked.data = null` instead of stale data.
The connection is retried once per second.

`solarxr_generated.h` is generated from
[SolarXR-Protocol](https://github.com/SlimeVR/SolarXR-Protocol) (`schema/all.fbs`) with
`flatc --cpp --scoped-enums --gen-all` at flatc v24.3.25 to match the FlatBuffers runtime
pinned in `deps/third_party`.
