<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# IMU Posture 无硬件模拟测试 pipeline

按 `IMU_TELEOP_RESEARCH.md` 第 6 节实现的三个隔离验收环,全程无需任何 tracker 硬件或头显。

## 依赖

- SlimeVR Server jar(headless):`java -Djava.awt.headless=true -jar slimevr.jar run`(Java 17+)
- SolarXR Python 绑定:`flatc --python --gen-object-api --gen-onefile --gen-all -o <out> SolarXR-Protocol/schema/all.fbs`(flatc 22.10.26),运行时 `PYTHONPATH=<out>`
- 本仓库构建产物:`cmake -B build -DBUILD_EXAMPLES=ON && cmake --build build --parallel`,并安装 `build/wheels/isaacteleop-*.whl`
- 环 B/C 需要 CloudXR 运行时:`python -m isaacteleop.cloudxr --accept-eula`,应用侧 `XR_RUNTIME_JSON=~/.cloudxr/openxr_cloudxr.json`
- Python 包:`numpy scipy websockets python-osc flatbuffers mcap pin`

## 环 A:模拟 tracker → SlimeVR → SolarXR

```
PYTHONPATH=<solarxr_py> python sim/ring_a_test.py
```

自动完成:headless 启动 SlimeVR → `AddUnknownDeviceRequest` 配对 3 个模拟 tracker(固件 UDP 协议,预设 WAIST / LEFT_UPPER_ARM / RIGHT_UPPER_ARM)→ `sim_head.py` 经 VMC 注入头位姿并 `AssignTrackerRequest` 指到 HEAD → identity mounting + full reset → 注入肘部 0→90° 正弦摆动与腰部 -20° 前倾 → `solarxr_client` 订阅骨骼数据并断言幅值/相位/轴向/头跟随/肘位置 FK。

单独观察数据:`python sim/solarxr_probe.py`。

## 环 B:imu_posture 插件单测(不涉及 SlimeVR)

```
PYTHONPATH=<solarxr_py> python sim/ring_b_test.py
```

`mock_solarxr_server.py` 回放固定 FlatBuffers data-feed 帧 → `imu_posture_plugin` 经 `SchemaPusher` 推流 → `imu_posture_printer` 打印;断言逐字段一致、缺骨骼分部 `is_valid=0`、断连时 `Tracked.data=null`、自动重连恢复。

## 环 C:MCAP 录制 + PostureRetargeter 离线回放

```
PYTHONPATH=<solarxr_py> python sim/ring_c_test.py            # 录制 + 回放
PYTHONPATH=<solarxr_py> python sim/ring_c_test.py --replay-only
```

录制:环 A+B 全链路拼接(模拟 tracker + VMC 头 → SlimeVR → 插件 → `ImuPostureSource` → `TeleopSession` + `McapRecordingConfig`),运动程序分段:中立 → 腰前倾 → 双肘摆动 → 左臂 tracker 掉线(SlimeVR 超时 → `is_valid=false`)。

回放:`SessionMode.REPLAY` 走 MCAP 驱动 `PostureRetargeter`(`config/posture_test_robot.urdf`,腰关节直接映射 + 双肘目标点阻尼最小二乘 IK),断言腰关节 -20°、肩关节角逐帧等于解析预期(p95 < 0.001°)、`is_valid=false` 帧保持不外推。
