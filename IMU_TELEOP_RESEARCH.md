# Quest 3 遥操作:腰 + 双肘目标点方案

2026-07-13。手末端位姿走手柄,腰 ×1、上臂 ×2 共 3 个 SlimeVR IMU tracker 提供姿态目标。

## 1. 架构

```
3×SlimeVR tracker(腰后 + 两上臂)──2.4G Wi-Fi──▶ SlimeVR Server(teleop 服务器上)
CloudXR HeadTracker 头位姿 ──自研 VMC 桥──▶ SlimeVR(骨架锚点)
SlimeVR Server ──SolarXR WebSocket (21110, FlatBuffers)──▶ 自研 IsaacTeleop 插件
  ──▶ ImuPostureSource(源节点)──▶ PostureRetargeter(腰姿态 + 双肘目标 → IK 加权任务)
手柄 SE3:ControllersSource ──▶ Se3AbsRetargeter(主任务)
全部输出 ──▶ TensorReorderer ──▶ action
```

SlimeVR 承担:标定(full reset / mounting reset / 身体比例 AutoBone,GUI 完成)、骨架 FK 求解(以头显为锚点,直接输出腰/肘位姿)、漂移管理(v1.2 硬件 ICM-45686 + 磁力计,双击手势重置)。

## 2. IsaacTeleop 相关现状

- 全身链路已存在:`src/core/schema/fbs/full_body.fbs`(`XR_BD_body_tracking` 24 关节,含肘/腰)→ `FullBodyTrackerPico` → `FullBodySource`
- Quest 3 原生 IOBT 可经 CloudXR 流入,肘部为摄像头实测、基本可用;下半身为生成式合成值,不可用作目标点
- 手末端链路现成:`ControllersSource` → `Se3AbsRetargeter`(参考 `examples/teleop/python/se3_retargeting_example.py`)
- Retargeter 扩展点:继承 `BaseRetargeter`,实现 `input_spec() / output_spec() / compute()`;在线调参用 `ParameterState`
- `TensorReorderer` 的 `output_order` 必须与环境 action space 严格一致,错了是静默控制错误

## 3. 官方接入规范

### Add a New Device 四步法(参考实现 `src/plugins/generic_3axis_pedal`)

1. Schema:`src/core/schema/fbs` 下建 `.fbs`,三层命名:`XxxOutput` / `XxxOutputTracked`(`data` 可空)/ `XxxOutputRecord`(MCAP `root_type`,带时间戳)
2. 插件:独立进程,`OpenXRSession`(`XR_NVX1_push_tensor` / `XR_NVX1_tensor_data`)+ `SchemaPusher`;`collection_id` 与 `tensor_identifier` 与 tracker 端一致;时间戳用 `core::os_monotonic_now_ns()`
3. Tracker:门面类(`ITracker`)+ live 后端(组合 `SchemaTracker`),注册 `LiveDeviceIOFactory`
4. printer 验证:照 `examples/schemaio/pedal_printer.cpp`,pusher/printer 两终端对跑

### 时间戳规范

`DeviceDataTimestamp`:`available_time_local_common_clock`(量延迟)/ `sample_time_local_common_clock`(跨设备同步依据)/ `sample_time_raw_device_clock`。

### 工作流与仓库约定

- MCAP 先录后离线回放迭代 retargeter;应用层用 `TeleopSession` 不裸用 `DeviceIOSession`
- 改代码前读路径上所有 `AGENTS.md`;动构建前读 `cmake/cmake-structure.md`;结束前过 `SKIP=check-copyright-year pre-commit run --all-files`;源码文件带 SPDX 头;AI 起草 commit 加 `git commit -s`

## 4. SlimeVR 对接要点

- **SolarXR**(consume 侧,采用):WebSocket 端口 21110,FlatBuffers(与 IsaacTeleop 同栈),data-feed 流腰/肘位姿,RPC 控制;MIT/Apache-2.0
- **VMC 双向**(头锚点注入):Port In 接收外部骨骼数据;SlimeVR 骨架需头显位姿做唯一位置基准,喂入后精度与自动比例标定才完整;VMC 为 Unity 左手系 y-up,OpenXR 右手系,需一次性换算
- **tracker 模拟协议**(无硬件测试用):SlimeVR Server 在 UDP 6969 接收固件协议数据,官方示例 [SlimeVR-Sender-Example](https://github.com/SlimeVR/SlimeVR-Sender-Example)(广播握手 `"Hey OVR =D 5"` 后发旋转包);手机 app owoTrack 也可当真 IMU 用
- 硬件:官方 v1.2 成品(20h 续航,仅 2.4GHz Wi-Fi 4)/ DIY ESP32+ICM-45686(约 $80–100 一套)/ Butterfly(2026-10,ESB dongle 直插服务器免 Wi-Fi);本方案需 3 个

## 5. 自研工作量

| 模块 | 内容 | 量级 |
|---|---|---|
| VMC 头锚点桥 | 读 `HeadTracker` → VMC 发给 SlimeVR,含坐标系换算 | ~百行 |
| 接入插件 | SolarXR WebSocket 客户端 → `SchemaPusher`,按四步法(`imu_posture.fbs` + tracker + `ImuPostureSource` + printer) | 3~5 天 |
| PostureRetargeter | 手末端 SE3 主任务,双肘进 nullspace 次级任务,腰姿态映射腰关节;IK 用 Pinocchio | ~1 周 |

## 6. 无硬件模拟测试 pipeline

全链路每一环都可以在没有任何 tracker、甚至没有 Quest 的环境下测通,分四个隔离环,逐环验收后再拼接:

### 环 A:模拟 tracker → SlimeVR → SolarXR(不涉及 IsaacTeleop)

1. 写 `sim_trackers.py`:按 SlimeVR 固件 UDP 协议(端口 6969,照 Sender-Example)伪装 3 个 tracker,发送脚本化四元数——如肘部 0°→90° 正弦摆动、腰部定角前倾,波形参数已知，注意坐标系
2. 写 `sim_head.py`(即 VMC 桥的雏形):向 SlimeVR VMC Port In 发脚本化头位姿(如固定站高 + 缓慢平移)
3. SlimeVR GUI 中完成一次 mounting / 身体比例设置(模拟数据同样适用),确认骨架跟随
4. 写 `solarxr_probe.py`:连 `ws://localhost:21110`,订阅 data-feed,打印腰/肘位姿
5. **验收断言**:probe 读到的肘部摆角与 `sim_trackers.py` 注入波形一致(幅值/相位/轴向),腰前倾角一致——这一步同时验证坐标系换算,是全方案唯一高风险环的落地检验

### 环 B:插件单测(不涉及 SlimeVR)

1. 写 `mock_solarxr_server.py`:一个 WebSocket 服务端,按 SolarXR schema 回放固定的 FlatBuffers data-feed 帧
2. 插件连 mock 服务端,`SchemaPusher` 推流;对端跑 `imu_posture_printer`(照 `pedal_printer.cpp` 模式)
3. **验收断言**:printer 打印值与 mock 注入值逐字段一致,`data` 空包(模拟 SlimeVR 断连)时 tracker 正确置 `Tracked.data = null`

### 环 C:retargeter 离线迭代(不涉及任何实时链路)

1. 环 A+B 拼接跑一遍,MCAP 录制(含模拟头位姿、模拟手柄或录制的真手柄轨迹)
2. 之后所有 PostureRetargeter 开发全走 MCAP 回放,无头显无 tracker
3. **验收断言**:已知输入波形 → IK 输出关节角与解析预期一致(如肘 90° 摆动时机器人肘关节角跟随);`is_valid=false` 帧目标被丢弃而非外推

### 环 D:硬件渐进替换

1. 手机 owoTrack 替换一个模拟 tracker,验证真实 Wi-Fi 路径与延迟
2. 下单 3 个真 tracker 替换全部模拟源
3. Quest 接入,`sim_head.py` 换成读真实 `HeadTracker` 的 VMC 桥,手柄走真实 `ControllersSource`
4. 端到端延迟用 `DeviceDataTimestamp` 的 `available_time - sample_time` 量化

环 A 不通(坐标系对不齐、VMC 锚点不生效)则方案宣告不成立,重新调研,不做降级绕路。

## 7. 风险

| 风险 | 处置 |
|---|---|
| VMC 头锚点输入是较少被走的路径 | 环 A 零成本先验证 |
| VMC/OpenXR 坐标系换算 | 环 A 断言覆盖 |
| 原版 tracker 仅 2.4GHz Wi-Fi 4 | 单独 2.4G AP,或等 Butterfly ESB dongle |
| 长时间大幅扭腰 yaw 漂移 | v1.2 磁力计 + 双击重置,环 D 实测 |

## 8. 来源

- [IsaacTeleop 文档](https://nvidia.github.io/IsaacTeleop/main/index.html):[设备接口](https://nvidia.github.io/IsaacTeleop/main/device/index.html) · [Retargeting 接口](https://nvidia.github.io/IsaacTeleop/main/references/retargeting/index.html)
- SlimeVR:[文档](https://docs.slimevr.dev/) · [Server](https://github.com/SlimeVR/SlimeVR-Server) · [SolarXR-Protocol](https://github.com/SlimeVR/SolarXR-Protocol) · [Sender-Example](https://github.com/SlimeVR/SlimeVR-Sender-Example) · [固件](https://github.com/SlimeVR/SlimeVR-Tracker-ESP) · [DIY 指南](https://docs.slimevr.dev/diy/components-guide.html) · [成品](https://www.crowdsupply.com/slimevr/slimevr-full-body-tracker) · [Butterfly](https://www.crowdsupply.com/slimevr/slimevr-butterfly-trackers)
