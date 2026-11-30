# R1-7A Multi-Arm & Dex1-1 Control

面向宇树 **R1-7A 7 自由度机械臂 + Dex1-1 夹爪** 的多臂控制库与本地键鼠 Web 控制台：

- **底层零协议复现**：通过 `pybind11`（`cpp/`）直接链接宇树官方 `r1-7a_sdk` 的 `libmotor_controller.so`（`SerialPort` + `MotorProtocol`）与官方左右标定文件，单串口同时驱动 7 轴机械臂（ID `0..6`）与同总线 Dex1-1 夹爪（ID `7`）。
- **开源运动学与动力学**：使用 **Pinocchio + Pink（DAQP）** 加载官方左右臂 URDF，提供 FK、带关节限位与零空间姿态正则的实时微分/绝对 IK，以及 RNEA 重力补偿。
- **多臂抽象 & 本地键鼠服务**：每台机械臂独立运行 100 Hz 控制线程，支持 `IDLE / HOLD / JOINT / CARTESIAN / GUIDE` 模式与 Dex1 夹爪控制；提供 FastAPI + WebSocket 本地网页服务（键盘 `WASD/QE` + `IJKLUO`、鼠标死人开关拖拽板、3D 姿态实时视图、绝对位姿 IK 预览与全局急停）。

## 目录结构

```text
r1-control/
├── pyproject.toml              # uv 依赖与 CLI 入口
├── config/arms.yaml            # 多臂 (arm1..arm4)、Dex1 夹爪与摄像头配置
├── assets/urdf/                # 官方左/右臂 URDF
├── cpp/                        # pybind11 胶水层 (链接官方 libmotor_controller.so)
├── scripts/build_native.sh     # ThinkPad 一键编译 r1_control._native
├── src/r1_control/
│   ├── config.py               # 配置加载
│   ├── bus/                    # ArmBus 抽象 + NativeBus (pybind11) + MockBus
│   ├── kinematics.py           # Pinocchio + Pink FK / IK / 重力补偿
│   ├── controller.py           # 单臂 100 Hz 控制线程 (含夹爪)
│   ├── manager.py              # 多臂管理与全局急停
│   ├── server/                 # FastAPI + WebSocket + 键鼠控制前端
│   └── cli.py                  # `r1` CLI
└── tests/                      # 离线单元测试
```

## 快速开始（uv）

### 1. 本机开发与仿真调试（macOS / Linux）

```bash
uv sync
uv run pytest
uv run r1 serve --mock --port 8080
```

打开 `http://127.0.0.1:8080` 即可用 Mock 机械臂体验完整的键鼠控制、Pinocchio+Pink 实时 IK 和 Dex1 夹爪控制。

### 2. ThinkPad 实机编译与运行（Linux x86_64）

```bash
uv sync
./scripts/build_native.sh /home/xy/arm/r1-7a_upstream

# 检查端口、标定、URDF 与摄像头
uv run r1 devices

# 只读查询各已启用机械臂当前姿态、FK 末端坐标与 Dex1 夹爪状态（发送 mode=0 停止帧）
uv run r1 status

# 启动本地键鼠控制服务（浏览器访问 http://<thinkpad-ip>:8080）
uv run r1 serve --host 0.0.0.0 --port 8080
```
