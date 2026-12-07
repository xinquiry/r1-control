# R1-7A Multi-Arm & Dex1-1 Control Studio

面向宇树 **R1-7A 7 自由度机械臂 + Dex1-1 夹爪 + 腕部摄像头** 的多臂控制平台，集成了官方 C++ SDK 绑定、Pinocchio/Pink 实时逆解、现代化可拖拽 Web 控制台、键鼠与手柄遥操、LeRobot v2.1 轨迹录放以及面向 VLM 的标准 MCP Server。

> 📘 **完整操作手册（含安全规范、按键对照、录制回放与 VLM MCP 接入）**：请直接阅读 **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**。

---

## 核心特性

- **官方 SDK 子模块 & 零协议复现**：通过 Git Submodule 引入 [unitreerobotics/r1-7a_sdk](https://github.com/unitreerobotics/r1-7a_sdk) 与 [unitreerobotics/dex1_1_service](https://github.com/unitreerobotics/dex1_1_service)，`pybind11`（`cpp/`）直接链接官方 `libmotor_controller.so`，单条 FTDI RS-485 串口同时驱动 7 轴臂（`ID 0..6`）与 Dex1-1 夹爪（`ID 7`）。
- **Pinocchio + Pink（DAQP）运动学与安全控制**：
  - 100 Hz 实时控制环，软限位内置于 Pink QP、双向位置/姿态限距防死锁、基座防自碰与桌面 `Z` 保护；
  - 支持逻辑世界外参 `base_yaw_deg`（默认 `90°`，`J1=0` 自支撑初始位正对红轴 `+X`）与含 Dex1 负载的 RNEA 重力补偿；
  - **防摔安全**：断连阻尼缓降（`SETTLING`）与两段式安全急停（第 1 次被动粘滞制动缓降，第 2 次硬切 `mode=0`）；
  - **故障黑匣子**：进入 `FAULT` 时自动把故障前 3 s、后 0.5 s 的全总线数据写入 `results/fault_logs/*.csv`，便于事后定位堵转、欠压等原因；
  - **Dex1-1 夹爪护栏**：柔顺压紧余量 + 力矩上限钳位 + 三档力度 + 物体夹持检测（`grasping`）+ 独立过温/报错隔离 + 中点对齐 `2π` 跨圈修正。
- **现代化 Web 控制台（React + TypeScript + Three.js + Tailwind）**：
  - Web 内热切换 **仿真 / 真机** 模式、浅色 / 深色主题、中英双语、全卡片自由拖拽拉伸与布局复位；
  - 实时 **3D URDF + 动态 Dex1 夹爪** 渲染（带标注 RGB 坐标轴）+ 真实腕部摄像头 MJPEG 流 / 仿真腕部虚拟相机；
  - 支持 **键盘（WASD/IJKLUO）** 与 **游戏手柄**（ThinkPad Linux `/dev/input/js*` 内核语义自动识别 + 浏览器 Web Gamepad API）；
  - **位姿记忆**（自支撑初始位、断连自动保存上次位姿、自定义命名位姿，7 轴同步 S 曲线平滑恢复）。
- **LeRobot v2.1 轨迹录放与 VLM MCP Server**：
  - 30 Hz 连续轨迹 + 腕部 H.264 MP4 同步录制（标准 LeRobot Parquet 布局），支持 S 曲线平滑入场、倍速与循环回放；
  - 内置标准 MCP Server（`r1 mcp`），桥接实时控制服务暴露 14 个带安全护栏的 VLM 工具，并支持将 VLM 自主执行过程直接录制为 VLA 训练数据。

---

## 目录结构

```text
r1-control/
├── pyproject.toml                 # uv 依赖与 `r1` CLI (devices / status / serve / mcp / build-native)
├── config/arms.yaml               # 多臂 (arm1..arm4)、Dex1 夹爪、外参、缓降与 IK 配置
├── docs/USER_GUIDE.md             # 完整中文使用与安全操作手册
├── third_party/
│   ├── r1-7a_sdk/                 # Git Submodule (宇树官方 R1-7A C++ SDK & 标定/模型)
│   └── dex1_1_service/            # Git Submodule (宇树官方 Dex1-1 夹爪服务 & STL 网格)
├── assets/urdf/                   # 官方左/右臂 URDF
├── cpp/                           # pybind11 原生总线封装（cpp/macos/ 为 macOS 原生后端）
├── src/r1_control/
│   ├── config.py                  # Pydantic 配置加载
│   ├── bus/                       # ArmBus 抽象 + NativeBus (pybind11) + MockBus
│   ├── kinematics.py              # Pinocchio + Pink FK / IK / base_yaw 外参 / 重力补偿
│   ├── controller.py              # 单臂 100 Hz 控制线程 (S 曲线、阻尼缓降、夹爪保护)
│   ├── manager.py                 # 多臂生命周期与运行时仿真/真机切换
│   ├── poses.py                   # 位姿持久化存储 (results/poses.json)
│   ├── recording/                 # LeRobot v2.1 Parquet + MP4 存储、录制与安全回放
│   ├── gamepad.py                 # ThinkPad Linux /dev/input/js* 自动识别与内核映射
│   ├── camera.py                  # 按需 V4L2/OpenCV MJPEG 流与帧缓存
│   ├── mcp_server.py              # 面向 VLM 的标准 MCP Server (HTTP 桥接)
│   ├── server/app.py              # FastAPI + WebSocket + 托管 web/dist
│   └── cli.py
├── web/                           # React + TypeScript + Three.js + Tailwind + i18next 前端
└── tests/                         # 18 项离线单元与端到端测试
```

---

## 快速开始

```bash
# 1. 克隆仓库（含官方子模块）
git clone --recursive <repo-url>
cd r1-control

# 2. 安装 Python 依赖并运行测试
uv sync
uv run pytest

# 3. 本机离线仿真预览（macOS / Linux）
./scripts/build_web.sh
uv run r1 serve --mock --host 127.0.0.1 --port 8090

# 4. ThinkPad 真机编译与启动（Linux x86_64）
./scripts/build_native.sh
uv run r1 devices
uv run r1 serve --host 0.0.0.0 --port 8090

# 5. 启动面向 VLM 的 MCP Server（桥接运行中的 r1 serve）
uv run r1 mcp --server-url http://127.0.0.1:8090

# 6. （实验性）Mac 直连真机：同一条命令在 macOS 上编译原生后端，详见 cpp/macos/README.md
./scripts/build_native.sh
./scripts/serve_macos.sh          # 用 caffeinate 包装 r1 serve，防止 Mac 休眠
```
