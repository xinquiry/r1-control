# R1-7A Multi-Arm & Dex1-1 Control Studio

面向宇树 **R1-7A 7 自由度机械臂 + Dex1-1 夹爪** 的多臂控制库与现代化单臂键鼠 Web 控制台：

- **官方 SDK 子模块 & 零协议复现**：通过 Git Submodule 引入 [unitreerobotics/r1-7a_sdk](https://github.com/unitreerobotics/r1-7a_sdk)（`third_party/r1-7a_sdk`），`pybind11`（`cpp/`）直接链接官方 `libmotor_controller.so` 和左右标定文件，单串口总线同时驱动 7 轴机械臂（ID `0..6`）与 Dex1-1 夹爪（ID `7`）。
- **开源运动学与动力学**：使用 **Pinocchio + Pink（DAQP）** 加载官方左右臂 URDF，采用固定自然基准姿态零空间正则（`PostureTask`）减少 7 轴冗余拐弯抖动，同时提供含 Dex1 负载的 RNEA 重力补偿。
- **工程化 React + TypeScript + i18n 前端**：`web/` 采用 Vite + React + Tailwind CSS + 中英双语（i18next），总览卡片进入单臂专注操作台，键盘游戏式 WASD 操控（预留主从臂/手柄等遥操输入插件扩展）、实时摄像头 MJPEG 流与 3D 运动学视图。

## 目录结构

```text
r1-control/
├── pyproject.toml              # uv 依赖与 `r1` CLI
├── config/arms.yaml            # 多臂 (arm1..arm4)、Dex1 夹爪、Pink IK 与摄像头配置
├── third_party/r1-7a_sdk/      # Git Submodule (宇树官方 C++ SDK)
├── assets/urdf/                # 官方左/右臂 URDF
├── cpp/                        # pybind11 胶水层 (~200 行)
├── scripts/
│   ├── build_native.sh         # ThinkPad 一键初始化子模块并编译 r1_control._native
│   └── build_web.sh            # 构建 web/dist 静态产物
├── src/r1_control/
│   ├── config.py
│   ├── bus/                    # ArmBus 抽象 + NativeBus (pybind11) + MockBus
│   ├── kinematics.py           # Pinocchio + Pink FK / IK / 重力补偿
│   ├── controller.py           # 单臂 100 Hz 控制线程 (含 E-STOP 硬锁存与夹爪)
│   ├── manager.py              # 多臂生命周期管理
│   ├── camera.py               # 按需 V4L2/OpenCV MJPEG 流
│   ├── server/app.py           # FastAPI + WebSocket + 托管 web/dist
│   └── cli.py
├── web/                        # React + TypeScript + Tailwind + i18next 前端
└── tests/                      # 离线单元测试
```

## 快速开始

### 1. 克隆仓库（含官方 SDK 子模块）

```bash
git clone --recursive <repo-url>
cd r1-control
```

### 2. 本机开发与 Mock 调试（macOS / Linux）

```bash
uv sync
./scripts/build_web.sh          # 构建前端到 web/dist
uv run pytest
uv run r1 serve --mock --port 8090
```

如需热更新开发前端，可同时启动 `cd web && npm run dev`（访问 `http://127.0.0.1:5173`，自动代理 `/api` 与 `/ws` 到 `8090`）。

### 3. ThinkPad 实机编译与运行（Linux x86_64）

```bash
uv sync
./scripts/build_native.sh       # 自动使用 third_party/r1-7a_sdk 编译 _native*.so

uv run r1 devices               # 检查串口、标定、URDF 与摄像头
uv run r1 status                # 只读查询各臂姿态、FK 末端位姿与 Dex1 夹爪
uv run r1 serve --host 127.0.0.1 --port 8090
```
