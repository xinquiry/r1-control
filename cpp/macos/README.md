# macOS 原生总线后端（实验性）

宇树官方 `libmotor_controller` 只提供闭源的 Linux `.so`（x86_64 / aarch64），因此 `r1_control._native`
原本无法在 macOS 上编译。本目录提供一份**与官方头文件接口相同**的 macOS 实现，`cpp/r1_bus.hpp` 与
`cpp/bindings.cpp` 无需任何修改即可在 Mac 上编译，直接通过 FTDI RS-485 驱动真机。

Linux 上的行为完全不变：`scripts/build_native.sh` 在 Linux 仍然链接官方库。

## 目录

| 路径 | 说明 |
| :--- | :--- |
| `include/` | 与官方 `MotorProtocol.h` / `SerialPort.h` 同名同接口的头文件 |
| `src/MotorProtocol.cpp` | 控制包打包、反馈包解析、CRC32、减速比、错误码文本 |
| `src/SerialPort.cpp` | macOS 串口（6 Mbaud、1 ms 延迟定时器）与 26 字节反馈帧切分 |
| `golden/` | 与官方库的逐字节对拍（需要 Docker） |
| `tools/bus_probe.cpp` | 只发 `mode=0` 停机帧的只读总线诊断工具 |

## 与官方库的一致性

**`MotorProtocol`：对拍逐字节一致。** `golden/run_golden.sh` 在 `linux/arm64` 容器里运行官方
`libmotor_controller.so`，与本实现喂入同一批输入并比较全部输出（61,120 行）：

- 2 万条随机控制包（外加本项目实际发送的增益与位姿）、ID 0–19 的清错包与复位包；
- 2 万条随机反馈包的解析结果（含 CRC 错误、包头错误、长度错误的拒收路径）；
- CRC32、各 ID 减速比、全部错误码与警告码文本。

另外用 30 万组越界与特殊值输入（±Inf、NaN、超大值）对比了官方 aarch64 与 x86 两个版本，
除下面两点外全部一致：

| 情况 | 官方库 | 本实现 |
| :--- | :--- | :--- |
| 速度字段超出 int16（减速比 32 的关节 \|dq\| > 100 rad/s，减速比 16 的关节 \|dq\| > 201 rad/s） | 截断回绕（符号可能翻转） | 饱和到 ±32767 |
| 位置字段超出 int32（\|q\| 约 1.3 万 rad 以上） | aarch64 版饱和；x86 版得到 `INT32_MIN` | 饱和（同 aarch64 版） |

这两种输入在真机上都不会出现（本项目关节速度上限为 1.5 rad/s），选择饱和是为了在任何情况下
都不让指令符号翻转。

**`SerialPort`：独立实现，不是移植。** 只保证头文件接口与线上行为相同（8N1、原始模式、
`0xFC 0xEE` 包头的 26 字节帧），内部实现与官方不同：

- 用 `IOSSIOSPEED` 设置 6,000,000 波特率；
- 用 `IOSSDATALAT = 1` 把 FTDI 延迟定时器设为 1 ms。Apple 的 FTDI 驱动按**毫秒**解释该值，
  默认值会让回包攒到约 30 ms 一批，表现为约 60% 的周期收不到反馈；
- 增加了 `bytesReceived()` / `framesReceived()` 两个诊断计数。

**未实现：** 官方的 `MotorController` 类（本项目不使用它）。因此 SDK 自带的 demo 不能用本目录编译。

## 构建与验证

```bash
./scripts/build_native.sh            # macOS 上自动编译本目录，生成 src/r1_control/_native*.so
./cpp/macos/golden/run_golden.sh     # 可选：与官方库逐字节对拍（需要 Docker）

# 可选：只读总线诊断（只发 mode=0，机械臂不会上电）
c++ -O2 -std=c++17 -Icpp/macos/include cpp/macos/tools/bus_probe.cpp cpp/macos/src/*.cpp \
    -framework IOKit -o build/bus_probe
./build/bus_probe /dev/cu.usbserial-XXXXXXXX
```

实测（Apple Silicon + FT232H，一条 R1-7A 右臂 + Dex1-1）：8 个电机整轮往返 p50 约 3 ms、
p99 约 7 ms，约 99% 的周期收齐全部回包，反馈帧 CRC 错误率约 0.1%（坏帧被丢弃）；
Python 控制环实际约 90 Hz。

## 来源说明

帧结构来自官方公开头文件 `third_party/dex1_1_service/include/unitreeMotor/include/motor_msg_HG.h`；
缩放系数、限幅常数与取整方式通过分析官方库得到，并由上面的对拍验证。官方 SDK 以 BSD-3-Clause 发布。
