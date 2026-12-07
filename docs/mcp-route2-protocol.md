# R1-7A MCP Protocol Specification — Route 2 (`r1-mcp-route2-v1`)

> **适用范围**：路线 2（纯 VLM Tool Calling / Robot-Use Agent，**严格不含任何 System 1 VLA 工具**），用于真机与仿真 VLM SFT / GRPO 训练及评测的协议对齐。  
> **代码真值源**：`src/r1_control/mcp_server.py`（`profile="route2"` 默认；未来路线 3 消融通过 `--profile route3` 在同一底座上叠加 `get_vla_status` / `run_vla_skill` / `stop_vla_skill`）。

---

## 1. 一键导出精确 JSON Schema（防训练/推理漂移）

负责路线 2 训练/评测的 Agent 无需手抄参数定义，直接执行以下命令即可导出与真机 MCP **100% 逐字节一致**的工具列表、系统指令与安全阈值：

```bash
# OpenAI / vLLM Function-Calling 格式（推荐直接喂给 Qwen4 / Gemma-4 SFT & GRPO）
r1 mcp --dump-schemas --profile route2 --schema-format openai > r1_route2_tools_openai.json

# 原生 MCP Schema 格式
r1 mcp --dump-schemas --profile route2 --schema-format mcp > r1_route2_tools_mcp.json
```

或直接在 Python 中导入：
```python
from r1_control.mcp_server import export_tool_schemas
bundle = export_tool_schemas(profile="route2", schema_format="openai")
```

运行时调用 `list_arms()` 返回值中也会固定携带：
```json
{"protocol_version": "r1-mcp-route2-v1", "mcp_profile": "route2", ...}
```

---

## 2. 坐标系契约（`frame="base"` vs `frame="gripper"`）

两个坐标系均为**右手系（米 / 度），且语义完全一致（`+X` 前、`+Y` 左、`+Z` 上）**：

| `frame` 值 | 几何定义 | 典型用途 |
|---|---|---|
| **`"base"`**（默认） | `base_link` 桌面全局系：`+X` 沿桌面正前方，`+Y` 向左，`+Z` 竖直向上（桌面约 `z=0`，硬地板 `z >= -0.05 m`） | 垂直安全抬升（`dz_m=+0.10`）、大范围水平转移、绝对位姿移动 |
| **`"gripper"`** | 末端夹爪 / 腕部相机局部语义系：`+X` **沿 Dex1-1 指尖正前方指向准星目标**（对应 URDF TCP `-Y`），`+Y` **腕部画面向左**（TCP `-X`），`+Z` **腕部画面向上**（TCP `-Z`） | 近距离 Eye-in-Hand 视觉伺服对准（先调 `dy_m/dz_m` 对中准星，再调 `dx_m > 0` 沿指尖前伸，彻底消除三角函数心算！） |

同时，`get_robot_state` / `capture_camera` / 动作返回值中均附带 `gripper_axes_in_base: {"forward": [...], "left": [...], "up": [...]}`，方便模型随时掌握夹爪在桌面系中的朝向。

---

## 3. 路线 2 完整工具清单（共 18 个）

### A. 发现与状态（2 个）
1. `list_arms()` — 列出机械臂、场景 RGB-D 相机、后端模式（`simulation`/`hardware`）、`protocol_version`、`mcp_profile` 与录制状态。
2. `get_robot_state(arm)` — 获取单臂精简状态（`tcp_xyz_m`、`tcp_rpy_deg`、`gripper_axes_in_base`、`joints_deg`、`safety`、`gripper`、`capabilities`、`recording`）。

### B. 视觉与深度感知（3 个）
3. `capture_camera(arm, overlay_grid=True)` — 抓取腕部 RGB 图（默认叠加 3×3 网格 + `u/v = 0.33, 0.67` 归一化刻度 + 中心十字准星）及位姿/夹爪力矩元数据。
4. `capture_scene_camera(camera="scene", include_depth=True, overlay_grid=True, sample_points=None)` — 抓取第三人称场景 RGB + 深度伪彩图 + 3×3 网格深度（米）；传入归一化 `sample_points=[[u, v], ...]` 可查询指定像素的精确米制深度及相机系 3D 坐标。
5. `capture_multi_view(arm, scene_camera="scene", include_depth=True, overlay_grid=True)` — 单次调用同时返回腕部 RGB + 场景 RGB + 场景深度图 + 机械臂状态。

### C. 运动学与操作原语（8 个 — 均支持内联回图）
> **核心加速机制**：以下带 `observe` 参数的动作工具在 `wait=True` 时默认 `observe="wrist"`，动作到位稳定后**直接在同一条 Tool Response 中返回最新状态 JSON + 腕部图**（可选 `"wrist" | "scene" | "multi_view" | "none"`），彻底省去单独调用 `capture_camera` 的冗余轮次。

6. `check_ik(arm, xyz_m, rpy_deg=None)` — 不动真机，预检 Pinocchio+Pink IK 可达性与误差（mm/deg）。
7. `move_tcp_delta(arm, dx_m=0, dy_m=0, dz_m=0, droll_deg=0, dpitch_deg=0, dyaw_deg=0, frame="base", wait=True, observe="wrist", overlay_grid=True)` — 有界增量移动（单次限 `<= 12 cm`、`<= 30°`、`z >= -0.05 m`）；返回含 `motion` 误差摘要与内联图。
8. `move_tcp_pose(arm, xyz_m, rpy_deg=None, max_step_m=0.25, wait=True, observe="wrist", overlay_grid=True)` — `base_link` 绝对位姿移动（内置 IK 预检，单步硬上限 `0.35 m`）；返回含 `motion` 误差摘要与内联图。
9. `move_tcp_waypoints(arm, waypoints, frame="base", observe="wrist", overlay_grid=True)` — 单轮执行 1–5 段连续增量路径点（先全段预校验安全限位与地板再动真机，遇限位/故障立即中止），末尾返回 1 帧内联图；用于“抬起→平移→下降”类安全过渡，大幅减少 LLM 轮次。
10. `set_gripper(arm, opening, force_scale=None, wait=True, observe="wrist", overlay_grid=True)` — Dex1-1 力控开合（`opening` ∈ `[0, 1]`，`force_scale` ∈ `[0.25, 1.0]`）；返回含 **`grasp_feedback`**（`opening_before/after`、`tau_before/after_nm`、`delta_tau_nm`、`grasping`、`contact_suspected`、`hint`）及内联图，专门解决透明软塑料滴管等柔性物体压缩后 `grasping=false` 误判问题。
11. `list_poses(arm)` — 查看内置（`home`, `last`）及已保存命名点位。
12. `save_pose(arm, name)` — 将当前关节角与夹爪开度保存为命名点位（如 `above_balance`、`drop_zone`）。
13. `go_to_pose(arm, target="home", restore_gripper=False, wait=True, observe="wrist", overlay_grid=True)` — 7 轴同步五次 S 曲线平滑回到命名点位，并可选内联回图。

### D. 会话、录制与急停（5 个）
14. `connect_arm(arm)` — 以安全只读 `IDLE` 模式（零力矩）连接机械臂。
15. `disconnect_arm(arm)` — 粘性阻尼重力渐隐软着陆并断开连接。
16. `start_recording(arm, task, record_video=True)` — 开启 30 Hz LeRobot v2.1 Parquet + MP4 轨迹录制。
17. `stop_recording(discard=False)` — 停止录制并落盘/丢弃。
18. `emergency_stop()` — 全局急停（第 1 次粘性阻尼软制动，第 2 次瞬间断力矩）。

---

## 4. 路线 2 训练与推理对齐建议

- **历史视觉滑窗**：训练与端侧（4090 48G）推理统一保留**最近 3 帧内联图**（更早轮次仅保留文字 `TextContent` 状态 JSON 与思维链），可稳定将每轮增量 Prefill 控制在 ~1,000 token（~150 ms）。
- **精炼思维链目标**：SFT/GRPO 阶段将每轮 `<think>` 控制在 `150–220 tokens`（目标相对准星像素偏差 → 坐标系与步长选择 → 安全检查 → Tool Call JSON），实测可在 4090 48G MoE 上将单步决策压至 `1.1–2.0 s`。
- **与路线 3 消融边界**：`profile="route3"` 会在完全不改动上述 18 个工具签名的前提下，仅追加 `get_vla_status`、`run_vla_skill`、`stop_vla_skill` 3 个工具，保证路线 2 vs 路线 3 的评测严格同构。
