"""Multi-arm, gripper, and camera configuration loader."""

from __future__ import annotations

import glob
import os
import re
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class GripperConfig(BaseModel):
    enabled: bool = True
    motor_id: int = 7
    gear_ratio: float = 25.0
    closed_rad: float = 0.10
    open_rad: float = 5.10
    kp: float = 5.0
    kd: float = 0.05
    max_speed_rad_s: float = 2.5
    max_tracking_error_rad: float = 0.8
    max_squeeze_rad: float = 0.35
    max_torque_nm: float = 1.8
    force_scale: float = 0.7
    max_temperature_c: int = 58


class PayloadConfig(BaseModel):
    mass_kg: float = 0.365
    com_link7_m: tuple[float, float, float] = (0.0, -0.106, 0.0)


class IKConfig(BaseModel):
    posture_ref_rad: list[float] = Field(
        default_factory=lambda: [0.0, 1.05, 0.35, 1.35, 0.0, 0.0, 0.0]
    )
    position_cost: float = 1.0
    orientation_cost: float = 0.15
    posture_cost: float = 0.003
    damping: float = 0.01

    @field_validator("posture_ref_rad")
    @classmethod
    def _check_posture_len7(cls, v: list[float]) -> list[float]:
        if len(v) != 7:
            raise ValueError("posture_ref_rad must have 7 values")
        return v


class ArmConfig(BaseModel):
    name: str
    side: Literal["left", "right"]
    enabled: bool = True
    port: str
    calibration: Path
    urdf: Path
    camera: str | None = None

    baudrate: int = 6000000
    rate_hz: float = 100.0
    arm_kp: list[float] = Field(default_factory=lambda: [60.0, 60.0, 60.0, 60.0, 40.0, 40.0, 30.0])
    arm_kd: list[float] = Field(default_factory=lambda: [1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 0.8])
    guide_kd: list[float] = Field(
        default_factory=lambda: [0.35, 0.35, 0.30, 0.30, 0.20, 0.20, 0.15]
    )
    settle_kd: list[float] = Field(default_factory=lambda: [3.0, 3.5, 2.5, 3.0, 1.5, 1.0, 0.8])
    settle_kp_ramp_s: float = 0.4
    settle_gravity_fade_s: float = 2.8
    settle_vel_threshold_rad_s: float = 0.04
    settle_hold_s: float = 0.5
    settle_timeout_s: float = 6.0
    soft_start_s: float = 0.5
    max_joint_speed_rad_s: float = 1.5
    max_tracking_error_rad: float = 0.6
    max_temperature_c: int = 65
    feedback_timeout_s: float = 0.5
    joint_limit_margin_deg: float = 1.0
    workspace_min_z_m: float = -0.05
    gravity_comp_enabled: bool = True
    gravity_comp_scale: float = 1.0
    home_q_rad: list[float] = Field(default_factory=lambda: [0.0, 0.02, 0.0, 0.02, 0.0, -0.45, 0.0])
    ik: IKConfig = Field(default_factory=IKConfig)
    base_yaw_deg: float = 90.0
    operator_yaw_deg: float = 0.0
    gripper: GripperConfig = Field(default_factory=GripperConfig)
    payload: PayloadConfig = Field(default_factory=PayloadConfig)
    tcp_offset_xyz_m: tuple[float, float, float] = (0.0, -0.12, 0.0)
    tcp_offset_rpy_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @field_validator("arm_kp", "arm_kd", "guide_kd", "settle_kd", "home_q_rad")
    @classmethod
    def _check_len7(cls, v: list[float]) -> list[float]:
        if len(v) != 7:
            raise ValueError(
                "arm_kp / arm_kd / guide_kd / settle_kd / home_q_rad must have 7 values"
            )
        return v


class SceneCameraConfig(BaseModel):
    name: str
    label: str = ""
    device: str
    depth_device: str | None = None
    width: int = 640
    height: int = 480
    fps: int = 30
    depth_scale_m: float = 0.001
    min_depth_m: float = 0.15
    max_depth_m: float = 2.50
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None


class SystemConfig(BaseModel):
    sdk_dir: Path = Path("/home/xy/arm/r1-7a_upstream")
    poses_file: Path = Path("results/poses.json")
    recordings_dir: Path = Path("results/recordings")
    arms: dict[str, ArmConfig]
    scene_cameras: dict[str, SceneCameraConfig] = Field(default_factory=dict)

    def get_arm(self, name: str) -> ArmConfig:
        if name not in self.arms:
            raise KeyError(f"Unknown arm '{name}'. Available: {sorted(self.arms)}")
        return self.arms[name]


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_path(value: str | Path, root: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


_FTDI_BY_ID = re.compile(r"usb-FTDI_.*_(?P<serial>[A-Za-z0-9]+)-if(?P<iface>\d+)-port\d+$")


def resolve_serial_port(port: str) -> str:
    """Map Linux /dev/serial/by-id FTDI paths to macOS /dev/cu.usbserial-<SERIAL>.

    The config is written for the Linux host; on macOS the same adapter shows up as
    /dev/cu.usbserial-<FTDI serial> (cu.*, never tty.*, which blocks on carrier detect).
    Existing paths and non-FTDI names are returned unchanged.
    """
    if sys.platform != "darwin" or Path(port).exists():
        return port
    m = _FTDI_BY_ID.search(port)
    if not m:
        return port
    serial = m.group("serial")
    exact = f"/dev/cu.usbserial-{serial}"
    if Path(exact).exists():
        return exact
    candidates = sorted(glob.glob(f"/dev/cu.usbserial-{serial}*"))
    iface = int(m.group("iface"))
    if iface < len(candidates):
        return candidates[iface]
    return exact


def load_config(path: str | Path | None = None) -> SystemConfig:
    root = repo_root()
    cfg_path = Path(path or os.environ.get("R1_CONFIG", root / "config" / "arms.yaml"))
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {}) or {}
    sdk_dir = _resolve_path(
        os.environ.get("R1_SDK_DIR", raw.get("sdk_dir", "third_party/r1-7a_sdk")),
        root,
    )
    poses_file = _resolve_path(raw.get("poses_file", "results/poses.json"), root)
    recordings_dir = _resolve_path(raw.get("recordings_dir", "results/recordings"), root)

    arms: dict[str, ArmConfig] = {}
    for name, item in (raw.get("arms") or {}).items():
        merged = _deep_merge(defaults, item or {})
        merged["name"] = name
        merged["port"] = resolve_serial_port(str(merged["port"]))
        merged["urdf"] = _resolve_path(merged["urdf"], root)
        merged["calibration"] = _resolve_path(merged["calibration"], root)
        arms[name] = ArmConfig.model_validate(merged)

    scene_cameras: dict[str, SceneCameraConfig] = {}
    for name, item in (raw.get("scene_cameras") or {}).items():
        merged = dict(item or {})
        merged["name"] = name
        scene_cameras[name] = SceneCameraConfig.model_validate(merged)

    return SystemConfig(
        sdk_dir=sdk_dir,
        poses_file=poses_file,
        recordings_dir=recordings_dir,
        arms=arms,
        scene_cameras=scene_cameras,
    )
