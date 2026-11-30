"""Abstract hardware bus types shared by native C++ and mock backends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class MotorCommand:
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    mode: int = 0  # 0 = stop/brake, 1 = FOC
    timeout: bool = True


@dataclass(slots=True)
class MotorFeedback:
    motor_id: int = 0
    q: float = 0.0
    dq: float = 0.0
    tau: float = 0.0
    mode: int = 0
    timeout: int = 0
    temp_driver: int = 0
    temp_winding: int = 0
    voltage: float = 0.0
    error_code: int = 0
    warning_code: int = 0
    ready: bool = False
    stamp_ns: int = 0

    @property
    def max_temp(self) -> int:
        return max(self.temp_driver, self.temp_winding)


@dataclass(slots=True)
class BusSnapshot:
    arm: tuple[MotorFeedback, ...]
    gripper: MotorFeedback | None
    all_arm_ready: bool
    gripper_ready: bool


class ArmBus(Protocol):
    def open(self) -> bool: ...
    def close(self) -> None: ...
    def is_open(self) -> bool: ...
    def step(
        self,
        arm_cmds: Sequence[MotorCommand],
        gripper_cmd: MotorCommand | None = None,
    ) -> None: ...
    def stop_all(self) -> None: ...
    def clear_faults(self) -> None: ...
    def snapshot(self) -> BusSnapshot: ...
