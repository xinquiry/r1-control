"""In-memory mock bus for macOS development, CI testing, and UI rehearsal."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence

from ..config import ArmConfig
from .base import BusSnapshot, MotorCommand, MotorFeedback

DEFAULT_READY_Q = (0.0, 0.85, 0.35, 1.35, 0.0, 0.0, 0.0)


class MockBus:
    """First-order kinematic mock for 7 arm joints + optional Dex1 gripper."""

    def __init__(
        self,
        config: ArmConfig,
        initial_q: Sequence[float] | None = None,
        initial_gripper_q: float = 2.6,
    ) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._opened = False
        self._q = list(config.ik.posture_ref_rad if initial_q is None else initial_q)
        self._dq = [0.0] * 7
        self._tau = [0.0] * 7
        self._mode = [0] * 7
        self._grip_q = float(initial_gripper_q)
        self._grip_dq = 0.0
        self._grip_tau = 0.0
        self._grip_mode = 0
        self._last_step_t = time.monotonic()

    def open(self) -> bool:
        with self._lock:
            self._opened = True
            self._last_step_t = time.monotonic()
        return True

    def close(self) -> None:
        with self._lock:
            self._mode = [0] * 7
            self._grip_mode = 0
            self._opened = False

    def is_open(self) -> bool:
        with self._lock:
            return self._opened

    def step(
        self,
        arm_cmds: Sequence[MotorCommand],
        gripper_cmd: MotorCommand | None = None,
    ) -> None:
        if len(arm_cmds) != 7:
            raise ValueError("Expected 7 arm motor commands")
        now = time.monotonic()
        with self._lock:
            if not self._opened:
                return
            dt = max(1e-3, min(0.05, now - self._last_step_t))
            self._last_step_t = now
            for i, cmd in enumerate(arm_cmds):
                self._mode[i] = 1 if cmd.mode else 0
                if cmd.mode == 1 and cmd.kp > 0:
                    alpha = min(1.0, 12.0 * dt)
                    prev = self._q[i]
                    self._q[i] = prev + alpha * (cmd.q - prev)
                    self._dq[i] = (self._q[i] - prev) / dt
                    self._tau[i] = cmd.kp * (cmd.q - self._q[i]) + cmd.tau
                else:
                    self._dq[i] = 0.0
                    self._tau[i] = cmd.tau if cmd.mode == 1 else 0.0

            if self.config.gripper.enabled and gripper_cmd is not None:
                self._grip_mode = 1 if gripper_cmd.mode else 0
                if gripper_cmd.mode == 1 and gripper_cmd.kp > 0:
                    alpha = min(1.0, 12.0 * dt)
                    prev = self._grip_q
                    self._grip_q = prev + alpha * (gripper_cmd.q - prev)
                    self._grip_dq = (self._grip_q - prev) / dt
                    self._grip_tau = gripper_cmd.kp * (gripper_cmd.q - self._grip_q)
                else:
                    self._grip_dq = 0.0
                    self._grip_tau = 0.0

    def stop_all(self) -> None:
        with self._lock:
            self._mode = [0] * 7
            self._dq = [0.0] * 7
            self._tau = [0.0] * 7
            self._grip_mode = 0
            self._grip_dq = 0.0
            self._grip_tau = 0.0

    def clear_faults(self) -> None:
        return None

    def snapshot(self) -> BusSnapshot:
        ts = time.monotonic_ns()
        with self._lock:
            arm_fb = tuple(
                MotorFeedback(
                    motor_id=i,
                    q=self._q[i],
                    dq=self._dq[i],
                    tau=self._tau[i],
                    mode=self._mode[i],
                    temp_driver=28,
                    temp_winding=26,
                    voltage=24.0,
                    ready=self._opened,
                    stamp_ns=ts,
                )
                for i in range(7)
            )
            grip_fb = (
                MotorFeedback(
                    motor_id=self.config.gripper.motor_id,
                    q=self._grip_q,
                    dq=self._grip_dq,
                    tau=self._grip_tau,
                    mode=self._grip_mode,
                    temp_driver=27,
                    temp_winding=25,
                    voltage=24.0,
                    ready=self._opened,
                    stamp_ns=ts,
                )
                if self.config.gripper.enabled
                else None
            )
            return BusSnapshot(
                arm=arm_fb,
                gripper=grip_fb,
                all_arm_ready=self._opened,
                gripper_ready=self._opened if self.config.gripper.enabled else False,
            )
