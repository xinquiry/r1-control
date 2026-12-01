"""Native pybind11 bus backed by Unitree's official libmotor_controller.so."""

from __future__ import annotations

import fcntl
from collections.abc import Sequence
from pathlib import Path

from ..config import ArmConfig
from .base import BusSnapshot, MotorCommand, MotorFeedback


def is_native_available() -> bool:
    try:
        from .. import _native  # noqa: F401
    except ImportError:
        return False
    return True


def _import_native():
    try:
        from .. import _native
    except ImportError as exc:
        raise RuntimeError(
            "Native extension 'r1_control._native' is not built. "
            "On ThinkPad (Linux), run: ./scripts/build_native.sh"
        ) from exc
    return _native


def _to_feedback(st) -> MotorFeedback:
    return MotorFeedback(
        motor_id=int(st.motor_id),
        q=float(st.q),
        dq=float(st.dq),
        tau=float(st.tau),
        mode=int(st.mode),
        timeout=int(st.timeout),
        temp_driver=int(st.temp_driver),
        temp_winding=int(st.temp_winding),
        voltage=float(st.voltage),
        error_code=int(st.error_code),
        warning_code=int(st.warning_code),
        ready=bool(st.ready),
        stamp_ns=int(st.stamp_ns),
    )


class NativeBus:
    """Thread-safe wrapper around r1_control._native.NativeArmBus with port flock."""

    def __init__(self, config: ArmConfig) -> None:
        self.config = config
        self._native = _import_native()
        self._bus = self._native.NativeArmBus()
        self._bus.configure_gripper(
            enabled=config.gripper.enabled,
            motor_id=config.gripper.motor_id,
            gear_ratio=config.gripper.gear_ratio,
        )
        self._lock_file = None

    def open(self) -> bool:
        port_path = Path(self.config.port)
        if not port_path.exists():
            raise FileNotFoundError(f"Serial port not found for {self.config.name}: {port_path}")
        resolved = str(port_path.resolve())
        calib_path = Path(self.config.calibration)
        if not calib_path.exists():
            raise FileNotFoundError(f"Calibration file not found: {calib_path}")

        lock_path = Path(f"/tmp/r1-control-{self.config.name}.lock")
        lock_file = lock_path.open("a+")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RuntimeError(
                f"Arm '{self.config.name}' serial port is already locked by another process ({lock_path})"
            ) from exc

        try:
            ok = self._bus.open(resolved, str(calib_path), int(self.config.baudrate))
            if not ok:
                lock_file.close()
                return False
        except BaseException:
            lock_file.close()
            raise

        self._lock_file = lock_file
        return True

    def close(self) -> None:
        try:
            if self._bus.is_open():
                self._bus.close()
        finally:
            if self._lock_file is not None:
                try:
                    fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                finally:
                    self._lock_file.close()
                    self._lock_file = None

    def is_open(self) -> bool:
        return bool(self._bus.is_open())

    def step(
        self,
        arm_cmds: Sequence[MotorCommand],
        gripper_cmd: MotorCommand | None = None,
    ) -> None:
        if len(arm_cmds) != 7:
            raise ValueError("Expected 7 arm motor commands")
        native_arm = [
            self._native.MotorCmd(c.q, c.dq, c.tau, c.kp, c.kd, c.mode, c.timeout) for c in arm_cmds
        ]
        native_grip = (
            self._native.MotorCmd(
                gripper_cmd.q,
                gripper_cmd.dq,
                gripper_cmd.tau,
                gripper_cmd.kp,
                gripper_cmd.kd,
                gripper_cmd.mode,
                gripper_cmd.timeout,
            )
            if (self.config.gripper.enabled and gripper_cmd is not None)
            else None
        )
        self._bus.step(native_arm, native_grip)

    def stop_all(self) -> None:
        if self._bus.is_open():
            self._bus.stop_all()

    def clear_faults(self) -> None:
        if self._bus.is_open():
            self._bus.clear_faults(self.config.gripper.enabled)

    def snapshot(self) -> BusSnapshot:
        arm_fb = tuple(_to_feedback(st) for st in self._bus.arm_states())
        grip_fb = _to_feedback(self._bus.gripper_state()) if self.config.gripper.enabled else None
        return BusSnapshot(
            arm=arm_fb,
            gripper=grip_fb,
            all_arm_ready=bool(self._bus.all_arm_ready()),
            gripper_ready=bool(self._bus.gripper_ready()) if self.config.gripper.enabled else False,
        )
