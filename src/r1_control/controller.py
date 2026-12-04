"""Per-arm 100 Hz real-time controller supporting arm + Dex1 gripper + Pink IK."""

from __future__ import annotations

import csv
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pinocchio as pin

from .bus import ArmBus, BusSnapshot, MockBus, MotorCommand, NativeBus
from .config import ArmConfig, repo_root
from .kinematics import ArmKinematics, FKResult


class ControlMode(StrEnum):
    DISCONNECTED = "disconnected"
    IDLE = "idle"  # mode=0 stop/free
    HOLD = "hold"  # FOC hold at current anchor
    JOINT = "joint"  # smooth joint-space target tracking
    CARTESIAN = "cartesian"  # Pinocchio+Pink real-time Cartesian target / jog
    GUIDE = "guide"  # zero-kp gravity-compensated hand guidance
    SETTLING = "settling"  # viscous-damped gravity-fade soft-landing before idle/disconnect
    FAULT = "fault"  # stopped after hardware/safety fault


_ACTIVE_FOC_MODES = (
    ControlMode.HOLD,
    ControlMode.JOINT,
    ControlMode.CARTESIAN,
    ControlMode.GUIDE,
)


@dataclass(slots=True)
class _JointTrajectory:
    """Time-synchronized quintic S-curve trajectory across all 7 joints."""

    q_start: np.ndarray
    q_goal: np.ndarray
    duration_s: float
    elapsed_s: float = 0.0
    settle_after: bool = False
    disconnect_after: bool = False

    def sample(self) -> np.ndarray:
        if self.duration_s <= 1e-6:
            return self.q_goal.copy()
        u = min(1.0, max(0.0, self.elapsed_s / self.duration_s))
        s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        return self.q_start + s * (self.q_goal - self.q_start)


class ArmController:
    """Owns one arm's bus, Pinocchio+Pink kinematics, and 100 Hz real-time thread."""

    def __init__(
        self,
        config: ArmConfig,
        *,
        mock: bool = False,
        bus_factory: Callable[[ArmConfig], ArmBus] | None = None,
    ) -> None:
        self.config = config
        self.mock = mock
        self._bus_factory = bus_factory or (MockBus if mock else NativeBus)
        self.kin = ArmKinematics.from_config(config)

        self._lock = threading.RLock()
        self._bus: ArmBus | None = None
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

        self._mode = ControlMode.DISCONNECTED
        self._fault_reason: str | None = None
        self._snapshot: BusSnapshot | None = None
        self._fk: FKResult | None = None
        self._home_q: np.ndarray = self.kin.clamp_q(config.home_q_rad, margin=1e-3)
        self._default_fk: FKResult = self.kin.fk(self._home_q)

        # Arm command state (radians, URDF frame)
        self._q_cmd = np.zeros(7, dtype=float)
        self._q_goal = np.zeros(7, dtype=float)
        self._joint_traj: _JointTrajectory | None = None
        self._kp_ramp_elapsed = float(config.soft_start_s)
        self._cart_pos = np.zeros(3, dtype=float)
        self._cart_rot = np.eye(3, dtype=float)
        self._cart_vel = np.zeros(6, dtype=float)  # [vx, vy, vz, wx, wy, wz]
        self._cart_vel_stamp = 0.0
        self._cart_vel_timeout_s = 0.35
        self._vel_teleop_active = False
        self._was_translating = False
        self._was_rotating = False

        # Viscous-damped soft-landing state
        self._settle_elapsed = 0.0
        self._settle_still_elapsed = 0.0
        self._settle_start_kp_scale = 1.0
        self._settle_passive_only = False
        self._disconnect_after_settle = False
        self._settle_done_evt = threading.Event()
        self._settle_done_evt.set()

        # Gripper command state (motor-frame output radians + 2*pi power-on wrap offset)
        self._gripper_detected = False
        self._gripper_active = False
        self._gripper_wrap_offset = 0.0
        self._gripper_q_cmd = config.gripper.open_rad
        self._gripper_q_goal = config.gripper.open_rad
        self._gripper_force_scale = float(np.clip(config.gripper.force_scale, 0.25, 1.0))
        self._gripper_grasping = False
        self._gripper_torque_limited = False
        self._gripper_stall_s = 0.0
        self._gripper_fault: str | None = None

        # Runtime adjustable tuning & live safety flags
        self._speed_scale = 0.5  # scales max_joint_speed_rad_s in (0.05 .. 1.0)
        self._gravity_enabled = config.gravity_comp_enabled
        self._gravity_scale = config.gravity_comp_scale
        self._operator_yaw_deg = config.operator_yaw_deg
        self._min_sv = 1.0
        self._workspace_clamped = False
        self._floor_clamped = False

        # Fault flight recorder: the last ~3 s of raw bus feedback at the control rate, written to
        # results/fault_logs/ 0.5 s after any fault so the moments after it are captured too.
        self._flight = deque(maxlen=max(50, int(3.0 * max(10.0, float(config.rate_hz)))))
        self._flight_dump_at: float | None = None
        self._flight_dump_reason = ""
        self.fault_log_dir: Path = repo_root() / "results" / "fault_logs"
        self.fault_log_keep = 50  # newest logs kept per arm

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def mode(self) -> ControlMode:
        with self._lock:
            return self._mode

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._bus is not None and self._bus.is_open()

    def connect(self, timeout_s: float = 2.0) -> dict:
        with self._lock:
            if self._bus is not None and self._bus.is_open():
                return self.state_dict()

        bus = self._bus_factory(self.config)
        if not bus.open():
            raise RuntimeError(f"Failed to open bus for {self.name} ({self.config.port})")

        # Poll mode=0 stop frames until all 7 arm motors report fresh state.
        zero_arm = [MotorCommand(mode=0) for _ in range(7)]
        zero_grip = MotorCommand(mode=0) if self.config.gripper.enabled else None
        deadline = time.monotonic() + timeout_s
        snap = bus.snapshot()
        while time.monotonic() < deadline:
            bus.step(zero_arm, zero_grip)
            time.sleep(0.015)
            snap = bus.snapshot()
            if snap.all_arm_ready:
                # Give gripper one extra cycle if enabled
                if not self.config.gripper.enabled or snap.gripper_ready:
                    break
        if not snap.all_arm_ready:
            bus.close()
            missing = [f"J{i + 1}" for i, fb in enumerate(snap.arm) if not fb.ready]
            raise TimeoutError(
                f"{self.name}: timed out waiting for arm feedback (missing {missing})"
            )

        q0 = np.array([fb.q for fb in snap.arm], dtype=float)
        fk0 = self.kin.fk(q0)

        with self._lock:
            self._bus = bus
            self._snapshot = snap
            self._fk = fk0
            self._q_cmd = q0.copy()
            self._q_goal = q0.copy()
            self._joint_traj = None
            self._kp_ramp_elapsed = 0.0
            self._cart_pos = fk0.position.copy()
            self._cart_rot = fk0.rotation.copy()
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._settle_elapsed = 0.0
            self._settle_still_elapsed = 0.0
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._gripper_detected = bool(snap.gripper_ready)
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            self._gripper_fault = None
            self._gripper_wrap_offset = 0.0
            if snap.gripper is not None and snap.gripper_ready:
                gq = float(snap.gripper.q)
                # M4010 single-turn 2*pi power-on wrap: center on the stroke midpoint so any
                # physical opening in [closed_rad .. open_rad] at any integer 2*pi turn maps
                # uniquely to its true logical angle (handles both open ~ -1.2 rad and closed ~ -6.3 rad).
                mid = 0.5 * (self.config.gripper.closed_rad + self.config.gripper.open_rad)
                turns = round((gq - mid) / (2.0 * math.pi))
                self._gripper_wrap_offset = turns * 2.0 * math.pi
                self._gripper_q_cmd = gq
                self._gripper_q_goal = gq
            self._mode = ControlMode.IDLE
            self._fault_reason = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._control_loop, name=f"r1-ctrl-{self.name}", daemon=True
            )
            self._thread.start()
            return self.state_dict()

    def current_pose_snapshot(self) -> dict | None:
        """Return measured joints, TCP position, gripper opening, and active-FOC flag."""
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.all_arm_ready:
                return None
            q_rad = [float(fb.q) for fb in snap.arm]
            fk = self._fk or self.kin.fk(q_rad)
            opening: float | None = None
            if snap.gripper is not None and snap.gripper.ready:
                gcfg = self.config.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = snap.gripper.q - self._gripper_wrap_offset
                opening = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
            return {
                "q_rad": q_rad,
                "tcp_xyz_m": [float(v) for v in fk.position],
                "gripper_opening": opening,
                "is_active_foc": self._mode in _ACTIVE_FOC_MODES,
            }

    def current_recording_sample(self) -> dict | None:
        """Return a single lightweight observation + action sample for trajectory recording."""
        with self._lock:
            snap = self._snapshot
            if snap is None or not snap.all_arm_ready:
                return None
            q_rad = [float(fb.q) for fb in snap.arm]
            dq_rad_s = [float(fb.dq) for fb in snap.arm]
            tau_nm = [float(fb.tau) for fb in snap.arm]
            q_cmd_rad = [float(v) for v in self._q_cmd]
            fk = self._fk or self.kin.fk(q_rad)
            tcp_pose = [float(v) for v in fk.position] + [float(v) for v in fk.rpy]

            g_open = 1.0
            g_goal = 1.0
            g_tau = 0.0
            if snap.gripper is not None and snap.gripper.ready:
                gcfg = self.config.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = snap.gripper.q - self._gripper_wrap_offset
                logical_goal = self._gripper_q_goal - self._gripper_wrap_offset
                g_open = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
                g_goal = float(np.clip((logical_goal - gcfg.closed_rad) / span, 0.0, 1.0))
                g_tau = float(snap.gripper.tau)

            return {
                "mode": self._mode.value,
                "observation.state": q_rad + [g_open],
                "observation.velocity": dq_rad_s,
                "observation.effort": tau_nm + [g_tau],
                "observation.tcp_pose": tcp_pose,
                "action": q_cmd_rad + [g_goal],
            }

    def _begin_settling_locked(
        self, *, disconnect_after: bool = False, passive_only: bool = False
    ) -> bool:
        """Transition an active FOC arm into viscous-damped soft-landing."""
        if self._mode == ControlMode.SETTLING:
            if disconnect_after:
                self._disconnect_after_settle = True
            if passive_only:
                self._settle_passive_only = True
                self._settle_start_kp_scale = 0.0
            return True
        if self._mode not in _ACTIVE_FOC_MODES:
            return False
        prev_mode = self._mode
        self._joint_traj = None
        self._cart_vel[:] = 0.0
        self._vel_teleop_active = False
        self._was_translating = False
        self._was_rotating = False
        self._gripper_active = False
        self._settle_passive_only = bool(passive_only)
        if passive_only or prev_mode == ControlMode.GUIDE:
            self._settle_start_kp_scale = 0.0
        else:
            self._settle_start_kp_scale = min(
                1.0, self._kp_ramp_elapsed / max(1e-3, float(self.config.soft_start_s))
            )
        self._settle_elapsed = 0.0
        self._settle_still_elapsed = 0.0
        self._disconnect_after_settle = disconnect_after
        self._settle_done_evt.clear()
        self._mode = ControlMode.SETTLING
        return True

    def disconnect(self, *, graceful: bool = True) -> None:
        wait_settle = False
        with self._lock:
            if (
                graceful
                and self._bus is not None
                and self._bus.is_open()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                wait_settle = self._begin_settling_locked(disconnect_after=False)

        if wait_settle:
            timeout = max(1.0, float(self.config.settle_timeout_s) + 1.5)
            self._settle_done_evt.wait(timeout=timeout)

        self._stop_evt.set()
        thread = None
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._close_bus_locked()

    def _close_bus_locked(self) -> None:
        with self._lock:
            if self._bus is not None:
                try:
                    self._bus.stop_all()
                finally:
                    self._bus.close()
                    self._bus = None
            self._mode = ControlMode.DISCONNECTED
            self._joint_traj = None
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._gripper_active = False

    def set_mode(self, mode: ControlMode | str) -> dict:
        target_mode = ControlMode(mode)
        if target_mode in (ControlMode.DISCONNECTED, ControlMode.FAULT):
            raise ValueError(f"Cannot manually switch to '{target_mode.value}'")
        with self._lock:
            self._require_connected_locked()
            if target_mode == ControlMode.SETTLING:
                if not self._begin_settling_locked(disconnect_after=False):
                    self._mode = ControlMode.IDLE
                return self.state_dict()
            if target_mode == ControlMode.IDLE:
                self._mode = ControlMode.IDLE
                self._joint_traj = None
                self._cart_vel[:] = 0.0
                self._vel_teleop_active = False
                self._was_translating = False
                self._was_rotating = False
                self._disconnect_after_settle = False
                self._settle_done_evt.set()
                self._fault_reason = None
                return self.state_dict()

            if self._snapshot is None:
                raise RuntimeError(f"{self.name}: no feedback snapshot available")

            # Always anchor to the live measured pose on any FOC mode entry so there is zero jump.
            prev_mode = self._mode
            q_now = np.array([fb.q for fb in self._snapshot.arm], dtype=float)
            fk_now = self.kin.fk(q_now)
            self._q_cmd = q_now.copy()
            self._q_goal = q_now.copy()
            self._joint_traj = None
            self._cart_pos = fk_now.position.copy()
            self._cart_rot = fk_now.rotation.copy()
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._fault_reason = None
            if prev_mode not in (ControlMode.HOLD, ControlMode.JOINT, ControlMode.CARTESIAN):
                self._kp_ramp_elapsed = 0.0
            self._mode = target_mode
            return self.state_dict()

    def move_to_joint_pose(
        self,
        q_rad: Sequence[float],
        *,
        gripper_opening: float | None = None,
        settle_after: bool = False,
        disconnect_after: bool = False,
    ) -> dict:
        """Smoothly move all 7 joints synchronously (S-curve + kp soft-start) to `q_rad`."""
        if len(q_rad) != 7:
            raise ValueError("Expected 7 joint angles in radians")
        with self._lock:
            self._require_connected_locked()
            if self._snapshot is None:
                raise RuntimeError(f"{self.name}: no feedback snapshot available")
            prev_mode = self._mode
            q_now = np.array([fb.q for fb in self._snapshot.arm], dtype=float)
            q_start = (
                q_now.copy()
                if prev_mode not in (ControlMode.HOLD, ControlMode.JOINT, ControlMode.CARTESIAN)
                else self._q_cmd.copy()
            )
            q_goal = self.kin.clamp_q(q_rad, margin=1e-3)
            max_delta = float(np.max(np.abs(q_goal - q_start)))
            # Quintic S-curve peak speed factor is 1.875; keep peak within configured speed ceiling.
            v_peak = max(0.15, float(self.config.max_joint_speed_rad_s) * self._speed_scale * 0.8)
            duration_s = max(0.4, 1.875 * max_delta / v_peak) if max_delta > 1e-3 else 0.2

            self._q_cmd = q_start.copy()
            self._q_goal = q_goal.copy()
            self._joint_traj = _JointTrajectory(
                q_start=q_start,
                q_goal=q_goal,
                duration_s=duration_s,
                elapsed_s=0.0,
                settle_after=bool(settle_after or disconnect_after),
                disconnect_after=bool(disconnect_after),
            )
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._disconnect_after_settle = False
            self._settle_done_evt.set()
            self._fault_reason = None
            if prev_mode not in (ControlMode.HOLD, ControlMode.JOINT, ControlMode.CARTESIAN):
                self._kp_ramp_elapsed = 0.0
            self._mode = ControlMode.JOINT

        if gripper_opening is not None and self.config.gripper.enabled and self._gripper_detected:
            self.set_gripper_opening(gripper_opening)
        return self.state_dict()

    def go_home(self, *, settle_and_disconnect: bool = False) -> dict:
        """Smoothly move in joint space back to the self-supported home posture."""
        return self.move_to_joint_pose(
            self._home_q,
            settle_after=settle_and_disconnect,
            disconnect_after=settle_and_disconnect,
        )

    def estop(self, reason: str = "Emergency stop requested", *, hard: bool = False) -> dict:
        """Stop all motion immediately.

        1st press while in an active FOC mode applies pure passive viscous braking
        (`kp=0, tau=0, kd=settle_kd`) so a lifted QDD arm lowers gently instead of
        slamming onto the table, then cuts `mode=0` once stationary.
        A 2nd press while settling (or `hard=True`) cuts `mode=0` instantaneously.
        """
        with self._lock:
            self._joint_traj = None
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            if self._bus is not None and self._bus.is_open():
                self._fault_reason = reason
                if (
                    not hard
                    and self._mode in _ACTIVE_FOC_MODES
                    and self._thread is not None
                    and self._thread.is_alive()
                ):
                    self._begin_settling_locked(disconnect_after=False, passive_only=True)
                else:
                    self._disconnect_after_settle = False
                    self._settle_passive_only = False
                    self._settle_done_evt.set()
                    self._mode = ControlMode.IDLE
                    self._bus.stop_all()
            return self.state_dict()

    def clear_faults(self) -> dict:
        with self._lock:
            self._require_connected_locked()
            assert self._bus is not None
            self._bus.clear_faults()
            self._fault_reason = None
            self._gripper_fault = None
            if self._mode == ControlMode.FAULT:
                self._mode = ControlMode.IDLE
            return self.state_dict()

    def set_speed_scale(self, scale: float) -> None:
        with self._lock:
            self._speed_scale = float(np.clip(scale, 0.05, 1.0))

    def set_gravity_comp(self, enabled: bool, scale: float | None = None) -> None:
        with self._lock:
            self._gravity_enabled = bool(enabled)
            if scale is not None:
                self._gravity_scale = float(np.clip(scale, 0.0, 1.5))

    def set_operator_yaw(self, yaw_deg: float) -> None:
        with self._lock:
            self._operator_yaw_deg = float(yaw_deg)

    def set_base_yaw(self, yaw_deg: float) -> None:
        """Rotate logical world frame around +Z without jumping active Cartesian targets."""
        with self._lock:
            self.kin.set_base_yaw(yaw_deg)
            self._default_fk = self.kin.fk(self._home_q)
            if self._snapshot is not None and self._snapshot.all_arm_ready:
                q_now = np.array([fb.q for fb in self._snapshot.arm], dtype=float)
                self._fk = self.kin.fk(q_now)
                fk_cmd = self.kin.fk(self._q_cmd)
                self._cart_pos = fk_cmd.position.copy()
                self._cart_rot = fk_cmd.rotation.copy()
                self._cart_vel[:] = 0.0
                self._vel_teleop_active = False
                self._was_translating = False
                self._was_rotating = False

    def _rotate_operator_twist(self, twist: np.ndarray) -> np.ndarray:
        if abs(self._operator_yaw_deg) < 1e-6:
            return twist
        yaw = math.radians(self._operator_yaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        out = twist.copy()
        out[:3] = rot_z @ twist[:3]
        out[3:] = rot_z @ twist[3:]
        return out

    def set_joint_target(self, q_rad: Sequence[float]) -> dict:
        if len(q_rad) != 7:
            raise ValueError("Expected 7 joint angles in radians")
        with self._lock:
            self._require_connected_locked()
            if self._mode != ControlMode.JOINT:
                raise RuntimeError(
                    f"{self.name}: switch to JOINT mode explicitly before setting joint targets"
                )
            self._joint_traj = None
            self._q_goal = self.kin.clamp_q(q_rad)
            return self.state_dict()

    def jog_joint(self, joint_index: int, delta_rad: float) -> dict:
        if not 0 <= joint_index < 7:
            raise ValueError("joint_index must be 0..6")
        with self._lock:
            self._require_connected_locked()
            if self._mode != ControlMode.JOINT:
                raise RuntimeError(
                    f"{self.name}: switch to JOINT mode explicitly before jogging joints"
                )
            self._joint_traj = None
            goal = self._q_goal.copy()
            goal[joint_index] += float(delta_rad)
            self._q_goal = self.kin.clamp_q(goal)
            return self.state_dict()

    def set_cartesian_target(
        self,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
    ) -> dict:
        with self._lock:
            self._require_connected_locked()
            if self._mode != ControlMode.CARTESIAN:
                raise RuntimeError(
                    f"{self.name}: switch to CARTESIAN mode explicitly before moving pose"
                )
            self._cart_pos = np.asarray(xyz_m, dtype=float)
            if rpy_rad is not None:
                self._cart_rot = self.kin.rpy_to_matrix(rpy_rad)
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            return self.state_dict()

    def jog_cartesian_delta(
        self,
        dxyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        drpy_rad: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> dict:
        with self._lock:
            self._require_connected_locked()
            if self._mode != ControlMode.CARTESIAN:
                return self.state_dict()
            self._cart_pos = self._cart_pos + np.asarray(dxyz_m, dtype=float)
            dr = np.asarray(drpy_rad, dtype=float)
            if np.linalg.norm(dr) > 0.0:
                self._cart_rot = pin.exp3(dr) @ self._cart_rot
            self._cart_vel[:] = 0.0
            self._vel_teleop_active = False
            self._was_translating = False
            self._was_rotating = False
            return self.state_dict()

    def set_cartesian_velocity(self, twist: Sequence[float]) -> bool:
        """Continuous keyboard Cartesian velocity [vx, vy, vz, wx, wy, wz].

        Never auto-enables FOC: ignored unless already in CARTESIAN mode.
        """
        if len(twist) != 6:
            raise ValueError("twist must have 6 values [vx, vy, vz, wx, wy, wz]")
        with self._lock:
            if self._bus is None or not self._bus.is_open():
                return False
            if self._mode != ControlMode.CARTESIAN:
                return False
            self._cart_vel = self._rotate_operator_twist(np.asarray(twist, dtype=float))
            self._cart_vel_stamp = time.monotonic()
            self._vel_teleop_active = True
            return True

    def preview_ik(
        self,
        xyz_m: Sequence[float],
        rpy_rad: Sequence[float] | None = None,
    ) -> dict:
        with self._lock:
            q_seed = (
                np.array([fb.q for fb in self._snapshot.arm], dtype=float)
                if self._snapshot is not None
                else np.zeros(7, dtype=float)
            )
        rot = None if rpy_rad is None else self.kin.rpy_to_matrix(rpy_rad)
        res = self.kin.solve_ik(q_seed, xyz_m, rot)
        return {
            "converged": res.converged,
            "q_rad": res.q.tolist(),
            "q_deg": [math.degrees(v) for v in res.q],
            "position_error_mm": res.position_error_m * 1000.0,
            "orientation_error_deg": res.orientation_error_deg,
            "iterations": res.iterations,
            "predicted_xyz_m": res.fk.position.tolist(),
            "predicted_rpy_deg": [math.degrees(v) for v in res.fk.rpy],
        }

    def set_gripper_opening(self, opening: float) -> dict:
        """Set Dex1 gripper normalized opening: 0.0 = closed, 1.0 = open."""
        opening = float(np.clip(opening, 0.0, 1.0))
        gcfg = self.config.gripper
        logical_rad = gcfg.closed_rad + opening * (gcfg.open_rad - gcfg.closed_rad)
        with self._lock:
            self._require_connected_locked()
            if not gcfg.enabled:
                raise RuntimeError(f"{self.name}: gripper is disabled in config")
            if self._gripper_fault is not None:
                # Allow recovery once gripper has cooled down and cleared error code
                gfb = self._snapshot.gripper if self._snapshot else None
                if (
                    gfb is not None
                    and gfb.error_code == 0
                    and gfb.max_temp <= gcfg.max_temperature_c - 3
                ):
                    self._gripper_fault = None
                else:
                    raise RuntimeError(f"{self.name}: {self._gripper_fault}")
            if (
                self._snapshot
                and self._snapshot.gripper
                and self._snapshot.gripper.ready
                and not self._gripper_active
            ):
                self._gripper_q_cmd = float(self._snapshot.gripper.q)
            self._gripper_q_goal = logical_rad + self._gripper_wrap_offset
            self._gripper_active = True
            return self.state_dict()

    def set_gripper_force(self, force_scale: float) -> dict:
        """Set Dex1 gripper grasping force scale in [0.25 .. 1.0] (gentle / standard / firm)."""
        with self._lock:
            self._gripper_force_scale = float(np.clip(force_scale, 0.25, 1.0))
            return self.state_dict()

    def stop_gripper(self) -> dict:
        with self._lock:
            self._gripper_active = False
            self._gripper_grasping = False
            self._gripper_torque_limited = False
            self._gripper_stall_s = 0.0
            return self.state_dict()

    def _require_connected_locked(self) -> None:
        if self._bus is None or not self._bus.is_open():
            raise RuntimeError(f"{self.name}: not connected")

    def _control_loop(self) -> None:
        period = 1.0 / max(10.0, float(self.config.rate_hz))
        prev_t = time.monotonic()

        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            dt = min(0.05, max(1e-3, t0 - prev_t))
            prev_t = t0

            try:
                should_close = self._step_once(dt, t0)
                if should_close:
                    self._close_bus_locked()
                    break
            except Exception as exc:  # pragma: no cover - safety catch-all
                with self._lock:
                    self._mode = ControlMode.FAULT
                    self._fault_reason = f"Control loop error: {exc}"
                    self._schedule_flight_dump_locked(self._fault_reason, time.monotonic())
                    self._joint_traj = None
                    self._cart_vel[:] = 0.0
                    self._disconnect_after_settle = False
                    self._settle_done_evt.set()
                    self._gripper_active = False
                    if self._bus is not None and self._bus.is_open():
                        self._bus.stop_all()

            elapsed = time.monotonic() - t0
            sleep_s = period - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def _step_once(self, dt: float, now: float) -> bool:
        close_after_step = False
        with self._lock:
            bus = self._bus
            if bus is None or not bus.is_open():
                return False
            snap = bus.snapshot()
            self._snapshot = snap
            self._flight_record_locked(snap, dt, now)
            q_meas = np.array([fb.q for fb in snap.arm], dtype=float)
            self._fk = self.kin.fk(q_meas)
            if snap.gripper_ready:
                self._gripper_detected = True

            mode = self._mode
            max_step = self.config.max_joint_speed_rad_s * self._speed_scale * dt

            # Hardware fault & over-temperature checks while active in FOC or SETTLING
            if mode in (*_ACTIVE_FOC_MODES, ControlMode.SETTLING):
                fault = self._check_hardware_health(snap, q_meas, mode)
                if fault is not None:
                    self._mode = ControlMode.FAULT
                    self._fault_reason = fault
                    self._schedule_flight_dump_locked(fault, now)
                    self._joint_traj = None
                    self._cart_vel[:] = 0.0
                    self._disconnect_after_settle = False
                    self._settle_done_evt.set()
                    self._gripper_active = False
                    bus.stop_all()
                    return False

            # Compute arm commands according to mode
            if mode in (ControlMode.IDLE, ControlMode.FAULT, ControlMode.DISCONNECTED):
                arm_cmds = [MotorCommand(mode=0) for _ in range(7)]
            else:
                tau_ff = (
                    self.kin.gravity_torque(q_meas) * self._gravity_scale
                    if self._gravity_enabled
                    else np.zeros(7, dtype=float)
                )

                if mode == ControlMode.SETTLING:
                    self._settle_elapsed += dt
                    self._q_cmd = q_meas.copy()
                    if self._settle_passive_only:
                        kp_alpha = 0.0
                        grav_alpha = 0.0
                    else:
                        kp_ramp = max(1e-3, float(self.config.settle_kp_ramp_s))
                        grav_fade = max(1e-3, float(self.config.settle_gravity_fade_s))
                        kp_alpha = max(0.0, 1.0 - self._settle_elapsed / kp_ramp) * (
                            self._settle_start_kp_scale
                        )
                        grav_alpha = max(0.0, 1.0 - self._settle_elapsed / grav_fade)

                    max_dq = max(abs(float(fb.dq)) for fb in snap.arm)
                    if grav_alpha <= 0.0 and max_dq <= float(
                        self.config.settle_vel_threshold_rad_s
                    ):
                        self._settle_still_elapsed += dt
                    else:
                        self._settle_still_elapsed = 0.0

                    max_timeout = (
                        min(3.5, float(self.config.settle_timeout_s))
                        if self._settle_passive_only
                        else float(self.config.settle_timeout_s)
                    )
                    settled = (
                        self._settle_still_elapsed >= float(self.config.settle_hold_s)
                        or self._settle_elapsed >= max_timeout
                    )
                    if settled:
                        self._mode = ControlMode.IDLE
                        close_after_step = self._disconnect_after_settle
                        self._disconnect_after_settle = False
                        self._settle_passive_only = False
                        self._settle_done_evt.set()
                        arm_cmds = [MotorCommand(mode=0) for _ in range(7)]
                    else:
                        arm_cmds = [
                            MotorCommand(
                                q=float(q_meas[i]),
                                dq=0.0,
                                tau=float(tau_ff[i]) * grav_alpha,
                                kp=float(self.config.arm_kp[i]) * kp_alpha,
                                kd=float(self.config.settle_kd[i]),
                                mode=1,
                                timeout=True,
                            )
                            for i in range(7)
                        ]
                elif mode == ControlMode.GUIDE:
                    self._q_cmd = q_meas.copy()
                    arm_cmds = [
                        MotorCommand(
                            q=float(q_meas[i]),
                            dq=0.0,
                            tau=float(tau_ff[i]),
                            kp=0.0,
                            kd=float(self.config.guide_kd[i]),
                            mode=1,
                            timeout=True,
                        )
                        for i in range(7)
                    ]
                else:
                    self._kp_ramp_elapsed = min(
                        float(self.config.soft_start_s), self._kp_ramp_elapsed + dt
                    )
                    kp_scale = (
                        min(1.0, self._kp_ramp_elapsed / float(self.config.soft_start_s))
                        if self.config.soft_start_s > 1e-4
                        else 1.0
                    )
                    if mode == ControlMode.JOINT:
                        if self._joint_traj is not None:
                            self._joint_traj.elapsed_s += dt
                            self._q_cmd = self._joint_traj.sample()
                            if self._joint_traj.elapsed_s >= self._joint_traj.duration_s:
                                traj = self._joint_traj
                                self._q_cmd = traj.q_goal.copy()
                                self._q_goal = traj.q_goal.copy()
                                self._joint_traj = None
                                if traj.settle_after:
                                    self._begin_settling_locked(
                                        disconnect_after=traj.disconnect_after
                                    )
                        else:
                            delta = self._q_goal - self._q_cmd
                            self._q_cmd = self._q_cmd + np.clip(delta, -max_step, max_step)
                    elif mode == ControlMode.CARTESIAN:
                        # Auto-zero continuous velocity if client stopped streaming (deadman watchdog).
                        if now - self._cart_vel_stamp > self._cart_vel_timeout_s:
                            self._cart_vel[:] = 0.0

                        # Singularity & limit awareness: only dampen right at real singularities
                        # (for R1-7A, healthy workspace min_sv is ~0.04..0.13; true singularity is <0.02).
                        min_sv = self.kin.min_singular_value(self._q_cmd)
                        self._min_sv = min_sv
                        sing_scale = (
                            float(np.clip(min_sv / 0.02, 0.35, 1.0)) if min_sv < 0.02 else 1.0
                        )
                        adaptive_damping = self.kin.default_damping + (
                            0.07 * (1.0 - sing_scale) if min_sv < 0.02 else 0.0
                        )

                        fk_cmd = self.kin.fk(self._q_cmd)
                        v_lin = self._cart_vel[:3] * self._speed_scale * sing_scale
                        v_ang = self._cart_vel[3:] * self._speed_scale * sing_scale
                        v_norm = float(np.linalg.norm(v_lin))
                        w_norm = float(np.linalg.norm(v_ang))
                        has_v = v_norm > 1e-6
                        has_w = w_norm > 1e-6
                        jogging = has_v or has_w

                        # In continuous velocity teleop, re-anchor immediately on falling edges
                        # so releasing the stick/keys leaves zero residual position/orientation windup.
                        if self._vel_teleop_active:
                            if not has_v and self._was_translating:
                                self._cart_pos = fk_cmd.position.copy()
                            if not has_w and self._was_rotating:
                                self._cart_rot = fk_cmd.rotation.copy()
                            if not jogging:
                                self._cart_pos = fk_cmd.position.copy()
                                self._cart_rot = fk_cmd.rotation.copy()
                                self._vel_teleop_active = False
                                self._workspace_clamped = False
                                self._floor_clamped = False
                        self._was_translating = has_v
                        self._was_rotating = has_w

                        self._floor_clamped = False
                        if jogging:
                            # Cancel opposing windup immediately when operator reverses direction.
                            if has_v:
                                v_dir = v_lin / v_norm
                                pos_lag = self._cart_pos - fk_cmd.position
                                proj_v = float(np.dot(pos_lag, v_dir))
                                if proj_v < 0.0:
                                    self._cart_pos = self._cart_pos - proj_v * v_dir
                            if has_w:
                                w_dir = v_ang / w_norm
                                rot_lag = pin.log3(self._cart_rot @ fk_cmd.rotation.T)
                                proj_w = float(np.dot(rot_lag, w_dir))
                                if proj_w < 0.0:
                                    self._cart_rot = (
                                        pin.exp3(rot_lag - proj_w * w_dir) @ fk_cmd.rotation
                                    )

                            next_pos = self._cart_pos + v_lin * dt
                            if next_pos[2] < self.config.workspace_min_z_m:
                                next_pos[2] = self.config.workspace_min_z_m
                                self._floor_clamped = True
                            # Gentle base-column keep-out (r >= 0.14m when z < 0.22m): prevents
                            # folding the arm inside its own base pillar while always allowing escape.
                            if next_pos[2] < 0.22:
                                r_now = math.hypot(
                                    float(self._cart_pos[0]), float(self._cart_pos[1])
                                )
                                r_next = math.hypot(float(next_pos[0]), float(next_pos[1]))
                                if r_next < 0.14 and r_next < r_now and r_next > 1e-6:
                                    keep_r = max(r_now, 0.14) if r_now >= 0.14 else r_now
                                    next_pos[0] *= keep_r / r_next
                                    next_pos[1] *= keep_r / r_next
                            self._cart_pos = next_pos
                            if has_w:
                                self._cart_rot = pin.exp3(v_ang * dt) @ self._cart_rot

                        # Only run Pink IK when actively moving or tracking an explicit pose goal;
                        # keeps the arm rock-still when idle.
                        pos_err = float(np.linalg.norm(self._cart_pos - fk_cmd.position))
                        rot_err = self.kin.orientation_error_rad(self._cart_rot, fk_cmd.rotation)
                        if jogging or pos_err > 5e-4 or rot_err > math.radians(0.25):
                            ori_cost = self.kin.default_orientation_cost
                            # When >= 2 joints are pinned near limits during pure linear jog,
                            # temporarily relax orientation stiffness & bleed stale rotation lag
                            # so the arm can always unfold and escape cleanly.
                            if (
                                self._vel_teleop_active
                                and has_v
                                and not has_w
                                and len(self.kin.near_limits(self._q_cmd, warn_deg=2.0)) >= 2
                            ):
                                ori_cost = min(ori_cost, 0.025)
                                rot_lag = pin.log3(self._cart_rot @ fk_cmd.rotation.T)
                                self._cart_rot = pin.exp3(rot_lag * 0.90) @ fk_cmd.rotation

                            q_ik = self.kin.solve_ik_step(
                                self._q_cmd,
                                self._cart_pos,
                                self._cart_rot,
                                dt=dt,
                                orientation_cost=ori_cost,
                                damping=adaptive_damping,
                            )
                            delta = q_ik - self._q_cmd
                            self._q_cmd = self._q_cmd + np.clip(delta, -max_step, max_step)

                        # Velocity teleop leash: keep BOTH position (<= 5 cm) and orientation
                        # (<= 15 deg) bounded around fk_cmd so hitting a joint limit never causes
                        # target windup or deadlocks. Explicit absolute pose goals stay unleached.
                        if self._vel_teleop_active:
                            fk_after = self.kin.fk(self._q_cmd)
                            clamped = False
                            diff = self._cart_pos - fk_after.position
                            dist = float(np.linalg.norm(diff))
                            if dist > 0.05:
                                self._cart_pos = fk_after.position + 0.05 * (diff / dist)
                                clamped = True
                            rvec = pin.log3(self._cart_rot @ fk_after.rotation.T)
                            rang = float(np.linalg.norm(rvec))
                            max_rot_leash = math.radians(15.0)
                            if rang > max_rot_leash:
                                self._cart_rot = (
                                    pin.exp3(rvec * (max_rot_leash / rang)) @ fk_after.rotation
                                )
                                clamped = True
                            self._workspace_clamped = clamped
                        else:
                            self._workspace_clamped = False

                    arm_cmds = [
                        MotorCommand(
                            q=float(self._q_cmd[i]),
                            dq=0.0,
                            tau=float(tau_ff[i]),
                            kp=float(self.config.arm_kp[i]) * kp_scale,
                            kd=float(self.config.arm_kd[i]),
                            mode=1,
                            timeout=True,
                        )
                        for i in range(7)
                    ]

            # Compute gripper command with compliance squeeze leash, torque cap, and thermal guard
            gripper_cmd: MotorCommand | None = None
            if self.config.gripper.enabled and self._gripper_detected:
                gcfg = self.config.gripper
                gfb = snap.gripper
                # Independent gripper thermal & error-code guard: releases ONLY the gripper
                # without ever cutting power to a lifted arm.
                if gfb is not None and gfb.ready:
                    if gfb.error_code != 0:
                        self._gripper_active = False
                        self._gripper_grasping = False
                        self._gripper_torque_limited = False
                        self._gripper_stall_s = 0.0
                        # Skip the dump in IDLE: that is just a latched code seen on reconnect.
                        if self._gripper_fault is None and mode != ControlMode.IDLE:
                            self._schedule_flight_dump_locked(
                                f"Gripper hardware error 0x{gfb.error_code:x}", now
                            )
                        self._gripper_fault = f"Gripper hardware error 0x{gfb.error_code:x}"
                    elif gfb.max_temp > gcfg.max_temperature_c:
                        self._gripper_active = False
                        self._gripper_grasping = False
                        self._gripper_torque_limited = False
                        self._gripper_stall_s = 0.0
                        self._gripper_fault = f"Gripper over-temperature ({gfb.max_temp} C > {gcfg.max_temperature_c} C)"

                if (
                    self._gripper_active
                    and self._gripper_fault is None
                    and mode not in (ControlMode.FAULT, ControlMode.SETTLING)
                ):
                    g_step = gcfg.max_speed_rad_s * dt
                    g_delta = self._gripper_q_goal - self._gripper_q_cmd
                    self._gripper_q_cmd += float(np.clip(g_delta, -g_step, g_step))

                    torque_limited = False
                    if gfb is not None and gfb.ready:
                        eff_squeeze = max(0.08, gcfg.max_squeeze_rad * self._gripper_force_scale)
                        eff_max_tau = max(0.4, gcfg.max_torque_nm * self._gripper_force_scale)
                        # Compliance squeeze leash: never let q_cmd run more than eff_squeeze
                        # past measured position, preventing stall windup and object crushing.
                        lo_leash = float(gfb.q) - eff_squeeze
                        hi_leash = float(gfb.q) + eff_squeeze
                        if self._gripper_q_cmd < lo_leash:
                            self._gripper_q_cmd = lo_leash
                            torque_limited = True
                        elif self._gripper_q_cmd > hi_leash:
                            self._gripper_q_cmd = hi_leash
                            torque_limited = True

                        # Closed-loop torque cap: gently ease back if measured torque exceeds limit.
                        if abs(float(gfb.tau)) > eff_max_tau:
                            torque_limited = True
                            err_q = self._gripper_q_cmd - float(gfb.q)
                            backoff = min(abs(err_q), 0.6 * dt)
                            if err_q < 0.0:
                                self._gripper_q_cmd += backoff
                            elif err_q > 0.0:
                                self._gripper_q_cmd -= backoff

                        # Grasp detection: closing stalled above fully closed with active squeeze/torque.
                        logical_q = float(gfb.q) - self._gripper_wrap_offset
                        closing = self._gripper_q_goal < float(gfb.q) - 0.12
                        stalled = abs(float(gfb.dq)) < 0.08
                        has_object_gap = logical_q > gcfg.closed_rad + 0.12
                        loaded = (float(gfb.q) - self._gripper_q_cmd >= eff_squeeze * 0.7) or (
                            abs(float(gfb.tau)) >= eff_max_tau * 0.45
                        )
                        if closing and stalled and has_object_gap and loaded:
                            self._gripper_stall_s += dt
                            if self._gripper_stall_s >= 0.15:
                                self._gripper_grasping = True
                        else:
                            self._gripper_stall_s = 0.0
                            self._gripper_grasping = False

                    self._gripper_torque_limited = torque_limited
                    gripper_cmd = MotorCommand(
                        q=float(self._gripper_q_cmd),
                        dq=0.0,
                        tau=0.0,
                        kp=float(gcfg.kp),
                        kd=float(gcfg.kd),
                        mode=1,
                        timeout=False,
                    )
                else:
                    self._gripper_grasping = False
                    self._gripper_torque_limited = False
                    self._gripper_stall_s = 0.0
                    gripper_cmd = MotorCommand(mode=0)

        # Perform serial I/O outside Python lock
        bus.step(arm_cmds, gripper_cmd)
        return close_after_step

    _FLIGHT_MOTOR_FIELDS = ("q", "dq", "tau", "voltage", "error_code", "mode", "timeout", "max_temp")

    def _flight_record_locked(self, snap: BusSnapshot, dt: float, now: float) -> None:
        row: list = [round(now, 4), round(dt * 1e3, 2), self._mode.value]
        motors = list(snap.arm) + ([snap.gripper] if snap.gripper is not None else [])
        for fb in motors:
            row.extend(getattr(fb, f) for f in self._FLIGHT_MOTOR_FIELDS)
        row.extend(float(v) for v in self._q_cmd)
        self._flight.append(row)
        if self._flight_dump_at is not None and now >= self._flight_dump_at:
            rows = list(self._flight)
            reason = self._flight_dump_reason
            n_motors = len(motors)
            self._flight_dump_at = None
            threading.Thread(
                target=self._write_flight_log, args=(rows, reason, n_motors), daemon=True
            ).start()

    def _schedule_flight_dump_locked(self, reason: str, now: float) -> None:
        if self._flight_dump_at is None:
            self._flight_dump_at = now + 0.5
            self._flight_dump_reason = reason

    def _write_flight_log(self, rows: list, reason: str, n_motors: int) -> None:
        try:
            out_dir = Path(self.fault_log_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{self.name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            header = ["t", "dt_ms", "mode"]
            for m in range(n_motors):
                tag = f"J{m + 1}" if m < 7 else "G"
                header.extend(f"{tag}_{f}" for f in self._FLIGHT_MOTOR_FIELDS)
            header.extend(f"J{i + 1}_q_cmd" for i in range(7))
            with path.open("w", newline="") as fh:
                fh.write(f"# fault: {reason}\n")
                fh.write(
                    f"# arm: {self.name} | written: {time.strftime('%Y-%m-%d %H:%M:%S')} | "
                    "units: t s (monotonic), q rad, dq rad/s, tau Nm, voltage V, max_temp degC\n"
                )
                writer = csv.writer(fh)
                writer.writerow(header)
                writer.writerows(rows)
            old_logs = sorted(out_dir.glob(f"{self.name}_*.csv"))[: -self.fault_log_keep]
            for stale in old_logs:
                stale.unlink(missing_ok=True)
            print(f"[{self.name}] fault flight log written: {path}", flush=True)
        except Exception as exc:  # pragma: no cover - diagnostics must never break control
            print(f"[{self.name}] failed to write fault flight log: {exc}", flush=True)

    def _check_hardware_health(
        self, snap: BusSnapshot, q_meas: np.ndarray, mode: ControlMode
    ) -> str | None:
        for i, fb in enumerate(snap.arm):
            if fb.error_code != 0:
                return f"J{i + 1} hardware error 0x{fb.error_code:x}"
            if fb.max_temp > self.config.max_temperature_c:
                return f"J{i + 1} over-temperature ({fb.max_temp} C > {self.config.max_temperature_c} C)"
            if mode not in (ControlMode.GUIDE, ControlMode.SETTLING):
                err = abs(float(self._q_cmd[i]) - float(q_meas[i]))
                if err > self.config.max_tracking_error_rad:
                    return (
                        f"J{i + 1} tracking error {math.degrees(err):.1f} deg "
                        f"exceeds limit {math.degrees(self.config.max_tracking_error_rad):.1f} deg"
                    )
        return None

    def state_dict(self) -> dict:
        with self._lock:
            snap = self._snapshot
            fk = self._fk
            gcfg = self.config.gripper
            gripper_info = None
            if snap is not None and snap.gripper is not None:
                gfb = snap.gripper
                span = max(1e-6, gcfg.open_rad - gcfg.closed_rad)
                logical_q = gfb.q - self._gripper_wrap_offset
                logical_goal = self._gripper_q_goal - self._gripper_wrap_offset
                opening = float(np.clip((logical_q - gcfg.closed_rad) / span, 0.0, 1.0))
                goal_opening = float(np.clip((logical_goal - gcfg.closed_rad) / span, 0.0, 1.0))
                gripper_info = {
                    "enabled": gcfg.enabled,
                    "detected": self._gripper_detected,
                    "active": self._gripper_active,
                    "q_rad": round(gfb.q, 4),
                    "logical_q_rad": round(logical_q, 4),
                    "wrap_offset_rad": round(self._gripper_wrap_offset, 4),
                    "opening": round(opening, 4),
                    "goal_opening": round(goal_opening, 4),
                    "force_scale": round(self._gripper_force_scale, 2),
                    "grasping": self._gripper_grasping,
                    "torque_limited": self._gripper_torque_limited,
                    "fault": self._gripper_fault,
                    "tau_nm": round(gfb.tau, 4),
                    "temp_c": gfb.max_temp,
                    "mode": gfb.mode,
                    "error_code": gfb.error_code,
                }

            settling_progress: float | None = None
            if self._mode == ControlMode.SETTLING:
                if self._settle_passive_only:
                    total_est = max(0.3, float(self.config.settle_hold_s))
                    settling_progress = round(min(1.0, self._settle_still_elapsed / total_est), 3)
                else:
                    total_est = max(
                        0.5,
                        float(self.config.settle_gravity_fade_s) + float(self.config.settle_hold_s),
                    )
                    settling_progress = round(min(1.0, self._settle_elapsed / total_est), 3)

            return {
                "name": self.name,
                "side": self.config.side,
                "enabled": self.config.enabled,
                "port": self.config.port,
                "port_exists": True if self.mock else Path(self.config.port).exists(),
                "mock": self.mock,
                "connected": self.is_connected,
                "mode": self._mode.value,
                "settling_progress": settling_progress,
                "motion_active": self._joint_traj is not None,
                "fault": self._fault_reason,
                "speed_scale": round(self._speed_scale, 3),
                "gravity_comp": self._gravity_enabled,
                "gravity_scale": round(self._gravity_scale, 3),
                "base_yaw_deg": round(self.kin.base_yaw_deg, 1),
                "operator_yaw_deg": round(self._operator_yaw_deg, 1),
                "camera": self.config.camera,
                "safety": {
                    "min_singular_value": round(self._min_sv, 4),
                    "near_singularity": bool(self._min_sv < 0.02),
                    "near_limits": self.kin.near_limits([fb.q for fb in snap.arm])
                    if snap is not None
                    else [],
                    "workspace_clamped": self._workspace_clamped,
                    "floor_clamped": self._floor_clamped,
                    "min_z_m": self.config.workspace_min_z_m,
                },
                "limits": {
                    "lower_rad": self.kin.lower_limits.tolist(),
                    "upper_rad": self.kin.upper_limits.tolist(),
                    "lower_deg": [round(math.degrees(v), 2) for v in self.kin.lower_limits],
                    "upper_deg": [round(math.degrees(v), 2) for v in self.kin.upper_limits],
                },
                "joints": [
                    {
                        "name": f"J{i + 1}",
                        "q_rad": round(fb.q, 5),
                        "q_deg": round(math.degrees(fb.q), 2),
                        "dq_rad_s": round(fb.dq, 4),
                        "tau_nm": round(fb.tau, 3),
                        "q_cmd_deg": round(math.degrees(float(self._q_cmd[i])), 2),
                        "mode": fb.mode,
                        "temp_c": fb.max_temp,
                        "voltage_v": round(fb.voltage, 1),
                        "error_code": fb.error_code,
                    }
                    for i, fb in enumerate(snap.arm)
                ]
                if snap is not None
                else [],
                "tcp": {
                    "xyz_m": [round(float(v), 5) for v in fk.position],
                    "rpy_rad": [round(float(v), 5) for v in fk.rpy],
                    "rpy_deg": [round(math.degrees(float(v)), 2) for v in fk.rpy],
                    "target_xyz_m": [round(float(v), 5) for v in self._cart_pos],
                    "target_rpy_deg": [
                        round(math.degrees(float(v)), 2)
                        for v in pin.rpy.matrixToRpy(self._cart_rot)
                    ],
                    "links": fk.link_positions,
                    "link_poses": fk.link_poses,
                }
                if fk is not None
                else {
                    "xyz_m": [round(float(v), 5) for v in self._default_fk.position],
                    "rpy_rad": [round(float(v), 5) for v in self._default_fk.rpy],
                    "rpy_deg": [round(math.degrees(float(v)), 2) for v in self._default_fk.rpy],
                    "target_xyz_m": None,
                    "target_rpy_deg": None,
                    "links": self._default_fk.link_positions,
                    "link_poses": self._default_fk.link_poses,
                },
                "gripper": gripper_info,
            }
