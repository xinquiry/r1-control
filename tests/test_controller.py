"""Tests for ArmController real-time loop, Cartesian Pink IK jog, and Dex1 gripper."""

from __future__ import annotations

import math
import time

import numpy as np

from r1_control.bus import MockBus
from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode


def test_controller_modes_cartesian_and_gripper():
    cfg = load_config()
    ctrl = ArmController(cfg.get_arm("arm4"), mock=True)
    try:
        st0 = ctrl.connect()
        assert st0["connected"] is True
        assert st0["mode"] == "idle"
        assert len(st0["joints"]) == 7
        assert st0["gripper"]["detected"] is True

        # Switch to HOLD -> all joints enter FOC without jumping
        ctrl.set_mode(ControlMode.HOLD)
        time.sleep(0.08)
        st_hold = ctrl.state_dict()
        assert st_hold["mode"] == "hold"
        assert all(j["mode"] == 1 for j in st_hold["joints"])

        # Explicit mode switch to CARTESIAN before moving +2 cm in X
        ctrl.set_mode(ControlMode.CARTESIAN)
        start_xyz = np.array(st_hold["tcp"]["xyz_m"])
        target_xyz = start_xyz + np.array([0.02, 0.0, 0.0])
        ctrl.set_cartesian_target(target_xyz.tolist())
        time.sleep(0.5)
        st_cart = ctrl.state_dict()
        assert st_cart["mode"] == "cartesian"
        end_xyz = np.array(st_cart["tcp"]["xyz_m"])
        assert np.linalg.norm(end_xyz - target_xyz) < 0.005

        # Command Dex1 gripper closed (0.0)
        ctrl.set_gripper_opening(0.0)
        time.sleep(1.3)
        st_grip = ctrl.state_dict()
        assert st_grip["gripper"]["opening"] < 0.15

        # Guide mode enters zero-kp gravity compensation and is NOT kicked out by twist packets
        ctrl.set_mode(ControlMode.GUIDE)
        time.sleep(0.06)
        assert ctrl.set_cartesian_velocity([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]) is False
        assert ctrl.state_dict()["mode"] == "guide"

        # E-stop enters passive viscous braking (SETTLING) on 1st press and MUST NOT be revived by twist
        ctrl.estop("test stop")
        assert ctrl.mode == ControlMode.SETTLING
        assert ctrl.set_cartesian_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) is False
        assert ctrl.set_cartesian_velocity([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]) is False
        # 2nd E-stop press cuts immediately to IDLE (mode=0)
        ctrl.estop("test hard stop")
        time.sleep(0.06)
        st_stop = ctrl.state_dict()
        assert st_stop["mode"] == "idle"
        assert all(j["mode"] == 0 for j in st_stop["joints"])
    finally:
        ctrl.disconnect()


def test_gripper_power_on_open_wrap_alignment():
    """M4010 powered on while open reports q ~ -1.2 rad (= 5.08 - 2*pi)."""
    cfg = load_config()
    ctrl = ArmController(
        cfg.get_arm("arm4"),
        bus_factory=lambda c: MockBus(c, initial_gripper_q=-1.219),
    )
    try:
        st0 = ctrl.connect()
        assert st0["gripper"]["opening"] > 0.95
        assert abs(st0["gripper"]["wrap_offset_rad"] + 2.0 * math.pi) < 1e-3
        assert abs(st0["gripper"]["logical_q_rad"] - 5.0642) < 1e-2

        # Commanding 50% opening moves smoothly in the negative direction (toward -3.68 rad)
        ctrl.set_gripper_opening(0.5)
        time.sleep(1.3)
        st_half = ctrl.state_dict()
        assert 0.40 <= st_half["gripper"]["opening"] <= 0.60
        assert st_half["gripper"]["q_rad"] < -2.5
    finally:
        ctrl.disconnect()


def test_gripper_power_on_closed_minus_2pi_wrap_can_open():
    """M4010 closed at -2*pi reports q ~ -6.36 rad; must align by -2*pi (NOT -4*pi) so Open works!"""
    cfg = load_config()
    ctrl = ArmController(
        cfg.get_arm("arm4"),
        bus_factory=lambda c: MockBus(c, initial_gripper_q=-6.3631),
    )
    try:
        st0 = ctrl.connect()
        assert abs(st0["gripper"]["wrap_offset_rad"] + 2.0 * math.pi) < 1e-3
        assert st0["gripper"]["opening"] < 0.05

        # Commanding 100% open must move positively toward -1.18 rad (= 5.10 - 2*pi)
        ctrl.set_gripper_opening(1.0)
        time.sleep(0.6)
        st_open = ctrl.state_dict()
        assert st_open["gripper"]["q_rad"] > -6.0
        assert st_open["gripper"]["opening"] > 0.15
    finally:
        ctrl.disconnect(graceful=False)


def test_velocity_teleop_no_orientation_windup_and_reanchor():
    """Continuous rotation into wrist limits must stay leashed and re-anchor on stop."""
    cfg = load_config()
    ctrl = ArmController(cfg.get_arm("arm4"), mock=True)
    try:
        ctrl.connect()
        ctrl.set_mode(ControlMode.CARTESIAN)
        # Pitch continuously into wrist limit
        for _ in range(15):
            ctrl.set_cartesian_velocity([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
            time.sleep(0.08)
        with ctrl._lock:
            fk_now = ctrl.kin.fk(ctrl._q_cmd)
            ori_err_deg = math.degrees(
                ctrl.kin.orientation_error_rad(ctrl._cart_rot, fk_now.rotation)
            )
        assert ori_err_deg <= 16.5, f"Orientation wound up to {ori_err_deg:.1f} deg"

        # Stop velocity -> target must re-anchor cleanly with zero residual lag
        ctrl.set_cartesian_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        time.sleep(0.06)
        with ctrl._lock:
            fk_stop = ctrl.kin.fk(ctrl._q_cmd)
            pos_lag = float(np.linalg.norm(ctrl._cart_pos - fk_stop.position))
            rot_lag = math.degrees(ctrl.kin.orientation_error_rad(ctrl._cart_rot, fk_stop.rotation))
        assert pos_lag < 1e-3
        assert rot_lag < 0.5
    finally:
        ctrl.disconnect(graceful=False)


def test_escape_multi_joint_limit_corner_and_go_home():
    """Even from a 6-joint-pinned corner, Cartesian jog escapes and go_home returns cleanly."""
    cfg = load_config()
    q_stuck = [0.2944, 3.12415, -0.33155, 0.01745, -2.25155, 0.76755, -1.55355]
    ctrl = ArmController(
        cfg.get_arm("arm4"),
        bus_factory=lambda c: MockBus(c, initial_q=q_stuck),
    )
    try:
        st0 = ctrl.connect()
        start_x = st0["tcp"]["xyz_m"][0]
        ctrl.set_mode(ControlMode.CARTESIAN)
        for _ in range(15):
            ctrl.set_cartesian_velocity([0.20, 0.0, 0.0, 0.0, 0.0, 0.0])
            time.sleep(0.08)
        ctrl.set_cartesian_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        st_after = ctrl.state_dict()
        assert st_after["tcp"]["xyz_m"][0] - start_x > 0.03

        # Go Home smoothly moves back toward the self-supported home_q in JOINT mode (S-curve)
        q_before_home = np.array([j["q_rad"] for j in st_after["joints"]])
        st_home = ctrl.go_home()
        assert st_home["mode"] == "joint"
        assert st_home["motion_active"] is True
        time.sleep(0.8)
        q_mid = np.array([j["q_rad"] for j in ctrl.state_dict()["joints"]])
        assert np.linalg.norm(q_mid - ctrl._home_q) < np.linalg.norm(q_before_home - ctrl._home_q)
    finally:
        ctrl.disconnect(graceful=False)


def test_soft_landing_disconnect_and_estop_abort():
    """Disconnecting from FOC enters SETTLING (viscous damping fade) until stable, E-STOP aborts instantly."""
    cfg = load_config()
    arm_cfg = cfg.get_arm("arm4").model_copy(
        update={
            "settle_kp_ramp_s": 0.08,
            "settle_gravity_fade_s": 0.25,
            "settle_hold_s": 0.08,
            "settle_timeout_s": 2.0,
        }
    )
    ctrl = ArmController(arm_cfg, mock=True)
    try:
        ctrl.connect()
        ctrl.set_mode(ControlMode.HOLD)
        time.sleep(0.06)

        t0 = time.monotonic()
        ctrl.disconnect(graceful=True)
        elapsed = time.monotonic() - t0
        # Must spend at least gravity_fade + hold time settling before cutting bus
        assert elapsed >= 0.30
        assert ctrl.is_connected is False
        assert ctrl.mode == ControlMode.DISCONNECTED

        # Reconnect and verify E-STOP aborts an in-progress SETTLING immediately
        ctrl.connect()
        ctrl.set_mode(ControlMode.HOLD)
        ctrl.set_mode(ControlMode.SETTLING)
        assert ctrl.mode == ControlMode.SETTLING
        assert ctrl.state_dict()["settling_progress"] is not None
        ctrl.estop("abort settle")
        assert ctrl.mode == ControlMode.IDLE
    finally:
        ctrl.disconnect(graceful=False)


def test_gripper_compliance_leash_grasp_detection_and_thermal_isolation():
    """Blocked gripper must cap squeeze/torque, detect grasp, and isolate thermal faults from arm."""
    cfg = load_config()

    class BlockedGripperBus(MockBus):
        def __init__(self, c):
            super().__init__(c, initial_gripper_q=3.5)
            self.object_stop_q = 2.5  # rigid block stops fingers at ~48% opening
            self.fake_temp = 32

        def step(self, arm_cmds, gripper_cmd=None):
            super().step(arm_cmds, gripper_cmd)
            with self._lock:
                if self._grip_q < self.object_stop_q:
                    self._grip_q = self.object_stop_q
                    self._grip_dq = 0.0
                if gripper_cmd is not None and gripper_cmd.mode == 1:
                    self._grip_tau = float(gripper_cmd.kp) * (float(gripper_cmd.q) - self._grip_q)

        def snapshot(self):
            snap = super().snapshot()
            if snap.gripper is not None:
                snap.gripper.temp_driver = self.fake_temp
                snap.gripper.temp_winding = self.fake_temp
            return snap

    bus_holder: list[BlockedGripperBus] = []

    def make_bus(c):
        b = BlockedGripperBus(c)
        bus_holder.append(b)
        return b

    ctrl = ArmController(cfg.get_arm("arm4"), bus_factory=make_bus)
    try:
        ctrl.connect()
        ctrl.set_mode(ControlMode.HOLD)
        ctrl.set_gripper_force(0.4)  # gentle mode -> eff_squeeze = 0.14 rad
        ctrl.set_gripper_opening(0.0)
        time.sleep(0.9)

        st = ctrl.state_dict()
        g = st["gripper"]
        assert g["grasping"] is True
        assert g["torque_limited"] is True
        # Commanded q must be leashed close to object_stop_q (never wind down to 0.10 rad)
        with ctrl._lock:
            assert abs(ctrl._gripper_q_cmd - 2.5) <= 0.20

        # Simulate gripper over-temperature: MUST release gripper only, arm stays in HOLD!
        bus_holder[0].fake_temp = 62
        time.sleep(0.08)
        st_hot = ctrl.state_dict()
        assert st_hot["mode"] == "hold"
        assert all(j["mode"] == 1 for j in st_hot["joints"])
        assert st_hot["gripper"]["active"] is False
        assert st_hot["gripper"]["fault"] is not None
    finally:
        ctrl.disconnect(graceful=False)
