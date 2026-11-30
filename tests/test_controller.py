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

        # E-stop drops to IDLE and MUST NOT be revived by stale zero/nonzero twist packets
        ctrl.estop("test stop")
        assert ctrl.set_cartesian_velocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) is False
        assert ctrl.set_cartesian_velocity([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]) is False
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
