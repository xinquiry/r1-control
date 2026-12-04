"""Tests for Pinocchio + Pink FK, IK, limits, and gravity compensation."""

from __future__ import annotations

import numpy as np
import pytest

from r1_control.config import load_config
from r1_control.kinematics import ArmKinematics


@pytest.mark.parametrize("arm_name", ["arm2", "arm4"])
def test_fk_and_roundtrip_ik_both_sides(arm_name: str):
    cfg = load_config()
    kin = ArmKinematics.from_config(cfg.get_arm(arm_name))

    q_seed = np.array([0.0, 0.9, 0.4, 1.2, 0.1, 0.0, 0.0], dtype=float)
    fk0 = kin.fk(q_seed)
    assert fk0.position.shape == (3,)
    assert fk0.rotation.shape == (3, 3)
    assert "Link7" in fk0.link_positions and "tcp" in fk0.link_positions

    # Small reachable Cartesian offset (3 cm in X, 2 cm in Z) keeping orientation
    target_pos = fk0.position + np.array([0.03, 0.0, 0.02])
    res = kin.solve_ik(q_seed, target_pos, fk0.rotation, max_iters=100)
    assert res.converged, f"{arm_name} IK did not converge: err={res.position_error_m * 1000:.2f}mm"
    assert res.position_error_m < 1e-3
    assert res.orientation_error_deg < 0.5
    assert np.all(res.q >= kin.lower_limits - 1e-6)
    assert np.all(res.q <= kin.upper_limits + 1e-6)


def test_pink_ik_handles_parked_out_of_limit_seed():
    """Arm4 parked J4 (~ -4.3 deg) is slightly below URDF 0 deg; IK must stay feasible."""
    cfg = load_config()
    kin = ArmKinematics.from_config(cfg.get_arm("arm4"))

    q_parked = np.radians([91.7, 178.9, 180.0, -4.3, -1.0, -34.5, -3.3])
    fk_parked = kin.fk(q_parked)
    q_next = kin.solve_ik_step(q_parked, fk_parked.position, fk_parked.rotation, dt=0.01)
    assert np.all(np.isfinite(q_next))
    assert np.all(q_next >= kin.lower_limits - 1e-6)
    assert np.all(q_next <= kin.upper_limits + 1e-6)


def test_gravity_torque_finite_and_nonzero():
    cfg = load_config()
    kin = ArmKinematics.from_config(cfg.get_arm("arm4"))
    q = np.array([0.0, 1.0, 0.2, 1.0, 0.0, 0.0, 0.0])
    tau = kin.gravity_torque(q)
    assert tau.shape == (7,)
    assert np.all(np.isfinite(tau))
    assert np.linalg.norm(tau) > 0.1


def test_singularity_and_limit_diagnostics():
    cfg = load_config()
    kin = ArmKinematics.from_config(cfg.get_arm("arm4"))
    q_good = np.array([0.0, 1.05, 0.35, 1.35, 0.0, 0.0, 0.0])
    assert kin.min_singular_value(q_good) > 0.05
    assert kin.near_limits(q_good) == []

    q_edge = np.array([0.0, 3.10, 0.35, 0.02, 0.0, 0.0, 0.0])
    near = kin.near_limits(q_edge)
    joints = {item["joint"] for item in near}
    assert "J2" in joints and "J4" in joints


def test_base_yaw_extrinsic_aligns_j1_zero_along_plus_x():
    cfg = load_config()
    arm = cfg.get_arm("arm4")
    kin0 = ArmKinematics.from_config(arm.model_copy(update={"base_yaw_deg": 0.0}))
    kin90 = ArmKinematics.from_config(arm.model_copy(update={"base_yaw_deg": 90.0}))

    q_home = np.array(arm.home_q_rad, dtype=float)
    fk0 = kin0.fk(q_home)
    fk90 = kin90.fk(q_home)
    # Rotating URDF -Y by +90 deg around +Z aligns the J1=0 cradle directly along world +X
    assert fk0.position[1] < -0.10
    assert fk90.position[0] > 0.10
    assert abs(fk90.position[1]) < 0.01
    assert abs(fk90.position[2] - fk0.position[2]) < 1e-6

    # World-frame IK with base_yaw_deg=90 must still converge cleanly
    res = kin90.solve_ik(
        np.array([0.0, 0.9, 0.4, 1.2, 0.1, 0.0, 0.0]),
        kin90.fk(np.array([0.0, 0.9, 0.4, 1.2, 0.1, 0.0, 0.0])).position
        + np.array([0.03, 0.0, 0.02]),
    )
    assert res.converged
    assert res.position_error_m < 1e-3
