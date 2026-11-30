"""Pinocchio + Pink forward/inverse kinematics and gravity compensation for R1-7A."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pinocchio as pin
import pink
from pink.limits import ConfigurationLimit
from pink.tasks import FrameTask, PostureTask

from .config import ArmConfig

JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")
LINK_NAMES = ("base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6", "Link7", "tcp")


@dataclass(slots=True)
class FKResult:
    frame: str
    position: np.ndarray          # (3,) meters in base_link frame
    rotation: np.ndarray          # (3, 3) rotation matrix
    rpy: np.ndarray               # (3,) roll, pitch, yaw in radians
    link_positions: dict[str, list[float]]


@dataclass(slots=True)
class IKResult:
    q: np.ndarray                 # (7,) radians
    converged: bool
    position_error_m: float
    orientation_error_deg: float
    iterations: int
    fk: FKResult


class ArmKinematics:
    """URDF-backed Pinocchio model with Pink QP inverse kinematics."""

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        payload_mass_kg: float = 0.0,
        payload_com_link7_m: Sequence[float] = (0.0, 0.0, 0.0),
        tcp_offset_xyz_m: Sequence[float] = (0.0, 0.0, 0.0),
        tcp_offset_rpy_rad: Sequence[float] = (0.0, 0.0, 0.0),
        solver: str = "daqp",
    ) -> None:
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.exists():
            raise FileNotFoundError(f"URDF not found: {self.urdf_path}")

        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        if self.model.nq != 7 or self.model.nv != 7:
            raise ValueError(f"Expected 7-DoF URDF, got nq={self.model.nq}, nv={self.model.nv}")

        if payload_mass_kg > 0.0:
            j7_id = self.model.getJointId("J7")
            com = np.asarray(payload_com_link7_m, dtype=float)
            inertia = pin.Inertia(float(payload_mass_kg), com, np.eye(3) * 1e-4)
            self.model.appendBodyToJoint(j7_id, inertia, pin.SE3.Identity())

        link7_id = self.model.getFrameId("Link7")
        link7_frame = self.model.frames[link7_id]
        tcp_rot = pin.rpy.rpyToMatrix(*[float(v) for v in tcp_offset_rpy_rad])
        tcp_xyz = np.asarray(tcp_offset_xyz_m, dtype=float)
        tcp_placement = link7_frame.placement * pin.SE3(tcp_rot, tcp_xyz)
        self.model.addFrame(
            pin.Frame("tcp", link7_frame.parentJoint, link7_id, tcp_placement, pin.FrameType.OP_FRAME)
        )

        self.data = self.model.createData()
        self.solver = solver
        self.lower_limits = np.array(self.model.lowerPositionLimit, dtype=float)
        self.upper_limits = np.array(self.model.upperPositionLimit, dtype=float)
        self._frame_ids = {
            name: self.model.getFrameId(name)
            for name in LINK_NAMES
            if self.model.existFrame(name)
        }
        self._config_limit = ConfigurationLimit(self.model, config_limit_gain=0.5)

    @classmethod
    def from_config(cls, cfg: ArmConfig) -> "ArmKinematics":
        return cls(
            cfg.urdf,
            payload_mass_kg=cfg.payload.mass_kg if cfg.gripper.enabled else 0.0,
            payload_com_link7_m=cfg.payload.com_link7_m,
            tcp_offset_xyz_m=cfg.tcp_offset_xyz_m if cfg.gripper.enabled else (0.0, 0.0, 0.0),
            tcp_offset_rpy_rad=cfg.tcp_offset_rpy_rad if cfg.gripper.enabled else (0.0, 0.0, 0.0),
        )

    def clamp_q(self, q: Sequence[float], margin: float = 0.0) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        return np.clip(arr, self.lower_limits + margin, self.upper_limits - margin)

    def fk(self, q: Sequence[float], frame: str = "tcp") -> FKResult:
        q_arr = np.asarray(q, dtype=float)
        pin.forwardKinematics(self.model, self.data, q_arr)
        pin.updateFramePlacements(self.model, self.data)
        fid = self.model.getFrameId(frame)
        oMf = self.data.oMf[fid]
        pos = np.array(oMf.translation, dtype=float)
        rot = np.array(oMf.rotation, dtype=float)
        rpy = np.array(pin.rpy.matrixToRpy(rot), dtype=float)
        links = {
            name: [float(v) for v in self.data.oMf[idx].translation]
            for name, idx in self._frame_ids.items()
        }
        return FKResult(frame=frame, position=pos, rotation=rot, rpy=rpy, link_positions=links)

    def gravity_torque(self, q: Sequence[float]) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float)
        return np.array(pin.computeGeneralizedGravity(self.model, self.data, q_arr), dtype=float)

    @staticmethod
    def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
        return np.array(pin.rpy.rpyToMatrix(float(rpy[0]), float(rpy[1]), float(rpy[2])), dtype=float)

    @staticmethod
    def orientation_error_rad(target_rot: np.ndarray, actual_rot: np.ndarray) -> float:
        err = pin.log3(target_rot @ actual_rot.T)
        return float(np.linalg.norm(err))

    def solve_ik_step(
        self,
        q_current: Sequence[float],
        target_pos: Sequence[float],
        target_rot: np.ndarray,
        dt: float = 0.01,
        *,
        frame: str = "tcp",
        position_cost: float = 1.0,
        orientation_cost: float = 0.4,
        posture_cost: float = 1e-2,
        damping: float = 1e-2,
        q_posture: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Compute one differential Pink QP IK step, safely respecting URDF joint limits."""
        # Clamp seed strictly inside URDF bounds so Pink's QP stays feasible even if
        # a parked physical joint starts slightly past a soft zero limit (e.g. J4 ~ -4 deg).
        q_seed = self.clamp_q(q_current, margin=1e-4)
        cfg = pink.Configuration(self.model, self.data, q_seed)

        frame_task = FrameTask(
            frame,
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            lm_damping=damping,
        )
        frame_task.set_target(
            pin.SE3(np.asarray(target_rot, dtype=float), np.asarray(target_pos, dtype=float))
        )

        posture_task = PostureTask(cost=posture_cost)
        posture_ref = q_seed if q_posture is None else self.clamp_q(q_posture, margin=1e-4)
        posture_task.set_target(posture_ref)

        velocity = pink.solve_ik(
            cfg,
            [frame_task, posture_task],
            dt,
            solver=self.solver,
            damping=damping,
            limits=[self._config_limit],
        )
        cfg.integrate_inplace(velocity, dt)
        return self.clamp_q(cfg.q)

    def solve_ik(
        self,
        q_seed: Sequence[float],
        target_pos: Sequence[float],
        target_rot: np.ndarray | None = None,
        *,
        frame: str = "tcp",
        max_iters: int = 80,
        pos_tol_m: float = 1e-3,
        rot_tol_deg: float = 0.5,
        dt: float = 0.05,
        position_cost: float = 1.0,
        orientation_cost: float = 0.4,
    ) -> IKResult:
        """Iteratively solve absolute Cartesian pose IK using Pink."""
        q = self.clamp_q(q_seed, margin=1e-4)
        start_fk = self.fk(q, frame=frame)
        tgt_pos = np.asarray(target_pos, dtype=float)
        tgt_rot = start_fk.rotation if target_rot is None else np.asarray(target_rot, dtype=float)

        converged = False
        pos_err = float("inf")
        rot_err_deg = float("inf")
        iters = 0

        for it in range(1, max_iters + 1):
            iters = it
            q = self.solve_ik_step(
                q,
                tgt_pos,
                tgt_rot,
                dt=dt,
                frame=frame,
                position_cost=position_cost,
                orientation_cost=orientation_cost,
                posture_cost=1e-3,
                damping=1e-3,
                q_posture=q_seed,
            )
            cur = self.fk(q, frame=frame)
            pos_err = float(np.linalg.norm(tgt_pos - cur.position))
            rot_err_deg = math.degrees(self.orientation_error_rad(tgt_rot, cur.rotation))
            if pos_err <= pos_tol_m and rot_err_deg <= rot_tol_deg:
                converged = True
                return IKResult(q=q, converged=True, position_error_m=pos_err,
                                orientation_error_deg=rot_err_deg, iterations=iters, fk=cur)

        cur = self.fk(q, frame=frame)
        return IKResult(
            q=q,
            converged=converged,
            position_error_m=pos_err,
            orientation_error_deg=rot_err_deg,
            iterations=iters,
            fk=cur,
        )
