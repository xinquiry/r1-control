"""Pinocchio + Pink forward/inverse kinematics and gravity compensation for R1-7A."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pink
import pinocchio as pin
from pink.limits import ConfigurationLimit
from pink.tasks import FrameTask, PostureTask

from .config import ArmConfig

JOINT_NAMES = ("J1", "J2", "J3", "J4", "J5", "J6", "J7")
LINK_NAMES = ("base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6", "Link7", "tcp")

# Proper SO(3) rotation (det=+1) mapping the intuitive right-handed gripper/wrist-camera frame
# (+X = forward along Dex1 fingers / TCP -Y, +Y = left in wrist image / TCP -X, +Z = up / TCP -Z)
# into the URDF `tcp` frame. Symmetric orthogonal: R == R.T == R^-1.
TCP_FROM_GRIPPER_ROT = np.array(
    [
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=float,
)


def gripper_frame_rotation(tcp_rot_in_base: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix whose columns are gripper (+X forward, +Y left, +Z up) in base_link."""
    return np.asarray(tcp_rot_in_base, dtype=float) @ TCP_FROM_GRIPPER_ROT


@dataclass(slots=True)
class FKResult:
    frame: str
    position: np.ndarray  # (3,) meters in base_link frame
    rotation: np.ndarray  # (3, 3) rotation matrix
    rpy: np.ndarray  # (3,) roll, pitch, yaw in radians
    link_positions: dict[str, list[float]]
    link_poses: dict[str, list[float]]  # [x, y, z, qx, qy, qz, qw] per link


@dataclass(slots=True)
class IKResult:
    q: np.ndarray  # (7,) radians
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
        posture_ref_rad: Sequence[float] = (0.0, 1.05, 0.35, 1.35, 0.0, 0.0, 0.0),
        position_cost: float = 1.0,
        orientation_cost: float = 0.15,
        posture_cost: float = 0.003,
        damping: float = 0.01,
        joint_limit_margin_deg: float = 1.0,
        base_yaw_deg: float = 0.0,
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
            pin.Frame(
                "tcp", link7_frame.parentJoint, link7_id, tcp_placement, pin.FrameType.OP_FRAME
            )
        )

        self.data = self.model.createData()
        self.solver = solver
        self.lower_limits = np.array(self.model.lowerPositionLimit, dtype=float)
        self.upper_limits = np.array(self.model.upperPositionLimit, dtype=float)
        margin_rad = max(0.0, math.radians(float(joint_limit_margin_deg)))
        # Keep soft limits strictly feasible (never invert bounds if a joint has narrow span).
        half_span = np.maximum(0.0, 0.5 * (self.upper_limits - self.lower_limits) - 1e-3)
        eff_margin = np.minimum(margin_rad, half_span)
        self.soft_lower_limits = self.lower_limits + eff_margin
        self.soft_upper_limits = self.upper_limits - eff_margin
        self.posture_ref = self.clamp_q(posture_ref_rad, margin=max(1e-3, margin_rad))
        self.default_position_cost = float(position_cost)
        self.default_orientation_cost = float(orientation_cost)
        self.default_posture_cost = float(posture_cost)
        self.default_damping = float(damping)
        self._frame_ids = {
            name: self.model.getFrameId(name) for name in LINK_NAMES if self.model.existFrame(name)
        }
        # Give Pink a dedicated model copy with the soft safety margin baked directly into
        # its configuration bounds so the QP redistributes velocity to free joints instead
        # of pushing into a post-clamp wall.
        self._pink_model = self.model.copy()
        self._pink_model.lowerPositionLimit = self.soft_lower_limits.copy()
        self._pink_model.upperPositionLimit = self.soft_upper_limits.copy()
        self._pink_data = self._pink_model.createData()
        self._config_limit = ConfigurationLimit(self._pink_model, config_limit_gain=0.5)
        self.base_yaw_deg = 0.0
        self._R_wb = np.eye(3, dtype=float)
        self._R_bw = np.eye(3, dtype=float)
        self.set_base_yaw(base_yaw_deg)

    def set_base_yaw(self, yaw_deg: float) -> None:
        """Set logical world-frame yaw rotation around +Z (URDF base_link -> world)."""
        self.base_yaw_deg = float(yaw_deg)
        rad = math.radians(self.base_yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        self._R_wb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        self._R_bw = self._R_wb.T

    @classmethod
    def from_config(cls, cfg: ArmConfig) -> ArmKinematics:
        return cls(
            cfg.urdf,
            payload_mass_kg=cfg.payload.mass_kg if cfg.gripper.enabled else 0.0,
            payload_com_link7_m=cfg.payload.com_link7_m,
            tcp_offset_xyz_m=cfg.tcp_offset_xyz_m if cfg.gripper.enabled else (0.0, 0.0, 0.0),
            tcp_offset_rpy_rad=cfg.tcp_offset_rpy_rad if cfg.gripper.enabled else (0.0, 0.0, 0.0),
            posture_ref_rad=cfg.ik.posture_ref_rad,
            position_cost=cfg.ik.position_cost,
            orientation_cost=cfg.ik.orientation_cost,
            posture_cost=cfg.ik.posture_cost,
            damping=cfg.ik.damping,
            joint_limit_margin_deg=cfg.joint_limit_margin_deg,
            base_yaw_deg=cfg.base_yaw_deg,
        )

    def clamp_q(self, q: Sequence[float], margin: float = 0.0) -> np.ndarray:
        arr = np.asarray(q, dtype=float)
        return np.clip(arr, self.lower_limits + margin, self.upper_limits - margin)

    def min_singular_value(self, q: Sequence[float], frame: str = "tcp") -> float:
        """Smallest singular value of the 6x7 task Jacobian (approaches 0 near singularity)."""
        q_arr = np.asarray(q, dtype=float)
        pin.computeJointJacobians(self.model, self.data, q_arr)
        pin.updateFramePlacements(self.model, self.data)
        fid = self.model.getFrameId(frame)
        jac = pin.getFrameJacobian(
            self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        svs = np.linalg.svd(jac, compute_uv=False)
        return float(svs[-1]) if len(svs) else 0.0

    def near_limits(self, q: Sequence[float], warn_deg: float = 4.0) -> list[dict]:
        """List joints within `warn_deg` of URDF lower/upper limits."""
        out: list[dict] = []
        warn_rad = math.radians(warn_deg)
        for i, val in enumerate(q):
            d_lo = float(val) - float(self.lower_limits[i])
            d_hi = float(self.upper_limits[i]) - float(val)
            if d_lo <= warn_rad:
                out.append(
                    {
                        "joint": f"J{i + 1}",
                        "side": "min",
                        "margin_deg": round(math.degrees(d_lo), 1),
                    }
                )
            elif d_hi <= warn_rad:
                out.append(
                    {
                        "joint": f"J{i + 1}",
                        "side": "max",
                        "margin_deg": round(math.degrees(d_hi), 1),
                    }
                )
        return out

    def fk(self, q: Sequence[float], frame: str = "tcp") -> FKResult:
        q_arr = np.asarray(q, dtype=float)
        pin.forwardKinematics(self.model, self.data, q_arr)
        pin.updateFramePlacements(self.model, self.data)
        fid = self.model.getFrameId(frame)
        oMf = self.data.oMf[fid]
        r_wb = self._R_wb
        pos = r_wb @ np.array(oMf.translation, dtype=float)
        rot = r_wb @ np.array(oMf.rotation, dtype=float)
        rpy = np.array(pin.rpy.matrixToRpy(rot), dtype=float)
        links = {}
        link_poses = {}
        for name, idx in self._frame_ids.items():
            pose = self.data.oMf[idx]
            w_pos = r_wb @ np.array(pose.translation, dtype=float)
            w_rot = r_wb @ np.array(pose.rotation, dtype=float)
            pos_l = [round(float(v), 5) for v in w_pos]
            quat = pin.Quaternion(w_rot).coeffs()  # [qx, qy, qz, qw]
            links[name] = pos_l
            link_poses[name] = pos_l + [round(float(v), 6) for v in quat]
        return FKResult(
            frame=frame,
            position=pos,
            rotation=rot,
            rpy=rpy,
            link_positions=links,
            link_poses=link_poses,
        )

    def gravity_torque(self, q: Sequence[float]) -> np.ndarray:
        q_arr = np.asarray(q, dtype=float)
        return np.array(pin.computeGeneralizedGravity(self.model, self.data, q_arr), dtype=float)

    @staticmethod
    def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
        return np.array(
            pin.rpy.rpyToMatrix(float(rpy[0]), float(rpy[1]), float(rpy[2])), dtype=float
        )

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
        position_cost: float | None = None,
        orientation_cost: float | None = None,
        posture_cost: float | None = None,
        damping: float | None = None,
        q_posture: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Compute one differential Pink QP IK step with fixed ergonomic nullspace anchor."""
        # Clamp seed strictly inside Pink's soft bounds so the QP stays feasible even if
        # a parked physical joint starts slightly past a soft zero limit (e.g. J4 ~ -4 deg).
        q_seed = np.clip(
            np.asarray(q_current, dtype=float),
            self.soft_lower_limits + 1e-4,
            self.soft_upper_limits - 1e-4,
        )
        cfg = pink.Configuration(self._pink_model, self._pink_data, q_seed)

        pos_c = self.default_position_cost if position_cost is None else position_cost
        ori_c = self.default_orientation_cost if orientation_cost is None else orientation_cost
        post_c = self.default_posture_cost if posture_cost is None else posture_cost
        damp = self.default_damping if damping is None else damping

        frame_task = FrameTask(
            frame,
            position_cost=pos_c,
            orientation_cost=ori_c,
            lm_damping=damp,
        )
        # Convert world-frame target into URDF base_link frame for Pink QP
        urdf_pos = self._R_bw @ np.asarray(target_pos, dtype=float)
        urdf_rot = self._R_bw @ np.asarray(target_rot, dtype=float)
        frame_task.set_target(pin.SE3(urdf_rot, urdf_pos))

        # Anchor the redundant 7th DoF (elbow swivel) to a fixed natural posture rather than
        # drifting with q_seed, keeping motions smooth and human-like.
        posture_task = PostureTask(cost=post_c)
        posture_ref = (
            self.posture_ref
            if q_posture is None
            else np.clip(
                np.asarray(q_posture, dtype=float),
                self.soft_lower_limits + 1e-4,
                self.soft_upper_limits - 1e-4,
            )
        )
        posture_task.set_target(posture_ref)

        velocity = pink.solve_ik(
            cfg,
            [frame_task, posture_task],
            dt,
            solver=self.solver,
            damping=damp,
            limits=[self._config_limit],
        )
        cfg.integrate_inplace(velocity, dt)
        return np.clip(cfg.q, self.soft_lower_limits, self.soft_upper_limits)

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
        orientation_cost: float = 0.35,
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
                return IKResult(
                    q=q,
                    converged=True,
                    position_error_m=pos_err,
                    orientation_error_deg=rot_err_deg,
                    iterations=iters,
                    fk=cur,
                )

        cur = self.fk(q, frame=frame)
        return IKResult(
            q=q,
            converged=converged,
            position_error_m=pos_err,
            orientation_error_deg=rot_err_deg,
            iterations=iters,
            fk=cur,
        )
