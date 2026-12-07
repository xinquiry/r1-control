"""FastAPI + WebSocket local server for multi-arm + Dex1 keyboard/mouse teleop."""

from __future__ import annotations

import asyncio
import math
import tarfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..camera import CameraManager
from ..config import repo_root
from ..controller import ControlMode
from ..gamepad import HostGamepadService
from ..manager import ArmManager
from ..policy import Pi05PolicyRunner
from ..poses import PoseStore
from ..recording import LeRobotDatasetStore, TrajectoryPlayer, TrajectoryRecorder
from ..vlm_agent import VlmAgentRunner

WEB_DIST_DIR = repo_root() / "web" / "dist"

MESH_PREFIXES = {
    "left": "R1_Robotic_Arm_L_V1.1-1126/R1_Robotic_Arm_L_V1.1-1126/meshes",
    "right": "R1_Robotic_Arm_R_V1.2-1023/R1_Robotic_Arm_V1.2/R1_Robotic_Arm/meshes",
}
ALLOWED_MESH_LINKS = {"base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6", "Link7"}
ALLOWED_DEX1_MESHES = {
    "base_link",
    "Link1_1",
    "Link1_2",
    "Link1_3",
    "Link2_1",
    "Link2_2",
    "Link2_3",
}


@lru_cache(maxsize=16)
def _load_dex1_stl(part: str) -> bytes | None:
    path = repo_root() / "third_party" / "dex1_1_service" / "urdf" / "meshes" / f"{part}.STL"
    return path.read_bytes() if path.is_file() else None


@lru_cache(maxsize=32)
def _load_stl_from_tar(tar_path_str: str, side: str, link: str) -> bytes | None:
    tar_path = Path(tar_path_str)
    if not tar_path.is_file():
        return None
    member = f"{MESH_PREFIXES[side]}/{link}.STL"
    with tarfile.open(tar_path, "r:gz") as tf:
        try:
            f = tf.extractfile(member)
        except KeyError:
            return None
        return f.read() if f is not None else None


class ModeRequest(BaseModel):
    mode: Literal["idle", "hold", "joint", "cartesian", "guide", "settling"]


class SavePoseRequest(BaseModel):
    name: str = Field(..., min_length=1)


class RestorePoseRequest(BaseModel):
    target: str
    restore_gripper: bool = True
    settle_and_disconnect: bool = False


class JointTargetRequest(BaseModel):
    q_rad: list[float] | None = None
    q_deg: list[float] | None = None


class CartesianTargetRequest(BaseModel):
    xyz_m: list[float] = Field(..., min_length=3, max_length=3)
    rpy_deg: list[float] | None = Field(default=None, min_length=3, max_length=3)
    rpy_rad: list[float] | None = Field(default=None, min_length=3, max_length=3)


class CartesianDeltaRequest(BaseModel):
    dxyz_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    drpy_deg: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3
    )
    frame: Literal["base", "tcp", "gripper"] = "base"


class GripperRequest(BaseModel):
    opening: float | None = Field(default=None, ge=0.0, le=1.0)
    force_scale: float | None = Field(default=None, ge=0.25, le=1.0)
    stop: bool = False


class TuningRequest(BaseModel):
    speed_scale: float | None = Field(default=None, ge=0.05, le=1.0)
    gravity_comp: bool | None = None
    gravity_scale: float | None = Field(default=None, ge=0.0, le=1.5)
    base_yaw_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    operator_yaw_deg: float | None = Field(default=None, ge=-180.0, le=180.0)


class GamepadBindRequest(BaseModel):
    arm: str | None = None
    unbind: bool = False
    require_deadman: bool | None = None


class BackendModeRequest(BaseModel):
    mode: Literal["sim", "hardware"]


class RecordStartRequest(BaseModel):
    arm: str
    task: str = ""
    record_video: bool = True


class RecordStopRequest(BaseModel):
    discard: bool = False


class RecordConfigRequest(BaseModel):
    task: str | None = None
    record_video: bool | None = None


class RecordToggleRequest(BaseModel):
    arm: str
    discard: bool = False


class PlaybackStartRequest(BaseModel):
    arm: str | None = None
    speed: float = Field(default=1.0, ge=0.2, le=2.0)
    loop: bool = False


class PlaybackControlRequest(BaseModel):
    action: Literal["pause", "resume", "stop", "options"]
    speed: float | None = Field(default=None, ge=0.2, le=2.0)
    loop: bool | None = None


class PolicyHealthRequest(BaseModel):
    policy_url: str | None = None


class PolicyStartRequest(BaseModel):
    arm: str
    model_label: str | None = None
    prompt: str | None = None
    policy_url: str | None = None
    exec_steps: int = Field(default=28, ge=1, le=50)
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)
    max_duration_s: float = Field(default=80.0, ge=5.0, le=300.0)
    max_jump_rad: float = Field(default=0.50, ge=0.1, le=2.0)
    fps: float = Field(default=30.0, ge=5.0, le=60.0)
    reset_home: bool = True
    record_video: bool = True


class VlmHealthRequest(BaseModel):
    base_url: str | None = None
    model: str | None = None


class VlmStartRequest(BaseModel):
    arm: str
    prompt: str | None = None
    base_url: str | None = None
    model: str | None = None
    reasoning_effort: Literal["low", "high", "xhigh", "none"] = "low"
    max_steps: int = Field(default=25, ge=1, le=80)
    max_images_in_context: int = Field(default=0, ge=0, le=16)
    initial_view: Literal["wrist", "multi_view"] = "wrist"
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    record_video: bool = True


def _get_arm_or_404(manager: ArmManager, name: str):
    try:
        return manager.get(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _resolve_rpy_rad(req: CartesianTargetRequest) -> list[float] | None:
    if req.rpy_rad is not None:
        return req.rpy_rad
    if req.rpy_deg is not None:
        return [math.radians(v) for v in req.rpy_deg]
    return None


def create_app(manager: ArmManager, *, local_server_url: str = "http://127.0.0.1:8090") -> FastAPI:
    cameras = CameraManager(manager.config, mock=manager.mock)
    poses = PoseStore(manager.config.poses_file)
    rec_store = LeRobotDatasetStore(manager.config.recordings_dir, default_fps=30)
    recorder = TrajectoryRecorder(manager, cameras, rec_store, poses=poses, fps=30)
    player = TrajectoryPlayer(manager, rec_store)
    policy = Pi05PolicyRunner(manager, cameras, poses=poses, recorder=recorder)
    vlm_agent = VlmAgentRunner(
        manager,
        cameras,
        local_server_url=local_server_url,
        recorder=recorder,
    )
    host_gamepad = HostGamepadService(manager, recorder=recorder)

    def _auto_save_last(ctrl) -> None:
        snap = ctrl.current_pose_snapshot()
        if snap and snap["is_active_foc"]:
            poses.save_pose(
                ctrl.name,
                kind="last",
                q_rad=snap["q_rad"],
                tcp_xyz_m=snap["tcp_xyz_m"],
                gripper_opening=snap["gripper_opening"],
            )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        host_gamepad.start()
        try:
            yield
        finally:
            vlm_agent.stop()
            policy.stop()
            player.stop()
            recorder.stop(discard=True)
            host_gamepad.stop()
            cameras.close_all()
            for ctrl in manager.arms.values():
                if ctrl.is_connected:
                    _auto_save_last(ctrl)
            manager.close_all(graceful=True)

    app = FastAPI(title="R1-7A Control Server", version="0.2.0", lifespan=lifespan)

    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="web-assets")

    @app.get("/")
    async def index():
        index_html = WEB_DIST_DIR / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return HTMLResponse(
            "<h2>R1-7A Control Studio frontend not built yet.</h2>"
            "<p>Run <code>./scripts/build_web.sh</code> or <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code>.</p>",
            status_code=200,
        )

    @app.get("/api/meshes/dex1/{part}.stl")
    async def get_dex1_mesh(part: str):
        if part not in ALLOWED_DEX1_MESHES:
            raise HTTPException(status_code=404, detail=f"Unknown Dex1 mesh '{part}'")
        data = await asyncio.to_thread(_load_dex1_stl, part)
        if not data:
            raise HTTPException(
                status_code=404,
                detail="Dex1 STL mesh not found (initialize third_party/dex1_1_service submodule)",
            )
        return Response(
            content=data,
            media_type="model/stl",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/meshes/{side}/{link}.stl")
    async def get_mesh(side: Literal["left", "right"], link: str):
        if link not in ALLOWED_MESH_LINKS:
            raise HTTPException(status_code=404, detail=f"Unknown link mesh '{link}'")
        tar_path = manager.config.sdk_dir / "urdf" / "URDF_R1-7A.tar.gz"
        data = await asyncio.to_thread(_load_stl_from_tar, str(tar_path), side, link)
        if not data:
            raise HTTPException(
                status_code=404,
                detail=f"STL mesh not found in {tar_path} (initialize third_party/r1-7a_sdk submodule)",
            )
        return Response(
            content=data,
            media_type="model/stl",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/cameras")
    async def list_cameras():
        return {"cameras": cameras.list_info()}

    @app.get("/api/cameras/{name}/snapshot")
    async def camera_snapshot(name: str):
        try:
            cam = cameras.get(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        jpg = await asyncio.to_thread(cam.get_frame, 2.5)
        if not jpg:
            raise HTTPException(
                status_code=503, detail=cam.info().get("error") or "No frame available"
            )
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/cameras/{name}/stream")
    async def camera_stream(name: str):
        try:
            cam = cameras.get(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not cam.exists:
            raise HTTPException(status_code=503, detail=f"Camera device missing: {cam.device}")
        return StreamingResponse(
            cam.mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/cameras/{name}/depth/snapshot")
    async def camera_depth_snapshot(name: str, overlay_grid: bool = False):
        try:
            cam = cameras.get(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not cam.depth_exists:
            raise HTTPException(
                status_code=404, detail=f"Depth stream not available for camera '{name}'"
            )
        jpg = await asyncio.to_thread(
            cam.get_depth_colormap_frame, 2.5, overlay_grid=overlay_grid
        )
        if not jpg:
            raise HTTPException(
                status_code=503,
                detail=cam.info().get("depth_error") or "No depth frame available",
            )
        return Response(content=jpg, media_type="image/jpeg")

    @app.get("/api/cameras/{name}/depth/stream")
    async def camera_depth_stream(name: str):
        try:
            cam = cameras.get(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not cam.depth_exists:
            raise HTTPException(
                status_code=404, detail=f"Depth stream not available for camera '{name}'"
            )
        return StreamingResponse(
            cam.depth_mjpeg_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.get("/api/cameras/{name}/depth/summary")
    async def camera_depth_summary(name: str, points: str | None = None):
        try:
            cam = cameras.get(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not cam.depth_exists:
            raise HTTPException(
                status_code=404, detail=f"Depth stream not available for camera '{name}'"
            )
        parsed_pts: list[tuple[float, float]] | None = None
        if points:
            parsed_pts = []
            for item in points.split(";"):
                item = item.strip()
                if not item:
                    continue
                parts = item.split(",")
                if len(parts) != 2:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid point '{item}', expected 'u,v'"
                    )
                try:
                    parsed_pts.append((float(parts[0]), float(parts[1])))
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422, detail=f"Invalid float in point '{item}'"
                    ) from exc
        summary = await asyncio.to_thread(cam.get_depth_summary, points=parsed_pts, timeout_s=2.5)
        if summary is None:
            raise HTTPException(
                status_code=503,
                detail=cam.info().get("depth_error") or "No depth frame available",
            )
        return {"name": name, "depth_supported": True, **summary}

    @app.get("/api/arms")
    async def list_arms():
        return {
            "mock": manager.mock,
            "native_available": manager.native_available,
            "arms": manager.list_states(),
        }

    @app.post("/api/system/backend")
    async def switch_backend(req: BackendModeRequest):
        target_mock = req.mode == "sim"
        try:
            vlm_agent.stop()
            policy.stop()
            player.stop()
            recorder.stop(discard=True)
            host_gamepad.configure(unbind=True)
            for ctrl in manager.arms.values():
                if ctrl.is_connected:
                    _auto_save_last(ctrl)
            arms_state = await asyncio.to_thread(manager.set_mock, target_mock)
            cameras.set_mock(target_mock)
            return {
                "mock": manager.mock,
                "native_available": manager.native_available,
                "arms": arms_state,
                "cameras": cameras.list_info(),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/connect")
    async def connect_arm(name: str):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return await asyncio.to_thread(ctrl.connect)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/disconnect")
    async def disconnect_arm(name: str):
        ctrl = _get_arm_or_404(manager, name)
        if vlm_agent.state_dict()["arm"] == name:
            vlm_agent.stop()
        if policy.state_dict()["arm"] == name:
            policy.stop()
        if player.state_dict()["arm"] == name:
            player.stop()
        if recorder.state_dict()["arm"] == name:
            recorder.stop(discard=True)
        _auto_save_last(ctrl)
        await asyncio.to_thread(ctrl.disconnect)
        return ctrl.state_dict()

    @app.get("/api/arms/{name}/poses")
    async def list_poses(name: str):
        _get_arm_or_404(manager, name)
        return poses.list_poses(name)

    @app.post("/api/arms/{name}/poses")
    async def save_pose(name: str, req: SavePoseRequest):
        ctrl = _get_arm_or_404(manager, name)
        snap = ctrl.current_pose_snapshot()
        if not ctrl.is_connected or snap is None:
            raise HTTPException(status_code=400, detail=f"{name}: connect arm before saving pose")
        try:
            return poses.save_pose(
                name,
                kind="custom",
                name=req.name,
                q_rad=snap["q_rad"],
                tcp_xyz_m=snap["tcp_xyz_m"],
                gripper_opening=snap["gripper_opening"],
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/arms/{name}/poses/{target}")
    async def delete_pose(name: str, target: str):
        _get_arm_or_404(manager, name)
        try:
            return poses.delete_pose(name, target)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/poses/restore")
    async def restore_pose(name: str, req: RestorePoseRequest):
        ctrl = _get_arm_or_404(manager, name)
        if req.target == "home":
            if req.settle_and_disconnect:
                _auto_save_last(ctrl)
            try:
                return ctrl.go_home(settle_and_disconnect=req.settle_and_disconnect)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        pose = poses.get_pose(name, req.target)
        if pose is None:
            raise HTTPException(
                status_code=404, detail=f"{name}: saved pose '{req.target}' not found"
            )
        try:
            return ctrl.move_to_joint_pose(
                pose.q_rad,
                gripper_opening=pose.gripper_opening if req.restore_gripper else None,
                settle_after=req.settle_and_disconnect,
                disconnect_after=req.settle_and_disconnect,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/mode")
    async def set_mode(name: str, req: ModeRequest):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return ctrl.set_mode(ControlMode(req.mode))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/home")
    async def go_home(name: str):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return ctrl.go_home()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/joints")
    async def set_joints(name: str, req: JointTargetRequest):
        ctrl = _get_arm_or_404(manager, name)
        if req.q_rad is not None:
            q = req.q_rad
        elif req.q_deg is not None:
            q = [math.radians(v) for v in req.q_deg]
        else:
            raise HTTPException(status_code=422, detail="Provide q_rad or q_deg")
        try:
            return ctrl.set_joint_target(q)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/cartesian")
    async def set_cartesian(name: str, req: CartesianTargetRequest):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return ctrl.set_cartesian_target(req.xyz_m, _resolve_rpy_rad(req))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/cartesian/delta")
    async def jog_cartesian_delta(name: str, req: CartesianDeltaRequest):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return ctrl.jog_cartesian_delta(
                req.dxyz_m,
                [math.radians(v) for v in req.drpy_deg],
                frame=req.frame,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/ik/preview")
    async def preview_ik(name: str, req: CartesianTargetRequest):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return await asyncio.to_thread(ctrl.preview_ik, req.xyz_m, _resolve_rpy_rad(req))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/gripper")
    async def set_gripper(name: str, req: GripperRequest):
        ctrl = _get_arm_or_404(manager, name)
        try:
            if req.force_scale is not None:
                ctrl.set_gripper_force(req.force_scale)
            if req.stop:
                return ctrl.stop_gripper()
            if req.opening is not None:
                return ctrl.set_gripper_opening(req.opening)
            if req.force_scale is not None:
                return ctrl.state_dict()
            raise ValueError("Provide opening (0..1), force_scale (0.25..1.0), or stop=true")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/arms/{name}/tuning")
    async def set_tuning(name: str, req: TuningRequest):
        ctrl = _get_arm_or_404(manager, name)
        if req.speed_scale is not None:
            ctrl.set_speed_scale(req.speed_scale)
        if req.gravity_comp is not None or req.gravity_scale is not None:
            current_grav = ctrl.state_dict()["gravity_comp"]
            ctrl.set_gravity_comp(
                current_grav if req.gravity_comp is None else req.gravity_comp,
                req.gravity_scale,
            )
        if req.base_yaw_deg is not None:
            ctrl.set_base_yaw(req.base_yaw_deg)
        if req.operator_yaw_deg is not None:
            ctrl.set_operator_yaw(req.operator_yaw_deg)
        return ctrl.state_dict()

    @app.post("/api/arms/{name}/clear-faults")
    async def clear_faults(name: str):
        ctrl = _get_arm_or_404(manager, name)
        try:
            return ctrl.clear_faults()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/gamepad")
    async def get_gamepad():
        return host_gamepad.state_dict()

    @app.post("/api/gamepad/bind")
    async def bind_gamepad(req: GamepadBindRequest):
        try:
            return host_gamepad.configure(
                arm=req.arm,
                unbind=req.unbind,
                require_deadman=req.require_deadman,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/estop")
    async def estop():
        vlm_agent.stop()
        policy.stop()
        player.stop()
        recorder.cancel_workflow()
        return {"arms": manager.estop_all("Web UI E-STOP")}

    @app.get("/api/policy/status")
    async def get_policy_status():
        return policy.state_dict()

    @app.post("/api/policy/health")
    async def check_policy_health(req: PolicyHealthRequest | None = None):
        url = req.policy_url if req is not None else None
        try:
            return await asyncio.to_thread(policy.check_health, url)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/policy/start")
    async def start_policy(req: PolicyStartRequest):
        _get_arm_or_404(manager, req.arm)
        if vlm_agent.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop VLM Agent before starting Pi0.5")
        if player.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop playback before starting Pi0.5")
        if recorder.state_dict()["recording"]:
            raise HTTPException(status_code=400, detail="Stop active recording before starting Pi0.5")
        try:
            return policy.start(
                req.arm,
                model_label=req.model_label,
                prompt=req.prompt,
                policy_url=req.policy_url,
                exec_steps=req.exec_steps,
                speed_scale=req.speed_scale,
                max_duration_s=req.max_duration_s,
                max_jump_rad=req.max_jump_rad,
                fps=req.fps,
                reset_home=req.reset_home,
                record_video=req.record_video,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/policy/stop")
    async def stop_policy():
        return await asyncio.to_thread(policy.stop)

    @app.get("/api/vlm/status")
    async def get_vlm_status():
        return vlm_agent.state_dict()

    @app.post("/api/vlm/health")
    async def check_vlm_health(req: VlmHealthRequest | None = None):
        url = req.base_url if req is not None else None
        model = req.model if req is not None else None
        try:
            return await asyncio.to_thread(vlm_agent.check_health, url, model)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/vlm/start")
    async def start_vlm(req: VlmStartRequest):
        _get_arm_or_404(manager, req.arm)
        if policy.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop Pi0.5 policy before starting VLM Agent")
        if player.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop playback before starting VLM Agent")
        if recorder.state_dict()["recording"]:
            raise HTTPException(
                status_code=400, detail="Stop active recording before starting VLM Agent"
            )
        try:
            return vlm_agent.start(
                req.arm,
                prompt=req.prompt,
                base_url=req.base_url,
                model=req.model,
                reasoning_effort=req.reasoning_effort,
                max_steps=req.max_steps,
                max_images_in_context=req.max_images_in_context,
                initial_view=req.initial_view,
                temperature=req.temperature,
                record_video=req.record_video,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/vlm/stop")
    async def stop_vlm():
        return await asyncio.to_thread(vlm_agent.stop)

    @app.get("/api/recordings")
    async def list_recordings(arm: str | None = None):
        return {
            "root": str(rec_store.root),
            "episodes": rec_store.list_episodes(arm=arm),
            "recording": recorder.state_dict(),
            "playback": player.state_dict(),
        }

    @app.post("/api/recordings/config")
    async def configure_recording(req: RecordConfigRequest):
        return recorder.set_defaults(task=req.task, record_video=req.record_video)

    @app.post("/api/recordings/toggle")
    async def toggle_recording(req: RecordToggleRequest):
        _get_arm_or_404(manager, req.arm)
        if player.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop playback before recording")
        if req.discard:
            return recorder.discard_with_homing(req.arm)
        return recorder.toggle_with_homing(req.arm)

    @app.post("/api/recordings/start")
    async def start_recording(req: RecordStartRequest):
        _get_arm_or_404(manager, req.arm)
        if player.state_dict()["active"]:
            raise HTTPException(status_code=400, detail="Stop playback before recording")
        try:
            return recorder.start(req.arm, task=req.task, record_video=req.record_video)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/recordings/stop")
    async def stop_recording(req: RecordStopRequest | None = None):
        discard = bool(req.discard) if req is not None else False
        try:
            episode = await asyncio.to_thread(recorder.stop, discard=discard)
            return {"episode": episode, "recording": recorder.state_dict()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/recordings/{episode_index}")
    async def delete_recording(episode_index: int):
        pb = player.state_dict()
        if pb["active"] and pb["episode_index"] == episode_index:
            player.stop()
        try:
            rec_store.delete_episode(episode_index)
            return {"deleted": episode_index}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/recordings/stats")
    async def get_recording_stats():
        return {"root": str(rec_store.root), "stats": rec_store.get_stats()}

    @app.get("/api/recordings/{episode_index}/video")
    async def get_recording_video(
        episode_index: int,
        camera: Literal["wrist", "scene"] | None = None,
    ):
        vid = rec_store.video_path(episode_index, camera=camera)
        if vid is None:
            raise HTTPException(status_code=404, detail="No video recorded for this episode")
        return FileResponse(vid, media_type="video/mp4")

    @app.post("/api/recordings/{episode_index}/play")
    async def play_recording(episode_index: int, req: PlaybackStartRequest | None = None):
        if recorder.state_dict()["recording"]:
            raise HTTPException(status_code=400, detail="Stop recording before playback")
        body = req or PlaybackStartRequest()
        try:
            return player.start(
                episode_index,
                arm_name=body.arm,
                speed=body.speed,
                loop=body.loop,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/recordings/playback/control")
    async def control_playback(req: PlaybackControlRequest):
        if req.action == "pause":
            return player.pause()
        if req.action == "resume":
            return player.resume()
        if req.action == "stop":
            return player.stop()
        return player.set_options(speed=req.speed, loop=req.loop)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        stop_sender = asyncio.Event()

        async def sender():
            try:
                while not stop_sender.is_set():
                    await ws.send_json(
                        {
                            "type": "state",
                            "mock": manager.mock,
                            "native_available": manager.native_available,
                            "arms": manager.list_states(),
                            "host_gamepad": host_gamepad.state_dict(),
                            "recording": recorder.state_dict(),
                            "playback": player.state_dict(),
                            "policy": policy.state_dict(),
                            "vlm": vlm_agent.state_dict(),
                        }
                    )
                    await asyncio.sleep(0.05)  # 20 Hz UI telemetry
            except Exception:
                pass

        sender_task = asyncio.create_task(sender())
        try:
            while True:
                msg = await ws.receive_json()
                msg_type = msg.get("type")
                if msg_type == "estop":
                    vlm_agent.stop()
                    policy.stop()
                    player.stop()
                    manager.estop_all("WebSocket E-STOP")
                    continue

                arm_name = msg.get("arm")
                if not arm_name or arm_name not in manager.arms:
                    continue
                ctrl = manager.arms[arm_name]
                if not ctrl.is_connected:
                    continue

                if msg_type == "twist":
                    twist = msg.get("twist", [0.0] * 6)
                    if len(twist) == 6:
                        ctrl.set_cartesian_velocity(twist)
                elif msg_type == "delta":
                    dxyz = msg.get("dxyz_m", [0.0, 0.0, 0.0])
                    drpy_deg = msg.get("drpy_deg", [0.0, 0.0, 0.0])
                    ctrl.jog_cartesian_delta(dxyz, [math.radians(v) for v in drpy_deg])
                elif msg_type == "joint_target":
                    q_deg = msg.get("q_deg")
                    if q_deg and len(q_deg) == 7 and ctrl.mode == ControlMode.JOINT:
                        ctrl.set_joint_target([math.radians(v) for v in q_deg])
                elif msg_type == "gripper":
                    if "force_scale" in msg:
                        ctrl.set_gripper_force(float(msg["force_scale"]))
                    if msg.get("stop"):
                        ctrl.stop_gripper()
                    elif "opening" in msg:
                        ctrl.set_gripper_opening(float(msg["opening"]))
        except WebSocketDisconnect:
            pass
        finally:
            stop_sender.set()
            sender_task.cancel()
            # Zero any active continuous Cartesian velocity on browser disconnect (deadman safety).
            for ctrl in manager.arms.values():
                if ctrl.is_connected and ctrl.mode == ControlMode.CARTESIAN:
                    try:
                        ctrl.set_cartesian_velocity([0.0] * 6)
                    except Exception:
                        pass

    return app
