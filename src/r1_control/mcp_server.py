"""Model Context Protocol (MCP) server exposing R1-7A + Dex1-1 tools for VLM agents.

Supports two explicit profiles for clean Route 2 vs Route 3 ablations:
- ``route2`` (default): Pure VLM Tool Calling (Robot-Use Agent / RUA) — deterministic
  perception, kinematics/Cartesian/gripper/pose primitives, trajectory recording, and
  safety guards. Strictly excludes System 1 VLA policy execution tools.
- ``route3``: Layered System 2 + System 1 hybrid — exposes the exact same ``route2``
  base toolset plus System 1 VLA micro-skill orchestration tools (``get_vla_status``,
  ``run_vla_skill``, ``stop_vla_skill``).

Design highlights learned from real-robot R1-7A VLM rollouts:
- Connects over HTTP to the running ``r1 serve`` instance (zero serial contention;
  the Web UI stays live as a 3D monitor and hardware E-STOP kill-switch).
- Inline post-action visual feedback (``observe="wrist" | "scene" | "multi_view" | "none"``)
  eliminates separate ``move -> capture -> read`` round-trips, cutting closed-loop LLM
  turns by >60%.
- Dual coordinate frames on ``move_tcp_delta`` and ``move_tcp_waypoints``:
  ``frame="base"`` (tabletop world frame) and ``frame="gripper"`` (right-handed
  finger/wrist-camera frame: +X forward along fingers, +Y left, +Z up).
- Compliant soft-object grasp telemetry (``grasp_feedback`` with before/after torque
  delta and ``contact_suspected``) so thin/deformable labware (e.g. plastic droppers)
  is not misclassified as a missed grasp.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from typing import Any, Literal

import cv2
import httpx
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent

from .kinematics import ArmKinematics, gripper_frame_rotation

MCPProfile = Literal["route2", "route3"]
MotionFrame = Literal["base", "gripper"]
ObserveMode = Literal["wrist", "scene", "multi_view", "none"]

PROTOCOL_VERSIONS: dict[str, str] = {
    "route2": "r1-mcp-route2-v1",
    "route3": "r1-mcp-route3-v1",
}

MAX_DELTA_TRANSLATION_M = 0.12
MAX_DELTA_ROTATION_DEG = 30.0
MAX_ABS_STEP_M = 0.35
MAX_WAYPOINTS_PER_CALL = 5
MIN_SAFE_Z_M = -0.05
POST_MOTION_SETTLE_S = 0.12

_ROUTE2_INSTRUCTIONS = """\
You are controlling a Unitree R1-7A 7-DoF robotic arm with a Dex1-1 parallel gripper via
pure VLM tool calling (Protocol: r1-mcp-route2-v1, NO learned VLA policy tools).

Coordinate frames (both right-handed, meters & degrees, +X forward, +Y left, +Z up):
- `frame="base"` (`base_link` tabletop frame):
  +X forward along table, +Y left of +X, +Z vertically up (tabletop ~ z=0, hard floor z >= -0.05 m).
- `frame="gripper"` (finger / wrist-camera semantic frame):
  +X forward straight along the Dex1-1 fingers toward the object at the crosshair,
  +Y left in the wrist camera view, +Z up in the wrist camera view.
  Use `frame="gripper"` for close-range eye-in-hand visual servoing & final approach;
  use `frame="base"` for table-aligned lifting (+Z), lateral sweeping, and absolute placement.

Recommended closed-loop Route 2 manipulation workflow:
1. Call `list_arms()` (and `get_robot_state(arm)` if needed) to inspect connected arms,
   cameras, current TCP pose, and `gripper_axes_in_base`.
2. Capture initial view: call `capture_multi_view(arm)` if a third-person scene RGB-D camera
   is available, or `capture_camera(arm)` for wrist-only eye-in-hand alignment.
   For exact metric depth on a scene camera, pass normalized `sample_points=[[u, v], ...]`
   (using the 0.33 / 0.67 grid ticks) to `capture_scene_camera`.
3. Move efficiently:
   - `move_tcp_delta`, `move_tcp_pose`, `move_tcp_waypoints`, `set_gripper`, and `go_to_pose`
     ALL default to `observe="wrist"` and automatically return the post-action image inline —
     do NOT call `capture_camera` redundantly after a motion/gripper call unless you passed
     `observe="none"` or want a fresh view.
   - Prefer `observe="wrist"` during step-by-step alignment and grasping (keeps context compact
     and avoids angled third-person left/right sign confusion); only request `observe="multi_view"`
     occasionally when you need a global scene check.
   - Use `move_tcp_waypoints` (up to 5 segments) for safe multi-segment transit (e.g., lift ->
     translate -> descend) in a single turn; use single `move_tcp_delta(..., frame="gripper")`
     steps for fine millimeter visual alignment.
   - Align laterally (`dy_m`, `dz_m`) BEFORE advancing along the fingers (`dx_m`) to avoid
     sweeping sideways into delicate labware.
4. Grasp verification: after `set_gripper(arm, 0.0, force_scale=0.5)`, inspect BOTH the
   returned wrist image AND `grasp_feedback` (`grasping`, `contact_suspected`, `delta_tau_nm`,
   `opening_after`). Thin/soft objects (e.g. plastic pipette bulbs) may compress to small
   openings with `grasping=false` while still showing strong torque resistance (`delta_tau_nm`)
   and clear visual pinch between the pads.
5. Bookmark verified stations with `save_pose(arm, name)` and return smoothly via `go_to_pose`.
6. On any unexpected collision, fault, or hazard, call `emergency_stop()` immediately.
"""

_ROUTE3_ADDENDUM = """\

System 1 VLA Micro-Skill Extension (Protocol: r1-mcp-route3-v1):
- You also have access to high-frequency (30 Hz) learned VLA skills (`get_vla_status`,
  `run_vla_skill`, `stop_vla_skill`) for contact-rich or repetitive tasks.
- Always position the arm into the skill's expected starting posture (e.g. `go_to_pose(arm, "ready")`)
  before calling `run_vla_skill`, and visually verify the returned end-state image afterward;
  if the VLA skill stalls or misses, fall back to deterministic `move_tcp_delta` / `set_gripper`.
"""


def _overlay_servoing_grid(jpg_bytes: bytes) -> tuple[bytes, int, int]:
    """Overlay a 3x3 visual-servoing grid with normalized (0.33 / 0.67) ticks + center crosshair."""
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jpg_bytes, 0, 0
    h, w = bgr.shape[:2]

    grid_color = (220, 220, 220)
    tick_color = (255, 220, 40)
    for frac, label in ((1 / 3, "0.33"), (2 / 3, "0.67")):
        x = int(round(w * frac))
        y = int(round(h * frac))
        cv2.line(bgr, (x, 0), (x, h), grid_color, 1, cv2.LINE_AA)
        cv2.line(bgr, (0, y), (w, y), grid_color, 1, cv2.LINE_AA)
        cv2.putText(
            bgr,
            f"u={label}",
            (min(w - 58, x + 4), 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            tick_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            bgr,
            f"v={label}",
            (4, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            tick_color,
            1,
            cv2.LINE_AA,
        )

    cx, cy = w // 2, h // 2
    cv2.circle(bgr, (cx, cy), 18, tick_color, 1, cv2.LINE_AA)
    cv2.line(bgr, (cx - 26, cy), (cx + 26, cy), tick_color, 1, cv2.LINE_AA)
    cv2.line(bgr, (cx, cy - 26), (cx, cy + 26), tick_color, 1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return (encoded.tobytes() if ok else jpg_bytes), w, h


def _image_dimensions(jpg_bytes: bytes) -> tuple[int, int]:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0, 0
    h, w = bgr.shape[:2]
    return w, h


def _gripper_axes_from_rpy_deg(rpy_deg: list[float] | None) -> dict[str, list[float]] | None:
    """Compute intuitive gripper axes (+X forward, +Y left, +Z up) expressed in base_link."""
    if not rpy_deg or len(rpy_deg) != 3:
        return None
    r_tcp = ArmKinematics.rpy_to_matrix([math.radians(float(v)) for v in rpy_deg])
    r_grip = gripper_frame_rotation(r_tcp)
    return {
        "forward": [round(float(v), 3) for v in r_grip[:, 0]],
        "left": [round(float(v), 3) for v in r_grip[:, 1]],
        "up": [round(float(v), 3) for v in r_grip[:, 2]],
    }


def _delta_to_base(
    dxyz_m: tuple[float, float, float],
    rpy_deg: list[float] | None,
    frame: MotionFrame,
) -> list[float]:
    if frame == "base":
        return [float(dxyz_m[0]), float(dxyz_m[1]), float(dxyz_m[2])]
    if not rpy_deg or len(rpy_deg) != 3:
        raise ToolError("Cannot transform frame='gripper' delta: current tcp_rpy_deg unavailable.")
    r_tcp = ArmKinematics.rpy_to_matrix([math.radians(float(v)) for v in rpy_deg])
    r_grip = gripper_frame_rotation(r_tcp)
    dv_base = r_grip @ np.asarray(dxyz_m, dtype=float)
    return [float(dv_base[0]), float(dv_base[1]), float(dv_base[2])]


def _compact_arm_state(
    arm_state: dict[str, Any],
    *,
    camera_info: dict[str, Any] | None = None,
    recording: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Condense full telemetry into a token-efficient dictionary for VLM reasoning."""
    tcp = arm_state.get("tcp") or {}
    rpy_deg = tcp.get("rpy_deg")
    grip = arm_state.get("gripper")
    safety = arm_state.get("safety") or {}
    has_rgb = bool(camera_info and camera_info.get("exists"))

    out: dict[str, Any] = {
        "arm": arm_state.get("name"),
        "side": arm_state.get("side"),
        "backend": "simulation" if arm_state.get("mock") else "hardware",
        "connected": bool(arm_state.get("connected")),
        "mode": arm_state.get("mode"),
        "fault": arm_state.get("fault"),
        "motion_active": bool(arm_state.get("motion_active", False)),
        "tcp_xyz_m": tcp.get("xyz_m"),
        "tcp_rpy_deg": rpy_deg,
        "gripper_axes_in_base": _gripper_axes_from_rpy_deg(rpy_deg),
        "joints_deg": [j["q_deg"] for j in arm_state.get("joints", [])],
        "safety": {
            "near_singularity": bool(safety.get("near_singularity", False)),
            "min_singular_value": safety.get("min_singular_value"),
            "near_limits": safety.get("near_limits", []),
            "workspace_clamped": bool(safety.get("workspace_clamped", False)),
            "floor_clamped": bool(safety.get("floor_clamped", False)),
            "min_z_m": safety.get("min_z_m", MIN_SAFE_Z_M),
        },
        "capabilities": {
            "rgb_camera": has_rgb,
            "depth_supported": False,
            "gripper_force_feedback": bool(grip and grip.get("detected")),
            "trajectory_recording": True,
        },
    }
    if grip is not None:
        out["gripper"] = {
            "detected": bool(grip.get("detected")),
            "opening": grip.get("opening"),
            "goal_opening": grip.get("goal_opening"),
            "force_scale": grip.get("force_scale"),
            "grasping": bool(grip.get("grasping", False)),
            "torque_limited": bool(grip.get("torque_limited", False)),
            "tau_nm": grip.get("tau_nm"),
            "temp_c": grip.get("temp_c"),
            "fault": grip.get("fault"),
        }
    if recording is not None:
        out["recording"] = {
            "active": bool(recording.get("recording", False)),
            "arm": recording.get("arm"),
            "frames": recording.get("frames", 0),
            "duration_s": recording.get("duration_s", 0.0),
        }
    return out


class R1ApiClient:
    """Thin synchronous HTTP bridge to a running `r1 serve` instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8090",
        *,
        client: httpx.Client | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_s)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ToolError(
                f"Cannot reach R1 control server at {self.base_url} ({exc}). "
                "Ensure `r1 serve` is running."
            ) from exc
        if resp.status_code >= 400:
            detail = resp.text
            try:
                body = resp.json()
                if isinstance(body, dict) and "detail" in body:
                    detail = str(body["detail"])
            except Exception:
                pass
            raise ToolError(f"R1 server error ({resp.status_code}): {detail}")
        return resp

    def get_json(self, path: str) -> Any:
        return self._request("GET", path).json()

    def post_json(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        return self._request("POST", path, json=payload).json()

    def get_bytes(self, path: str) -> bytes:
        return self._request("GET", path).content

    def get_arm(self, arm: str) -> tuple[dict[str, Any], bool]:
        data = self.get_json("/api/arms")
        arms = data.get("arms", {})
        if arm not in arms:
            raise ToolError(f"Unknown arm '{arm}'. Available: {sorted(arms)}")
        return arms[arm], bool(data.get("mock", True))

    def get_camera_info(self, arm: str) -> dict[str, Any] | None:
        cams = self.get_json("/api/cameras").get("cameras", {})
        return cams.get(arm)

    def wait_cartesian_settled(
        self,
        arm: str,
        target_xyz: list[float],
        *,
        timeout_s: float = 4.5,
        pos_tol_m: float = 0.0025,
        rot_tol_deg: float = 1.5,
    ) -> tuple[dict[str, Any], bool]:
        """Wait until both TCP position AND orientation converge to controller target or settle."""
        # Give the 100 Hz control loop a brief head start so small steps / pure rotations
        # never exit immediately on the stale pre-motion pose.
        time.sleep(0.08)
        deadline = time.monotonic() + timeout_s
        last_xyz: list[float] | None = None
        last_rot: np.ndarray | None = None
        still_count = 0
        settled = False
        state, _ = self.get_arm(arm)
        while time.monotonic() < deadline:
            state, _ = self.get_arm(arm)
            if not state.get("connected") or state.get("mode") != "cartesian":
                break
            tcp = state.get("tcp") or {}
            xyz = tcp.get("xyz_m")
            rpy = tcp.get("rpy_deg")
            tgt_xyz = tcp.get("target_xyz_m") or target_xyz
            tgt_rpy = tcp.get("target_rpy_deg")

            if xyz is not None:
                pos_err = math.dist(xyz, tgt_xyz)
                rot_err_deg = 0.0
                cur_rot: np.ndarray | None = None
                if rpy is not None and len(rpy) == 3:
                    cur_rot = ArmKinematics.rpy_to_matrix([math.radians(float(v)) for v in rpy])
                    if tgt_rpy is not None and len(tgt_rpy) == 3:
                        tgt_rot = ArmKinematics.rpy_to_matrix(
                            [math.radians(float(v)) for v in tgt_rpy]
                        )
                        rot_err_deg = math.degrees(
                            ArmKinematics.orientation_error_rad(tgt_rot, cur_rot)
                        )

                if pos_err <= pos_tol_m and rot_err_deg <= rot_tol_deg:
                    settled = True
                    break

                pos_still = last_xyz is not None and math.dist(xyz, last_xyz) < 0.0008
                rot_still = True
                if cur_rot is not None and last_rot is not None:
                    d_rot_deg = math.degrees(ArmKinematics.orientation_error_rad(cur_rot, last_rot))
                    rot_still = d_rot_deg < 0.35
                if pos_still and rot_still:
                    still_count += 1
                    if still_count >= 5:
                        settled = True
                        break
                else:
                    still_count = 0

                last_xyz = xyz
                last_rot = cur_rot
            time.sleep(0.06)
        return state, settled

    def wait_joint_motion(self, arm: str, *, timeout_s: float = 12.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        time.sleep(0.08)
        state, _ = self.get_arm(arm)
        while time.monotonic() < deadline:
            state, _ = self.get_arm(arm)
            if not state.get("connected") or state.get("mode") != "joint":
                break
            if not state.get("motion_active", False):
                break
            time.sleep(0.08)
        return state

    def wait_gripper(
        self, arm: str, target_opening: float, *, timeout_s: float = 2.6
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_open: float | None = None
        still_count = 0
        state, _ = self.get_arm(arm)
        while time.monotonic() < deadline:
            state, _ = self.get_arm(arm)
            g = state.get("gripper")
            if not g or not g.get("detected") or g.get("fault"):
                break
            if g.get("grasping"):
                break
            cur_open = float(g.get("opening", 0.0))
            if abs(cur_open - target_opening) <= 0.03:
                break
            if last_open is not None and abs(cur_open - last_open) < 0.004:
                still_count += 1
                if still_count >= 6:
                    break
            else:
                still_count = 0
            last_open = cur_open
            time.sleep(0.06)
        return state


def create_mcp_server(
    base_url: str | None = None,
    *,
    profile: MCPProfile | None = None,
    http_client: httpx.Client | None = None,
) -> MCPServer:
    """Create a configured MCPServer bridged to the running `r1 serve` HTTP API.

    Args:
        base_url: Base HTTP URL of ``r1 serve`` (defaults to ``R1_SERVER_URL`` or
            ``http://127.0.0.1:8090``).
        profile: Tool profile — ``"route2"`` (pure VLM, default) or ``"route3"``
            (VLM + System 1 VLA micro-skill orchestration). Falls back to
            ``R1_MCP_PROFILE`` env var, then ``"route2"``.
        http_client: Optional injected ``httpx.Client`` (e.g. FastAPI TestClient).
    """
    resolved_profile = (profile or os.environ.get("R1_MCP_PROFILE", "route2")).strip().lower()
    if resolved_profile not in PROTOCOL_VERSIONS:
        raise ValueError(
            f"Unsupported MCP profile '{resolved_profile}'. Expected one of {sorted(PROTOCOL_VERSIONS)}."
        )
    protocol_version = PROTOCOL_VERSIONS[resolved_profile]
    instructions = (
        _ROUTE2_INSTRUCTIONS
        if resolved_profile == "route2"
        else _ROUTE2_INSTRUCTIONS + _ROUTE3_ADDENDUM
    )

    resolved_url = base_url or os.environ.get("R1_SERVER_URL", "http://127.0.0.1:8090")
    api = R1ApiClient(resolved_url, client=http_client)
    mcp = MCPServer(
        name="r1-control",
        title=f"Unitree R1-7A Robot Control MCP ({resolved_profile})",
        description=(
            "Safe VLM manipulation, inline visual observation, and LeRobot recording tools "
            f"(profile={resolved_profile}, protocol={protocol_version})."
        ),
        instructions=instructions,
        version="0.3.0",
    )

    def _ensure_cartesian(arm: str) -> tuple[dict[str, Any], bool]:
        state, is_mock = api.get_arm(arm)
        if not state.get("connected"):
            raise ToolError(
                f"{arm} is disconnected. Call `connect_arm('{arm}')` or connect in the Web UI first."
            )
        if state.get("mode") == "fault":
            raise ToolError(f"{arm} is in FAULT state: {state.get('fault')}")
        if state.get("mode") != "cartesian":
            state = api.post_json(f"/api/arms/{arm}/mode", {"mode": "cartesian"})
        return state, is_mock

    def _capture_scene_parts(
        camera: str,
        *,
        include_depth: bool = True,
        include_depth_image: bool = True,
        overlay_grid: bool = True,
        sample_points: list[list[float]] | None = None,
    ) -> tuple[dict[str, Any], list[ImageContent]]:
        cams = api.get_json("/api/cameras").get("cameras", {})
        cam = cams.get(camera)
        if not cam:
            avail = [n for n, c in cams.items() if c.get("role") == "scene"]
            return (
                {
                    "camera": camera,
                    "view": "scene_eye_to_hand",
                    "camera_available": False,
                    "depth_supported": False,
                    "available_scene_cameras": avail,
                    "reason": f"Scene camera '{camera}' is not configured.",
                },
                [],
            )

        images: list[ImageContent] = []
        image_order: list[str] = []
        meta: dict[str, Any] = {
            "camera": camera,
            "label": cam.get("label", camera),
            "view": "scene_eye_to_hand",
            "camera_available": False,
            "overlay_grid": overlay_grid,
            "depth_supported": bool(cam.get("depth_supported")),
        }

        if cam.get("exists"):
            try:
                raw_jpg = api.get_bytes(f"/api/cameras/{camera}/snapshot")
                if overlay_grid:
                    out_jpg, w, h = _overlay_servoing_grid(raw_jpg)
                else:
                    out_jpg = raw_jpg
                    w, h = _image_dimensions(raw_jpg)
                meta["camera_available"] = True
                meta["resolution"] = [w, h]
                images.append(Image(data=out_jpg, format="jpeg").to_image_content())
                image_order.append("scene_rgb")
            except ToolError as exc:
                meta["rgb_error"] = str(exc)
        else:
            meta["rgb_error"] = cam.get("error") or "Scene RGB device not detected."

        if include_depth and cam.get("depth_supported"):
            pts_query = ""
            if sample_points:
                pairs = []
                for pt in sample_points:
                    if isinstance(pt, (list, tuple)) and len(pt) == 2:
                        pairs.append(f"{float(pt[0]):.4f},{float(pt[1]):.4f}")
                if pairs:
                    pts_query = f"?points={';'.join(pairs)}"
            try:
                depth_summary = api.get_json(f"/api/cameras/{camera}/depth/summary{pts_query}")
                meta["depth"] = {
                    k: depth_summary[k]
                    for k in (
                        "resolution",
                        "range_m",
                        "valid_ratio",
                        "min_m",
                        "max_m",
                        "center_m",
                        "grid_m",
                        "sampled_points",
                    )
                    if k in depth_summary
                }
            except ToolError as exc:
                meta["depth_error"] = str(exc)

            if include_depth_image:
                try:
                    grid_flag = "true" if overlay_grid else "false"
                    dep_jpg = api.get_bytes(
                        f"/api/cameras/{camera}/depth/snapshot?overlay_grid={grid_flag}"
                    )
                    images.append(Image(data=dep_jpg, format="jpeg").to_image_content())
                    image_order.append("scene_depth_colormap")
                except ToolError as exc:
                    meta.setdefault("depth_error", str(exc))

        meta["images"] = image_order
        return meta, images

    def _capture_wrist_image(
        arm: str, *, overlay_grid: bool = True
    ) -> tuple[dict[str, Any], ImageContent | None]:
        cam = api.get_camera_info(arm)
        meta: dict[str, Any] = {
            "arm": arm,
            "camera_available": False,
            "view": "wrist_eye_in_hand",
            "overlay_grid": overlay_grid,
        }
        if not cam or not cam.get("exists"):
            meta["reason"] = "No wrist camera configured or device not present for this arm."
            return meta, None
        try:
            raw_jpg = api.get_bytes(f"/api/cameras/{arm}/snapshot")
            if overlay_grid:
                out_jpg, w, h = _overlay_servoing_grid(raw_jpg)
            else:
                out_jpg = raw_jpg
                w, h = _image_dimensions(raw_jpg)
            meta["camera_available"] = True
            meta["resolution"] = [w, h]
            return meta, Image(data=out_jpg, format="jpeg").to_image_content()
        except ToolError as exc:
            meta["error"] = str(exc)
            return meta, None

    def _attach_observation(
        arm: str,
        payload: dict[str, Any],
        *,
        observe: ObserveMode,
        wait: bool,
        is_mock: bool,
        overlay_grid: bool = True,
        scene_camera: str = "scene",
    ) -> list[TextContent | ImageContent]:
        """Optionally snap post-action image(s) inline so VLM needs zero extra capture turns."""
        if observe == "none" or not wait:
            payload["observation"] = {"mode": "none", "images": []}
            return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]

        if not is_mock and POST_MOTION_SETTLE_S > 0:
            time.sleep(POST_MOTION_SETTLE_S)

        images: list[ImageContent] = []
        image_order: list[str] = []
        obs_meta: dict[str, Any] = {"mode": observe}

        if observe in ("wrist", "multi_view"):
            wrist_meta, wrist_img = _capture_wrist_image(arm, overlay_grid=overlay_grid)
            obs_meta["wrist"] = wrist_meta
            if wrist_img is not None:
                images.append(wrist_img)
                image_order.append("wrist_rgb")

        if observe in ("scene", "multi_view"):
            # Keep inline post-action observations token-lean: include RGB + metric depth JSON,
            # omit the extra depth colormap image (use `capture_scene_camera` for the full heatmap).
            scene_meta, scene_imgs = _capture_scene_parts(
                scene_camera,
                include_depth=True,
                include_depth_image=False,
                overlay_grid=overlay_grid,
            )
            obs_meta["scene"] = scene_meta
            images.extend(scene_imgs)
            image_order.extend(scene_meta.get("images", []))

        obs_meta["images"] = image_order
        payload["observation"] = obs_meta
        return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False)), *images]

    # ------------------------------------------------------------------
    # A. Discovery & State
    # ------------------------------------------------------------------

    @mcp.tool()
    def list_arms() -> dict[str, Any]:
        """List configured R1-7A arms, scene RGB-D cameras, backend mode, MCP profile, and recording state."""
        arms_data = api.get_json("/api/arms")
        cams = api.get_json("/api/cameras").get("cameras", {})
        rec = api.get_json("/api/recordings").get("recording", {})
        summary = {}
        for name, st in arms_data.get("arms", {}).items():
            cam = cams.get(name)
            summary[name] = {
                "side": st["side"],
                "enabled": st["enabled"],
                "connected": st["connected"],
                "mode": st["mode"],
                "port_exists": st["port_exists"],
                "rgb_camera": bool(cam and cam.get("exists")),
                "depth_supported": bool(cam and cam.get("depth_supported")),
                "tcp_xyz_m": (st.get("tcp") or {}).get("xyz_m"),
            }
        scene_cams = {}
        for cname, cam in cams.items():
            if cam.get("role") == "scene":
                scene_cams[cname] = {
                    "label": cam.get("label", cname),
                    "rgb_available": bool(cam.get("exists")),
                    "depth_supported": bool(cam.get("depth_supported")),
                    "min_depth_m": cam.get("min_depth_m"),
                    "max_depth_m": cam.get("max_depth_m"),
                    "error": cam.get("error"),
                    "depth_error": cam.get("depth_error"),
                }
        return {
            "protocol_version": protocol_version,
            "mcp_profile": resolved_profile,
            "backend": "simulation" if arms_data.get("mock") else "hardware",
            "arms": summary,
            "scene_cameras": scene_cams,
            "recording": {
                "active": bool(rec.get("recording", False)),
                "arm": rec.get("arm"),
                "frames": rec.get("frames", 0),
            },
        }

    @mcp.tool()
    def get_robot_state(arm: str) -> dict[str, Any]:
        """Read compact state of one arm: TCP pose, gripper axes in base frame, joints, safety, and gripper."""
        state, _ = api.get_arm(arm)
        cam = api.get_camera_info(arm)
        rec = api.get_json("/api/recordings").get("recording")
        return _compact_arm_state(state, camera_info=cam, recording=rec)

    # ------------------------------------------------------------------
    # B. Visual & Metric Perception
    # ------------------------------------------------------------------

    @mcp.tool()
    def capture_camera(arm: str, overlay_grid: bool = True) -> list[TextContent | ImageContent]:
        """Capture an RGB frame from the arm's wrist camera plus pose and gripper telemetry.

        Gracefully reports unavailable cameras instead of failing. When `overlay_grid=True`,
        overlays a 3x3 alignment grid with normalized (0.33 / 0.67) ticks and a center crosshair.
        """
        state, _ = api.get_arm(arm)
        cams = api.get_json("/api/cameras").get("cameras", {})
        cam = cams.get(arm)
        scene_cams = [
            n
            for n, c in cams.items()
            if c.get("role") == "scene" and (c.get("exists") or c.get("depth_supported"))
        ]
        tcp = state.get("tcp") or {}
        grip = state.get("gripper") or {}
        if not cam or not cam.get("exists"):
            meta = {
                "arm": arm,
                "camera_available": False,
                "depth_supported": False,
                "available_scene_cameras": scene_cams,
                "reason": "No wrist camera configured or device not present for this arm.",
                "tcp_xyz_m": tcp.get("xyz_m"),
                "tcp_rpy_deg": tcp.get("rpy_deg"),
                "gripper_axes_in_base": _gripper_axes_from_rpy_deg(tcp.get("rpy_deg")),
            }
            return [TextContent(type="text", text=json.dumps(meta, ensure_ascii=False))]

        raw_jpg = api.get_bytes(f"/api/cameras/{arm}/snapshot")
        if overlay_grid:
            out_jpg, w, h = _overlay_servoing_grid(raw_jpg)
        else:
            out_jpg = raw_jpg
            w, h = _image_dimensions(raw_jpg)

        meta = {
            "arm": arm,
            "camera_available": True,
            "view": "wrist_eye_in_hand",
            "resolution": [w, h],
            "overlay_grid": overlay_grid,
            "depth_supported": bool(cam.get("depth_supported")),
            "available_scene_cameras": scene_cams,
            "tcp_xyz_m": tcp.get("xyz_m"),
            "tcp_rpy_deg": tcp.get("rpy_deg"),
            "gripper_axes_in_base": _gripper_axes_from_rpy_deg(tcp.get("rpy_deg")),
            "gripper_opening": grip.get("opening"),
            "gripper_grasping": bool(grip.get("grasping", False)),
            "gripper_tau_nm": grip.get("tau_nm"),
        }
        return [
            TextContent(type="text", text=json.dumps(meta, ensure_ascii=False)),
            Image(data=out_jpg, format="jpeg").to_image_content(),
        ]

    @mcp.tool()
    def capture_scene_camera(
        camera: str = "scene",
        include_depth: bool = True,
        overlay_grid: bool = True,
        sample_points: list[list[float]] | None = None,
    ) -> list[TextContent | ImageContent]:
        """Capture third-person scene RGB + 16-bit millimeter Depth heatmap & metric summary.

        Returns JSON metadata (with 3x3 grid median depths in meters), Scene RGB JPEG, and
        colorized Depth JPEG (near=warm red/orange, far=cool blue, labeled in meters).
        Optional `sample_points` accepts normalized `[[u, v], ...]` in [0..1] to query exact
        depth (m) and camera-frame 3D coordinates `[x, y, z]` at specific image locations.
        """
        meta, images = _capture_scene_parts(
            camera,
            include_depth=include_depth,
            include_depth_image=include_depth,
            overlay_grid=overlay_grid,
            sample_points=sample_points,
        )
        return [TextContent(type="text", text=json.dumps(meta, ensure_ascii=False)), *images]

    @mcp.tool()
    def capture_multi_view(
        arm: str,
        scene_camera: str = "scene",
        include_depth: bool = True,
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Capture arm wrist RGB + third-person scene RGB + scene Depth + arm state in one call.

        Ideal for initial scene understanding and periodic global verification: gives simultaneous
        global spatial context (scene RGB-D) and fine gripper alignment (wrist RGB).
        """
        state, _ = api.get_arm(arm)
        tcp = state.get("tcp") or {}
        grip = state.get("gripper") or {}

        images: list[ImageContent] = []
        image_order: list[str] = []

        wrist_meta, wrist_img = _capture_wrist_image(arm, overlay_grid=overlay_grid)
        if wrist_img is not None:
            images.append(wrist_img)
            image_order.append("wrist_rgb")

        scene_meta, scene_images = _capture_scene_parts(
            scene_camera,
            include_depth=include_depth,
            include_depth_image=include_depth,
            overlay_grid=overlay_grid,
        )
        images.extend(scene_images)
        image_order.extend(scene_meta.get("images", []))

        combined = {
            "arm": arm,
            "connected": bool(state.get("connected")),
            "mode": state.get("mode"),
            "tcp_xyz_m": tcp.get("xyz_m"),
            "tcp_rpy_deg": tcp.get("rpy_deg"),
            "gripper_axes_in_base": _gripper_axes_from_rpy_deg(tcp.get("rpy_deg")),
            "gripper_opening": grip.get("opening"),
            "gripper_grasping": bool(grip.get("grasping", False)),
            "gripper_tau_nm": grip.get("tau_nm"),
            "images": image_order,
            "wrist": wrist_meta,
            "scene": scene_meta,
        }
        return [TextContent(type="text", text=json.dumps(combined, ensure_ascii=False)), *images]

    # ------------------------------------------------------------------
    # C. Kinematics, Motion & Manipulation (Pure Route 2 Primitives)
    # ------------------------------------------------------------------

    @mcp.tool()
    def check_ik(
        arm: str,
        xyz_m: list[float],
        rpy_deg: list[float] | None = None,
    ) -> dict[str, Any]:
        """Preview Pinocchio+Pink IK reachability for a target TCP pose without moving the arm."""
        payload: dict[str, Any] = {"xyz_m": xyz_m}
        if rpy_deg is not None:
            payload["rpy_deg"] = rpy_deg
        return api.post_json(f"/api/arms/{arm}/ik/preview", payload)

    @mcp.tool()
    def move_tcp_delta(
        arm: str,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        droll_deg: float = 0.0,
        dpitch_deg: float = 0.0,
        dyaw_deg: float = 0.0,
        frame: MotionFrame = "base",
        wait: bool = True,
        observe: ObserveMode = "wrist",
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Move TCP incrementally (guarded <= 12 cm & <= 30 deg per call) with optional inline camera feedback.

        Args:
            frame: `"base"` (tabletop +X fwd, +Y left, +Z up) or `"gripper"` (finger/wrist-camera
                frame: +X straight forward along fingers toward target, +Y left in image, +Z up in image).
            observe: Post-motion visual observation returned inline when `wait=True`:
                `"wrist"` (default), `"scene"`, `"multi_view"`, or `"none"`.
        """
        step_m = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)
        if step_m > MAX_DELTA_TRANSLATION_M + 1e-6:
            raise ToolError(
                f"Translation step {step_m:.3f} m exceeds safety limit "
                f"{MAX_DELTA_TRANSLATION_M:.2f} m/call. Split into smaller steps or use `move_tcp_waypoints`."
            )
        max_rot = max(abs(droll_deg), abs(dpitch_deg), abs(dyaw_deg))
        if max_rot > MAX_DELTA_ROTATION_DEG + 1e-6:
            raise ToolError(
                f"Rotation step {max_rot:.1f} deg exceeds safety limit "
                f"{MAX_DELTA_ROTATION_DEG:.0f} deg/call."
            )

        state, is_mock = _ensure_cartesian(arm)
        tcp_before = state.get("tcp") or {}
        cur_xyz = tcp_before.get("xyz_m")
        if cur_xyz is None:
            raise ToolError(f"{arm}: TCP pose unavailable")
        dxyz_base = _delta_to_base((dx_m, dy_m, dz_m), tcp_before.get("rpy_deg"), frame)
        target_xyz = [cur_xyz[0] + dxyz_base[0], cur_xyz[1] + dxyz_base[1], cur_xyz[2] + dxyz_base[2]]
        if target_xyz[2] < MIN_SAFE_Z_M:
            raise ToolError(
                f"Target z={target_xyz[2]:.3f} m is below tabletop safety floor ({MIN_SAFE_Z_M} m)."
            )

        state = api.post_json(
            f"/api/arms/{arm}/cartesian/delta",
            {
                "dxyz_m": [dx_m, dy_m, dz_m],
                "drpy_deg": [droll_deg, dpitch_deg, dyaw_deg],
                "frame": frame,
            },
        )
        settled = False
        if wait:
            state, settled = api.wait_cartesian_settled(arm, target_xyz)

        compact = _compact_arm_state(state, camera_info=api.get_camera_info(arm))
        after_xyz = compact.get("tcp_xyz_m") or cur_xyz
        compact["motion"] = {
            "frame": frame,
            "commanded_dxyz_m": [round(dx_m, 4), round(dy_m, 4), round(dz_m, 4)],
            "commanded_dxyz_base_m": [round(v, 4) for v in dxyz_base],
            "target_xyz_m": [round(v, 4) for v in target_xyz],
            "actual_dxyz_base_m": [round(after_xyz[i] - cur_xyz[i], 4) for i in range(3)],
            "position_error_mm": round(math.dist(after_xyz, target_xyz) * 1000.0, 1),
            "settled": settled,
        }
        return _attach_observation(
            arm,
            compact,
            observe=observe,
            wait=wait,
            is_mock=is_mock,
            overlay_grid=overlay_grid,
        )

    @mcp.tool()
    def move_tcp_pose(
        arm: str,
        xyz_m: list[float],
        rpy_deg: list[float] | None = None,
        max_step_m: float = 0.25,
        wait: bool = True,
        observe: ObserveMode = "wrist",
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Move TCP to an absolute pose in base_link after IK reachability & safety checks, with inline camera feedback."""
        if len(xyz_m) != 3:
            raise ToolError("xyz_m must have 3 floats [x, y, z] in meters")
        if xyz_m[2] < MIN_SAFE_Z_M:
            raise ToolError(
                f"Target z={xyz_m[2]:.3f} m is below tabletop safety floor ({MIN_SAFE_Z_M} m)."
            )

        state, is_mock = _ensure_cartesian(arm)
        cur_xyz = (state.get("tcp") or {}).get("xyz_m")
        step_cap = min(max(0.05, float(max_step_m)), MAX_ABS_STEP_M)
        if cur_xyz is not None:
            dist = math.dist(cur_xyz, xyz_m)
            if dist > step_cap + 1e-6:
                raise ToolError(
                    f"Target is {dist:.3f} m away (limit {step_cap:.2f} m). "
                    "Move via intermediate waypoints (`move_tcp_waypoints`) or `move_tcp_delta`."
                )

        ik = check_ik(arm, xyz_m, rpy_deg)
        if not ik.get("converged") and float(ik.get("position_error_mm", 999.0)) > 15.0:
            raise ToolError(
                f"Target unreachable by IK (position_error={ik.get('position_error_mm'):.1f} mm). "
                "Adjust xyz_m or omit rpy_deg."
            )

        payload: dict[str, Any] = {"xyz_m": xyz_m}
        if rpy_deg is not None:
            payload["rpy_deg"] = rpy_deg
        state = api.post_json(f"/api/arms/{arm}/cartesian", payload)
        settled = False
        if wait:
            state, settled = api.wait_cartesian_settled(arm, xyz_m, timeout_s=5.0)

        compact = _compact_arm_state(state, camera_info=api.get_camera_info(arm))
        after_xyz = compact.get("tcp_xyz_m") or xyz_m
        compact["motion"] = {
            "frame": "base",
            "target_xyz_m": [round(float(v), 4) for v in xyz_m],
            "position_error_mm": round(math.dist(after_xyz, xyz_m) * 1000.0, 1),
            "settled": settled,
        }
        return _attach_observation(
            arm,
            compact,
            observe=observe,
            wait=wait,
            is_mock=is_mock,
            overlay_grid=overlay_grid,
        )

    @mcp.tool()
    def move_tcp_waypoints(
        arm: str,
        waypoints: list[dict[str, float]],
        frame: MotionFrame = "base",
        observe: ObserveMode = "wrist",
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Execute a validated sequence of 1..5 bounded delta waypoints in one turn, then return an inline camera frame.

        Ideal for multi-segment transit (e.g., lift clear of a vessel -> translate sideways ->
        lower over target) without spending multiple LLM turns. Each waypoint dict accepts
        optional keys `dx_m`, `dy_m`, `dz_m`, `droll_deg`, `dpitch_deg`, `dyaw_deg` (default 0.0),
        each bounded by <= 12 cm, <= 30 deg, and z >= -0.05 m.
        """
        if not waypoints or len(waypoints) > MAX_WAYPOINTS_PER_CALL:
            raise ToolError(
                f"`waypoints` must contain between 1 and {MAX_WAYPOINTS_PER_CALL} steps (got {len(waypoints)})."
            )

        state, is_mock = _ensure_cartesian(arm)
        tcp0 = state.get("tcp") or {}
        cur_xyz = tcp0.get("xyz_m")
        if cur_xyz is None:
            raise ToolError(f"{arm}: TCP pose unavailable")

        # Validate every segment up front before moving the physical arm.
        allowed_keys = {"dx_m", "dy_m", "dz_m", "droll_deg", "dpitch_deg", "dyaw_deg"}
        parsed: list[tuple[float, float, float, float, float, float]] = []
        sim_xyz = list(cur_xyz)
        sim_rot = (
            ArmKinematics.rpy_to_matrix([math.radians(float(v)) for v in tcp0["rpy_deg"]])
            if tcp0.get("rpy_deg")
            else np.eye(3, dtype=float)
        )
        for idx, wp in enumerate(waypoints):
            if not isinstance(wp, dict):
                raise ToolError(f"Waypoint {idx} must be a dict of delta fields.")
            unknown = set(wp) - allowed_keys
            if unknown:
                raise ToolError(f"Waypoint {idx} has unknown keys {sorted(unknown)}.")
            dx = float(wp.get("dx_m", 0.0))
            dy = float(wp.get("dy_m", 0.0))
            dz = float(wp.get("dz_m", 0.0))
            droll = float(wp.get("droll_deg", 0.0))
            dpitch = float(wp.get("dpitch_deg", 0.0))
            dyaw = float(wp.get("dyaw_deg", 0.0))
            step_m = math.sqrt(dx * dx + dy * dy + dz * dz)
            if step_m > MAX_DELTA_TRANSLATION_M + 1e-6:
                raise ToolError(
                    f"Waypoint {idx} translation {step_m:.3f} m exceeds {MAX_DELTA_TRANSLATION_M:.2f} m."
                )
            max_rot = max(abs(droll), abs(dpitch), abs(dyaw))
            if max_rot > MAX_DELTA_ROTATION_DEG + 1e-6:
                raise ToolError(
                    f"Waypoint {idx} rotation {max_rot:.1f} deg exceeds {MAX_DELTA_ROTATION_DEG:.0f} deg."
                )
            if frame == "base":
                dv_base = np.array([dx, dy, dz], dtype=float)
            else:
                dv_base = gripper_frame_rotation(sim_rot) @ np.array([dx, dy, dz], dtype=float)
            sim_xyz = [sim_xyz[0] + float(dv_base[0]), sim_xyz[1] + float(dv_base[1]), sim_xyz[2] + float(dv_base[2])]
            if sim_xyz[2] < MIN_SAFE_Z_M:
                raise ToolError(
                    f"Waypoint {idx} reaches z={sim_xyz[2]:.3f} m below safety floor ({MIN_SAFE_Z_M} m)."
                )
            parsed.append((dx, dy, dz, droll, dpitch, dyaw))

        completed = 0
        aborted_reason: str | None = None
        for idx, (dx, dy, dz, droll, dpitch, dyaw) in enumerate(parsed):
            cur_tcp = state.get("tcp") or {}
            c_xyz = cur_tcp.get("xyz_m") or cur_xyz
            dxyz_base = _delta_to_base((dx, dy, dz), cur_tcp.get("rpy_deg"), frame)
            tgt = [c_xyz[0] + dxyz_base[0], c_xyz[1] + dxyz_base[1], c_xyz[2] + dxyz_base[2]]
            if tgt[2] < MIN_SAFE_Z_M:
                aborted_reason = f"Waypoint {idx} live z={tgt[2]:.3f} m below safety floor."
                break
            state = api.post_json(
                f"/api/arms/{arm}/cartesian/delta",
                {"dxyz_m": [dx, dy, dz], "drpy_deg": [droll, dpitch, dyaw], "frame": frame},
            )
            state, _ = api.wait_cartesian_settled(arm, tgt)
            if not state.get("connected") or state.get("mode") != "cartesian":
                aborted_reason = f"Arm left cartesian mode (mode={state.get('mode')}) at waypoint {idx}."
                break
            safety = state.get("safety") or {}
            if safety.get("floor_clamped") or safety.get("workspace_clamped"):
                completed += 1
                aborted_reason = f"Stopped early at waypoint {idx} due to workspace/floor clamp."
                break
            completed += 1

        compact = _compact_arm_state(state, camera_info=api.get_camera_info(arm))
        after_xyz = compact.get("tcp_xyz_m") or cur_xyz
        compact["motion"] = {
            "frame": frame,
            "waypoints_completed": completed,
            "waypoints_total": len(parsed),
            "actual_dxyz_base_m": [round(after_xyz[i] - cur_xyz[i], 4) for i in range(3)],
            "aborted_reason": aborted_reason,
        }
        return _attach_observation(
            arm,
            compact,
            observe=observe,
            wait=True,
            is_mock=is_mock,
            overlay_grid=overlay_grid,
        )

    @mcp.tool()
    def set_gripper(
        arm: str,
        opening: float,
        force_scale: float | None = None,
        wait: bool = True,
        observe: ObserveMode = "wrist",
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Set Dex1-1 gripper opening (0.0=closed .. 1.0=open) with compliance, torque-delta feedback & inline camera.

        Optional `force_scale` in [0.25..1.0]: 0.4=gentle (glass/soft dropper), 0.7=standard, 1.0=firm.
        Inspect `grasp_feedback` (`grasping`, `contact_suspected`, `delta_tau_nm`) AND the inline
        wrist image to confirm whether an object is held before lifting.
        """
        before_state, is_mock = api.get_arm(arm)
        g_before = before_state.get("gripper") or {}
        open_before = g_before.get("opening")
        tau_before = g_before.get("tau_nm")

        clamped = max(0.0, min(1.0, float(opening)))
        payload: dict[str, Any] = {"opening": clamped}
        if force_scale is not None:
            payload["force_scale"] = max(0.25, min(1.0, float(force_scale)))
        state = api.post_json(f"/api/arms/{arm}/gripper", payload)
        if wait:
            state = api.wait_gripper(arm, clamped)

        compact = _compact_arm_state(state, camera_info=api.get_camera_info(arm))
        g_after = compact.get("gripper") or {}
        open_after = g_after.get("opening")
        tau_after = g_after.get("tau_nm")
        delta_tau = (
            round(float(tau_after) - float(tau_before), 4)
            if (tau_after is not None and tau_before is not None)
            else None
        )
        hard_grasp = bool(g_after.get("grasping", False))
        # Soft/thin labware (e.g. hollow plastic dropper bulb) can compress to small openings
        # without tripping the rigid stall threshold, yet creates measurable holding torque.
        soft_contact = bool(
            clamped < 0.25
            and open_after is not None
            and float(open_after) > 0.006
            and delta_tau is not None
            and abs(delta_tau) >= 0.08
        )
        contact_suspected = hard_grasp or soft_contact
        if hard_grasp:
            hint = "Rigid grasp detected by force/stall compliance; verify visually before lifting."
        elif soft_contact:
            hint = (
                "Soft/thin object contact suspected (measurable torque increase despite small opening); "
                "confirm visually in the attached wrist image before lifting."
            )
        elif clamped < 0.25:
            hint = "No resistance detected; check the attached wrist image to see if the grasp missed."
        else:
            hint = "Gripper opened/positioned."

        compact["grasp_feedback"] = {
            "opening_before": open_before,
            "opening_after": open_after,
            "tau_before_nm": tau_before,
            "tau_after_nm": tau_after,
            "delta_tau_nm": delta_tau,
            "grasping": hard_grasp,
            "contact_suspected": contact_suspected,
            "hint": hint,
        }
        return _attach_observation(
            arm,
            compact,
            observe=observe,
            wait=wait,
            is_mock=is_mock,
            overlay_grid=overlay_grid,
        )

    @mcp.tool()
    def list_poses(arm: str) -> dict[str, Any]:
        """List built-in ('home', 'last') and user/agent-saved named poses for the arm."""
        book = api.get_json(f"/api/arms/{arm}/poses")
        return {
            "arm": arm,
            "builtin": ["home"] + (["last"] if book.get("last") else []),
            "last": book.get("last"),
            "saved": book.get("saved", []),
        }

    @mcp.tool()
    def save_pose(arm: str, name: str) -> dict[str, Any]:
        """Save the arm's current joint pose + gripper opening under a reusable bookmark name (e.g. 'above_balance')."""
        clean = name.strip()
        if not clean:
            raise ToolError("Pose `name` must be non-empty.")
        return api.post_json(f"/api/arms/{arm}/poses", {"name": clean})

    @mcp.tool()
    def go_to_pose(
        arm: str,
        target: str = "home",
        restore_gripper: bool = False,
        wait: bool = True,
        observe: ObserveMode = "wrist",
        overlay_grid: bool = True,
    ) -> list[TextContent | ImageContent]:
        """Smoothly move via synchronized 7-axis S-curve to 'home', 'last', or a saved pose name, with optional inline camera."""
        _, is_mock = api.get_arm(arm)
        state = api.post_json(
            f"/api/arms/{arm}/poses/restore",
            {
                "target": target,
                "restore_gripper": restore_gripper if target != "home" else False,
                "settle_and_disconnect": False,
            },
        )
        if wait:
            state = api.wait_joint_motion(arm)
        compact = _compact_arm_state(state, camera_info=api.get_camera_info(arm))
        return _attach_observation(
            arm,
            compact,
            observe=observe,
            wait=wait,
            is_mock=is_mock,
            overlay_grid=overlay_grid,
        )

    # ------------------------------------------------------------------
    # D. Session, Data Recording & Safety
    # ------------------------------------------------------------------

    @mcp.tool()
    def connect_arm(arm: str) -> dict[str, Any]:
        """Connect to the specified arm in safe read-only IDLE mode (zero holding torque)."""
        state = api.post_json(f"/api/arms/{arm}/connect")
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def disconnect_arm(arm: str) -> dict[str, Any]:
        """Gracefully soft-land (viscous-damped gravity fade) and disconnect the arm."""
        state = api.post_json(f"/api/arms/{arm}/disconnect")
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def start_recording(arm: str, task: str, record_video: bool = True) -> dict[str, Any]:
        """Start 30 Hz LeRobot v2.1 Parquet + MP4 trajectory recording (for evaluation audit or VLA distillation)."""
        return api.post_json(
            "/api/recordings/start",
            {"arm": arm, "task": task, "record_video": record_video},
        )

    @mcp.tool()
    def stop_recording(discard: bool = False) -> dict[str, Any]:
        """Stop active trajectory recording and save (or discard) the LeRobot Parquet + MP4 episode."""
        return api.post_json("/api/recordings/stop", {"discard": discard})

    @mcp.tool()
    def emergency_stop() -> dict[str, Any]:
        """Immediately stop all motion (1st call: passive viscous braking; 2nd call: instant torque cut)."""
        res = api.post_json("/api/estop")
        return {
            "stopped": True,
            "arms": {name: st["mode"] for name, st in res.get("arms", {}).items()},
        }

    # ------------------------------------------------------------------
    # E. System 1 VLA Extension (ONLY registered in profile="route3")
    # ------------------------------------------------------------------

    if resolved_profile == "route3":

        @mcp.tool()
        def get_vla_status() -> dict[str, Any]:
            """Inspect available System 1 VLA micro-skill presets and live runner status (route3 only)."""
            return api.get_json("/api/policy/status")

        @mcp.tool()
        def run_vla_skill(
            arm: str,
            prompt: str,
            model_label: str = "62-lora",
            max_duration_s: float = 60.0,
            exec_steps: int = 28,
            reset_home: bool = False,
            wait: bool = True,
            observe: ObserveMode = "multi_view",
            overlay_grid: bool = True,
        ) -> list[TextContent | ImageContent]:
            """Execute a 30 Hz learned System 1 VLA micro-skill and return post-execution visual verification (route3 only)."""
            _, is_mock = api.get_arm(arm)
            status = api.get_json("/api/policy/status")
            preset_url = None
            for p in status.get("presets", []):
                if p.get("id") == model_label and p.get("url"):
                    preset_url = p["url"]
                    break
            payload: dict[str, Any] = {
                "arm": arm,
                "model_label": model_label,
                "prompt": prompt,
                "exec_steps": int(exec_steps),
                "max_duration_s": float(max_duration_s),
                "reset_home": bool(reset_home),
                "record_video": True,
            }
            if preset_url:
                payload["policy_url"] = preset_url
            run_state = api.post_json("/api/policy/start", payload)
            if wait:
                deadline = time.monotonic() + float(max_duration_s) + 15.0
                while time.monotonic() < deadline:
                    run_state = api.get_json("/api/policy/status")
                    if not run_state.get("active", False):
                        break
                    time.sleep(0.25)
            arm_state, _ = api.get_arm(arm)
            compact = _compact_arm_state(arm_state, camera_info=api.get_camera_info(arm))
            compact["vla_skill"] = run_state
            return _attach_observation(
                arm,
                compact,
                observe=observe,
                wait=wait,
                is_mock=is_mock,
                overlay_grid=overlay_grid,
            )

        @mcp.tool()
        def stop_vla_skill() -> dict[str, Any]:
            """Interrupt an active System 1 VLA micro-skill and transition the arm safely into HOLD (route3 only)."""
            return api.post_json("/api/policy/stop")

    return mcp


def export_tool_schemas(
    profile: MCPProfile = "route2",
    *,
    schema_format: Literal["mcp", "openai"] = "mcp",
) -> dict[str, Any]:
    """Export live JSON tool schemas + system instructions for training/evaluation protocol alignment."""
    server = create_mcp_server(profile=profile)
    tools = asyncio.run(server.list_tools())
    if schema_format == "openai":
        exported_tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": getattr(t, "input_schema", None)
                    or getattr(t, "inputSchema", {}),
                },
            }
            for t in tools
        ]
    else:
        exported_tools = [
            {
                "name": t.name,
                "description": t.description or "",
                "inputSchema": getattr(t, "input_schema", None)
                or getattr(t, "inputSchema", {}),
            }
            for t in tools
        ]
    return {
        "protocol_version": PROTOCOL_VERSIONS[profile],
        "mcp_profile": profile,
        "format": schema_format,
        "tool_count": len(exported_tools),
        "safety_limits": {
            "max_delta_translation_m": MAX_DELTA_TRANSLATION_M,
            "max_delta_rotation_deg": MAX_DELTA_ROTATION_DEG,
            "max_abs_step_m": MAX_ABS_STEP_M,
            "max_waypoints_per_call": MAX_WAYPOINTS_PER_CALL,
            "min_safe_z_m": MIN_SAFE_Z_M,
        },
        "instructions": server.instructions,
        "tools": exported_tools,
    }
