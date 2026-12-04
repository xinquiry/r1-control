"""Model Context Protocol (MCP) server exposing R1-7A + Dex1-1 tools for VLM agents.

Follows established Robot-Use Agent (RUA) patterns (ORA / JustRUA / so101-mcp):
- Connects over HTTP to the running `r1 serve` instance (zero serial contention;
  the Web UI stays live as a 3D monitor and hardware E-STOP kill-switch).
- Enforces strict per-step motion guards, IK reachability pre-checks, and Dex1
  force/grasp verification.
- Gracefully adapts to hardware capabilities (e.g. RGB-only wrist cameras omit
  depth fields and provide an optional visual-servoing crosshair overlay).
- Exposes LeRobot v2.1 Parquet + MP4 recording tools so autonomous VLM rollouts
  can be collected directly for VLA imitation learning.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import cv2
import httpx
import numpy as np
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent

MAX_DELTA_TRANSLATION_M = 0.12
MAX_DELTA_ROTATION_DEG = 30.0
MAX_ABS_STEP_M = 0.35
MIN_SAFE_Z_M = -0.05

SERVER_INSTRUCTIONS = """\
You are controlling a Unitree R1-7A 7-DoF robotic arm with a Dex1-1 parallel gripper.

Coordinate system (`base_link`, Z-up right-handed, meters & degrees):
- +X: red axis, +Y: green axis (left of +X), +Z: blue axis (vertically up; tabletop ~ z=0, hard floor z >= -0.05 m).
- Home pose (`go_to_pose(arm, "home")`) is a self-supported folded cradle (J1=0).

Recommended VLM closed-loop manipulation workflow:
1. Call `list_arms()` and `get_robot_state(arm)` to inspect available arms, wrist cameras, scene RGB-D cameras, and current TCP pose.
2. Observe with BOTH views when a third-person scene camera is available:
   - Call `capture_multi_view(arm)` to grab wrist RGB + third-person scene RGB + scene depth heatmap & meter grid in one round-trip, OR
   - Call `capture_scene_camera("scene", sample_points=[[u, v], ...])` for global workspace context & exact millimeter/meter depth readings, and `capture_camera(arm)` for fine eye-in-hand wrist alignment.
3. Optional VLA data collection: call `start_recording(arm, task)` before executing and `stop_recording()` once the task succeeds to save a LeRobot v2.1 Parquet + MP4 episode.
4. For large moves, call `check_ik(arm, xyz_m, rpy_deg)` first or move in bounded steps via `move_tcp_delta` (<= 12 cm per call).
5. After `set_gripper(arm, 0.0)`, inspect `grasping` and `opening` in the response to verify whether an object was actually grasped before lifting.
6. On any unexpected collision, fault, or hazard, call `emergency_stop()` immediately.
"""


def _overlay_servoing_grid(jpg_bytes: bytes) -> tuple[bytes, int, int]:
    """Overlay a subtle 3x3 visual-servoing grid + center crosshair on a JPEG snapshot."""
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jpg_bytes, 0, 0
    h, w = bgr.shape[:2]

    # Subtle 3x3 rule-of-thirds grid
    grid_color = (220, 220, 220)
    for frac in (1 / 3, 2 / 3):
        x = int(round(w * frac))
        y = int(round(h * frac))
        cv2.line(bgr, (x, 0), (x, h), grid_color, 1, cv2.LINE_AA)
        cv2.line(bgr, (0, y), (w, y), grid_color, 1, cv2.LINE_AA)

    # Center crosshair (cyan) + outer alignment circle
    cx, cy = w // 2, h // 2
    cv2.circle(bgr, (cx, cy), 18, (255, 220, 40), 1, cv2.LINE_AA)
    cv2.line(bgr, (cx - 26, cy), (cx + 26, cy), (255, 220, 40), 1, cv2.LINE_AA)
    cv2.line(bgr, (cx, cy - 26), (cx, cy + 26), (255, 220, 40), 1, cv2.LINE_AA)

    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return (encoded.tobytes() if ok else jpg_bytes), w, h


def _image_dimensions(jpg_bytes: bytes) -> tuple[int, int]:
    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return 0, 0
    h, w = bgr.shape[:2]
    return w, h


def _compact_arm_state(
    arm_state: dict[str, Any],
    *,
    camera_info: dict[str, Any] | None = None,
    recording: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Condense full telemetry into a token-efficient dictionary for VLM reasoning."""
    tcp = arm_state.get("tcp") or {}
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
        "tcp_rpy_deg": tcp.get("rpy_deg"),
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
        timeout_s: float = 4.0,
        pos_tol_m: float = 0.008,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        last_xyz: list[float] | None = None
        still_count = 0
        state, _ = self.get_arm(arm)
        while time.monotonic() < deadline:
            state, _ = self.get_arm(arm)
            if not state.get("connected") or state.get("mode") != "cartesian":
                break
            xyz = (state.get("tcp") or {}).get("xyz_m")
            if xyz is not None:
                err = math.dist(xyz, target_xyz)
                if err <= pos_tol_m:
                    break
                if last_xyz is not None and math.dist(xyz, last_xyz) < 0.001:
                    still_count += 1
                    if still_count >= 5:
                        break
                else:
                    still_count = 0
                last_xyz = xyz
            time.sleep(0.06)
        return state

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
    http_client: httpx.Client | None = None,
) -> MCPServer:
    """Create a configured MCPServer bridged to the running `r1 serve` HTTP API."""
    resolved_url = base_url or os.environ.get("R1_SERVER_URL", "http://127.0.0.1:8090")
    api = R1ApiClient(resolved_url, client=http_client)
    mcp = MCPServer(
        name="r1-control",
        title="Unitree R1-7A Robot Control MCP",
        description="Safe VLM manipulation, wrist camera observation, and LeRobot recording tools.",
        instructions=SERVER_INSTRUCTIONS,
        version="0.2.0",
    )

    def _ensure_cartesian(arm: str) -> dict[str, Any]:
        state, _ = api.get_arm(arm)
        if not state.get("connected"):
            raise ToolError(
                f"{arm} is disconnected. Call `connect_arm('{arm}')` or connect in the Web UI first."
            )
        if state.get("mode") == "fault":
            raise ToolError(f"{arm} is in FAULT state: {state.get('fault')}")
        if state.get("mode") != "cartesian":
            state = api.post_json(f"/api/arms/{arm}/mode", {"mode": "cartesian"})
        return state

    @mcp.tool()
    def list_arms() -> dict[str, Any]:
        """List all configured R1-7A arms, third-person scene RGB-D cameras, backend mode, and capabilities."""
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
        """Read compact state of one arm: TCP pose, joints, safety flags, gripper grasp state, and capabilities."""
        state, _ = api.get_arm(arm)
        cam = api.get_camera_info(arm)
        rec = api.get_json("/api/recordings").get("recording")
        return _compact_arm_state(state, camera_info=cam, recording=rec)

    def _capture_scene_parts(
        camera: str,
        *,
        include_depth: bool = True,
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

    @mcp.tool()
    def capture_camera(arm: str, overlay_grid: bool = True) -> list[TextContent | ImageContent]:
        """Capture an RGB frame from the arm's wrist camera plus pose metadata.

        Gracefully reports unavailable cameras or missing depth support (`depth_supported: false`)
        instead of failing. When `overlay_grid=True`, adds a 3x3 alignment grid + center crosshair.
        """
        state, _ = api.get_arm(arm)
        cams = api.get_json("/api/cameras").get("cameras", {})
        cam = cams.get(arm)
        scene_cams = [n for n, c in cams.items() if c.get("role") == "scene" and (c.get("exists") or c.get("depth_supported"))]
        tcp = state.get("tcp") or {}
        if not cam or not cam.get("exists"):
            meta = {
                "arm": arm,
                "camera_available": False,
                "depth_supported": False,
                "available_scene_cameras": scene_cams,
                "reason": "No wrist camera configured or device not present for this arm.",
                "tcp_xyz_m": tcp.get("xyz_m"),
                "tcp_rpy_deg": tcp.get("rpy_deg"),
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
            "gripper_opening": (state.get("gripper") or {}).get("opening"),
            "gripper_grasping": bool((state.get("gripper") or {}).get("grasping", False)),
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

        Ideal for closed-loop VLM visual servoing: reduces round-trips and gives simultaneous
        global spatial context (scene RGB-D) and fine gripper alignment (wrist RGB).
        """
        state, _ = api.get_arm(arm)
        cams = api.get_json("/api/cameras").get("cameras", {})
        wrist_cam = cams.get(arm)
        tcp = state.get("tcp") or {}

        images: list[ImageContent] = []
        image_order: list[str] = []

        wrist_meta: dict[str, Any] = {
            "arm": arm,
            "camera_available": False,
            "view": "wrist_eye_in_hand",
        }
        if wrist_cam and wrist_cam.get("exists"):
            try:
                raw_jpg = api.get_bytes(f"/api/cameras/{arm}/snapshot")
                if overlay_grid:
                    out_jpg, w, h = _overlay_servoing_grid(raw_jpg)
                else:
                    out_jpg = raw_jpg
                    w, h = _image_dimensions(raw_jpg)
                wrist_meta["camera_available"] = True
                wrist_meta["resolution"] = [w, h]
                images.append(Image(data=out_jpg, format="jpeg").to_image_content())
                image_order.append("wrist_rgb")
            except ToolError as exc:
                wrist_meta["error"] = str(exc)

        scene_meta, scene_images = _capture_scene_parts(
            scene_camera,
            include_depth=include_depth,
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
            "gripper_opening": (state.get("gripper") or {}).get("opening"),
            "gripper_grasping": bool((state.get("gripper") or {}).get("grasping", False)),
            "images": image_order,
            "wrist": wrist_meta,
            "scene": scene_meta,
        }
        return [TextContent(type="text", text=json.dumps(combined, ensure_ascii=False)), *images]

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
        wait: bool = True,
    ) -> dict[str, Any]:
        """Move the TCP incrementally in base_link frame (guarded <= 12 cm & <= 30 deg per call)."""
        step_m = math.sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m)
        if step_m > MAX_DELTA_TRANSLATION_M + 1e-6:
            raise ToolError(
                f"Translation step {step_m:.3f} m exceeds safety limit "
                f"{MAX_DELTA_TRANSLATION_M:.2f} m/call. Split into smaller steps."
            )
        max_rot = max(abs(droll_deg), abs(dpitch_deg), abs(dyaw_deg))
        if max_rot > MAX_DELTA_ROTATION_DEG + 1e-6:
            raise ToolError(
                f"Rotation step {max_rot:.1f} deg exceeds safety limit "
                f"{MAX_DELTA_ROTATION_DEG:.0f} deg/call."
            )

        state = _ensure_cartesian(arm)
        cur_xyz = (state.get("tcp") or {}).get("xyz_m")
        if cur_xyz is None:
            raise ToolError(f"{arm}: TCP pose unavailable")
        target_xyz = [cur_xyz[0] + dx_m, cur_xyz[1] + dy_m, cur_xyz[2] + dz_m]
        if target_xyz[2] < MIN_SAFE_Z_M:
            raise ToolError(
                f"Target z={target_xyz[2]:.3f} m is below tabletop safety floor ({MIN_SAFE_Z_M} m)."
            )

        state = api.post_json(
            f"/api/arms/{arm}/cartesian/delta",
            {"dxyz_m": [dx_m, dy_m, dz_m], "drpy_deg": [droll_deg, dpitch_deg, dyaw_deg]},
        )
        if wait:
            state = api.wait_cartesian_settled(arm, target_xyz)
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def move_tcp_pose(
        arm: str,
        xyz_m: list[float],
        rpy_deg: list[float] | None = None,
        max_step_m: float = 0.25,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Move TCP to an absolute pose in base_link frame after IK reachability & step-size checks."""
        if len(xyz_m) != 3:
            raise ToolError("xyz_m must have 3 floats [x, y, z] in meters")
        if xyz_m[2] < MIN_SAFE_Z_M:
            raise ToolError(
                f"Target z={xyz_m[2]:.3f} m is below tabletop safety floor ({MIN_SAFE_Z_M} m)."
            )

        state = _ensure_cartesian(arm)
        cur_xyz = (state.get("tcp") or {}).get("xyz_m")
        step_cap = min(max(0.05, float(max_step_m)), MAX_ABS_STEP_M)
        if cur_xyz is not None:
            dist = math.dist(cur_xyz, xyz_m)
            if dist > step_cap + 1e-6:
                raise ToolError(
                    f"Target is {dist:.3f} m away (limit {step_cap:.2f} m). "
                    "Move via intermediate waypoints or `move_tcp_delta`."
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
        if wait:
            state = api.wait_cartesian_settled(arm, xyz_m, timeout_s=5.0)
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def set_gripper(
        arm: str,
        opening: float,
        force_scale: float | None = None,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Set Dex1-1 gripper opening (0.0=closed .. 1.0=open) with compliance & grasp verification.

        Optional `force_scale` in [0.25..1.0]: 0.4=gentle, 0.7=standard, 1.0=firm.
        Inspect `gripper.grasping` in the response to confirm whether an object is held.
        """
        clamped = max(0.0, min(1.0, float(opening)))
        payload: dict[str, Any] = {"opening": clamped}
        if force_scale is not None:
            payload["force_scale"] = max(0.25, min(1.0, float(force_scale)))
        state = api.post_json(f"/api/arms/{arm}/gripper", payload)
        if wait:
            state = api.wait_gripper(arm, clamped)
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def list_poses(arm: str) -> dict[str, Any]:
        """List built-in ('home', 'last') and user-saved named poses for the arm."""
        book = api.get_json(f"/api/arms/{arm}/poses")
        return {
            "arm": arm,
            "builtin": ["home"] + (["last"] if book.get("last") else []),
            "last": book.get("last"),
            "saved": book.get("saved", []),
        }

    @mcp.tool()
    def go_to_pose(
        arm: str,
        target: str = "home",
        restore_gripper: bool = False,
        wait: bool = True,
    ) -> dict[str, Any]:
        """Smoothly move via synchronized 7-axis S-curve to 'home', 'last', or a saved pose name."""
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
        return _compact_arm_state(state, camera_info=api.get_camera_info(arm))

    @mcp.tool()
    def start_recording(arm: str, task: str, record_video: bool = True) -> dict[str, Any]:
        """Start 30 Hz LeRobot v2.1 Parquet + MP4 trajectory recording to collect VLA training data."""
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
        """Immediately cut motor torque (mode=0) on all arms and stop any playback."""
        res = api.post_json("/api/estop")
        return {
            "stopped": True,
            "arms": {name: st["mode"] for name, st in res.get("arms", {}).items()},
        }

    return mcp
