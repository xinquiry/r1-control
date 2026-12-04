"""End-to-end tests for the R1-7A VLM MCP server against a real FastAPI server instance."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from r1_control.config import load_config
from r1_control.manager import ArmManager
from r1_control.mcp_server import create_mcp_server
from r1_control.server import create_app


def _call_raw(mcp_server, name: str, arguments: dict | None = None):
    return asyncio.run(mcp_server.call_tool(name, arguments or {}))


def _call_json(mcp_server, name: str, arguments: dict | None = None) -> dict:
    res = _call_raw(mcp_server, name, arguments)
    assert not res.is_error, f"Tool {name} failed: {res.content}"
    if res.structured_content is not None:
        return res.structured_content
    return json.loads(res.content[0].text)


def test_mcp_full_vlm_workflow_and_vla_recording(tmp_path):
    cfg = load_config()
    cfg.arms["arm4"] = cfg.get_arm("arm4").model_copy(
        update={
            "settle_kp_ramp_s": 0.05,
            "settle_gravity_fade_s": 0.1,
            "settle_hold_s": 0.05,
            "settle_timeout_s": 1.0,
        }
    )
    cfg.poses_file = tmp_path / "poses.json"
    cfg.recordings_dir = tmp_path / "recordings"

    mgr = ArmManager(cfg, mock=True)
    app = create_app(mgr)

    with TestClient(app) as client:
        mcp = create_mcp_server(base_url="http://testserver", http_client=client)

        tools = asyncio.run(mcp.list_tools())
        tool_names = {t.name for t in tools}
        assert {
            "list_arms",
            "get_robot_state",
            "capture_camera",
            "capture_scene_camera",
            "capture_multi_view",
            "connect_arm",
            "disconnect_arm",
            "check_ik",
            "move_tcp_delta",
            "move_tcp_pose",
            "set_gripper",
            "list_poses",
            "go_to_pose",
            "start_recording",
            "stop_recording",
            "emergency_stop",
        }.issubset(tool_names)

        # 1. Inspect fleet & capabilities (including third-person scene RGB-D camera)
        fleet = _call_json(mcp, "list_arms")
        assert fleet["backend"] == "simulation"
        assert fleet["arms"]["arm4"]["rgb_camera"] is True
        assert fleet["arms"]["arm4"]["depth_supported"] is False
        assert fleet["arms"]["arm3"]["rgb_camera"] is False
        assert "scene" in fleet["scene_cameras"]
        assert fleet["scene_cameras"]["scene"]["rgb_available"] is True
        assert fleet["scene_cameras"]["scene"]["depth_supported"] is True

        # 2. Connect arm4 in safe IDLE
        st = _call_json(mcp, "connect_arm", {"arm": "arm4"})
        assert st["connected"] is True
        assert st["mode"] == "idle"
        assert st["capabilities"]["depth_supported"] is False

        # 3. Capture camera on arm4 (multimodal Text + Image JPEG) and graceful fallback on arm3
        res_arm4 = _call_raw(mcp, "capture_camera", {"arm": "arm4", "overlay_grid": True})
        assert not res_arm4.is_error
        assert len(res_arm4.content) == 2
        meta4 = json.loads(res_arm4.content[0].text)
        assert meta4["camera_available"] is True
        assert meta4["depth_supported"] is False
        assert res_arm4.content[1].mime_type == "image/jpeg"

        res_arm3 = _call_raw(mcp, "capture_camera", {"arm": "arm3"})
        assert not res_arm3.is_error
        assert len(res_arm3.content) == 1
        meta3 = json.loads(res_arm3.content[0].text)
        assert meta3["camera_available"] is False

        # 3b. Capture third-person scene RGB-D camera with custom (u, v) depth queries
        res_scene = _call_raw(
            mcp,
            "capture_scene_camera",
            {
                "camera": "scene",
                "include_depth": True,
                "overlay_grid": True,
                "sample_points": [[0.5, 0.46], [0.28, 0.65]],
            },
        )
        assert not res_scene.is_error
        assert len(res_scene.content) == 3
        meta_scene = json.loads(res_scene.content[0].text)
        assert meta_scene["camera_available"] is True
        assert meta_scene["depth_supported"] is True
        assert meta_scene["images"] == ["scene_rgb", "scene_depth_colormap"]
        assert meta_scene["depth"]["center_m"] is not None
        assert len(meta_scene["depth"]["sampled_points"]) == 2
        assert meta_scene["depth"]["sampled_points"][0]["depth_m"] < 0.85
        assert len(meta_scene["depth"]["sampled_points"][0]["camera_xyz_m"]) == 3
        assert res_scene.content[1].mime_type == "image/jpeg"
        assert res_scene.content[2].mime_type == "image/jpeg"

        # 3c. Capture combined multi-view (wrist RGB + scene RGB + scene depth)
        res_multi = _call_raw(
            mcp,
            "capture_multi_view",
            {"arm": "arm4", "scene_camera": "scene", "include_depth": True},
        )
        assert not res_multi.is_error
        assert len(res_multi.content) == 4
        meta_multi = json.loads(res_multi.content[0].text)
        assert meta_multi["images"] == ["wrist_rgb", "scene_rgb", "scene_depth_colormap"]
        assert meta_multi["wrist"]["camera_available"] is True
        assert meta_multi["scene"]["depth_supported"] is True

        # 4. Start VLA trajectory recording while VLM operates
        rec_start = _call_json(
            mcp,
            "start_recording",
            {"arm": "arm4", "task": "vlm_pick_test", "record_video": True},
        )
        assert rec_start["recording"] is True

        # 5. Safety guard: oversized delta must be rejected
        with pytest.raises(Exception, match="exceeds safety limit"):
            _call_raw(mcp, "move_tcp_delta", {"arm": "arm4", "dx_m": 0.30})

        # 6. Safe bounded delta move + gripper close
        start_z = st["tcp_xyz_m"][2]
        after_move = _call_json(mcp, "move_tcp_delta", {"arm": "arm4", "dz_m": 0.04, "wait": True})
        assert after_move["mode"] == "cartesian"
        assert after_move["tcp_xyz_m"][2] - start_z > 0.02

        after_grip = _call_json(
            mcp, "set_gripper", {"arm": "arm4", "opening": 0.2, "force_scale": 0.4, "wait": True}
        )
        assert after_grip["gripper"]["force_scale"] == 0.4
        assert after_grip["gripper"]["opening"] < 0.35

        # 7. Stop VLA recording and verify Parquet + MP4 episode saved
        rec_stop = _call_json(mcp, "stop_recording", {"discard": False})
        ep = rec_stop["episode"]
        assert ep is not None
        assert ep["task"] == "vlm_pick_test"
        assert ep["has_video"] is True
        assert ep["length"] >= 5

        # 8. Emergency stop (1st press = passive viscous brake settling, 2nd press = instant idle) & disconnect
        estop_res = _call_json(mcp, "emergency_stop")
        assert estop_res["stopped"] is True
        assert estop_res["arms"]["arm4"] in ("settling", "idle")
        estop_hard = _call_json(mcp, "emergency_stop")
        assert estop_hard["arms"]["arm4"] == "idle"
        disc = _call_json(mcp, "disconnect_arm", {"arm": "arm4"})
        assert disc["connected"] is False
