"""Tests for FastAPI REST + WebSocket teleop server."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from r1_control.config import load_config
from r1_control.gamepad import (
    _is_ignored_device_name,
    resolve_axis_indices,
    resolve_button_indices,
)
from r1_control.manager import ArmManager
from r1_control.server import create_app


def test_rest_and_websocket_flow():
    mgr = ArmManager(load_config(), mock=True)
    app = create_app(mgr)

    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "R1-7A Control Studio" in r.text

        r = client.get("/api/arms")
        assert r.status_code == 200
        data = r.json()
        assert data["mock"] is True
        assert set(data["arms"].keys()) == {"arm1", "arm2", "arm3", "arm4"}

        # STL mesh serving directly from r1-7a_sdk tarball & dex1_1_service submodule
        r = client.get("/api/meshes/right/base_link.stl")
        assert r.status_code == 200
        assert r.headers["content-type"] == "model/stl"
        assert len(r.content) > 10000
        r = client.get("/api/meshes/dex1/base_link.stl")
        assert r.status_code == 200
        assert r.headers["content-type"] == "model/stl"
        assert len(r.content) > 10000

        # Cameras endpoint + mock JPEG snapshot
        r = client.get("/api/cameras")
        assert r.status_code == 200
        cams = r.json()["cameras"]
        assert "arm2" in cams and "arm4" in cams
        r = client.get("/api/cameras/arm4/snapshot")
        assert r.status_code == 200
        assert r.headers["content-type"] == "image/jpeg"
        assert r.content[:2] == b"\xff\xd8"

        # Connect arm4 & preview IK
        r = client.post("/api/arms/arm4/connect")
        assert r.status_code == 200
        tcp = r.json()["tcp"]
        xyz = tcp["xyz_m"]

        r = client.post(
            "/api/arms/arm4/ik/preview",
            json={"xyz_m": [xyz[0] + 0.015, xyz[1], xyz[2]]},
        )
        assert r.status_code == 200
        assert r.json()["converged"] is True

        # WebSocket telemetry & twist command
        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "state"
            assert msg["arms"]["arm4"]["connected"] is True
            ws.send_json({"type": "twist", "arm": "arm4", "twist": [0.02, 0, 0, 0, 0, 0]})
            ws.send_json({"type": "gripper", "arm": "arm4", "opening": 0.8})
            ws.send_json({"type": "estop"})

        r = client.get("/api/gamepad")
        assert r.status_code == 200
        assert "connected" in r.json()
        r = client.post("/api/gamepad/bind", json={"arm": "arm4", "require_deadman": True})
        assert r.status_code == 200
        assert r.json()["bound_arm"] == "arm4"

        r = client.post("/api/arms/arm4/disconnect")
        assert r.status_code == 200
        assert r.json()["connected"] is False

        # Dynamic backend switcher returns cleanly
        r = client.post("/api/system/backend", json={"mode": "sim"})
        assert r.status_code == 200
        assert r.json()["mock"] is True


def test_pose_persistence_auto_save_and_restore(tmp_path):
    cfg = load_config()
    fast_arm = cfg.get_arm("arm4").model_copy(
        update={
            "settle_kp_ramp_s": 0.05,
            "settle_gravity_fade_s": 0.15,
            "settle_hold_s": 0.05,
            "settle_timeout_s": 1.5,
        }
    )
    cfg.arms["arm4"] = fast_arm
    cfg.poses_file = tmp_path / "poses.json"

    mgr = ArmManager(cfg, mock=True)
    app = create_app(mgr)

    with TestClient(app) as client:
        assert client.post("/api/arms/arm4/connect").status_code == 200
        assert client.post("/api/arms/arm4/mode", json={"mode": "hold"}).status_code == 200

        # Save a custom pose
        r = client.post("/api/arms/arm4/poses", json={"name": "ready"})
        assert r.status_code == 200
        assert len(r.json()["saved"]) == 1
        assert r.json()["saved"][0]["name"] == "ready"

        # Graceful disconnect from HOLD auto-saves `last` pose and completes settling
        r = client.post("/api/arms/arm4/disconnect")
        assert r.status_code == 200
        assert r.json()["connected"] is False

        book = client.get("/api/arms/arm4/poses").json()
        assert book["last"] is not None
        assert len(book["last"]["q_rad"]) == 7

        # Reconnect and restore `last` pose, plus return home with settle_and_disconnect
        assert client.post("/api/arms/arm4/connect").status_code == 200
        r = client.post("/api/arms/arm4/poses/restore", json={"target": "last"})
        assert r.status_code == 200
        assert r.json()["mode"] == "joint"

        r = client.post(
            "/api/arms/arm4/poses/restore",
            json={"target": "home", "settle_and_disconnect": True},
        )
        assert r.status_code == 200
        assert r.json()["mode"] == "joint"

        # Delete custom pose cleanly
        r = client.delete("/api/arms/arm4/poses/ready")
        assert r.status_code == 200
        assert r.json()["saved"] == []


def test_linux_gamepad_mapping_shanwan_and_xpad():
    assert _is_ignored_device_name("mouce-library-fake-mouse") is True
    assert _is_ignored_device_name("SHANWAN Android Gamepad") is False

    # SHANWAN Android (2563:0526): [ABS_X, ABS_Y, ABS_Z, ABS_RZ, ABS_GAS, ABS_BRAKE, HAT0X, HAT0Y]
    am_sw = resolve_axis_indices([0, 1, 2, 5, 9, 10, 16, 17])
    assert am_sw == {"lx": 0, "ly": 1, "rx": 2, "ry": 3, "lt": 5, "rt": 4}
    bm_sw = resolve_button_indices(
        [0x130, 0x131, 0x132, 0x133, 0x134, 0x135, 0x136, 0x137, 0x138, 0x139, 0x13A, 0x13B]
    )
    assert bm_sw == {"a": 0, "b": 1, "x": 3, "y": 4, "lb": 6, "rb": 7, "select": 10, "start": 11}

    # Xbox 360 xpad (045e:028e): [ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ, HAT0X, HAT0Y]
    am_xb = resolve_axis_indices([0, 1, 2, 3, 4, 5, 16, 17])
    assert am_xb == {"lx": 0, "ly": 1, "rx": 3, "ry": 4, "lt": 2, "rt": 5}
    bm_xb = resolve_button_indices(
        [0x130, 0x131, 0x133, 0x134, 0x136, 0x137, 0x13A, 0x13B, 0x13C, 0x13D, 0x13E]
    )
    assert bm_xb == {"a": 0, "b": 1, "x": 2, "y": 3, "lb": 4, "rb": 5, "select": 6, "start": 7}


def test_one_button_home_and_record_toggle(tmp_path):
    cfg = load_config()
    cfg.poses_file = tmp_path / "poses.json"
    cfg.recordings_dir = tmp_path / "recordings"
    mgr = ArmManager(cfg, mock=True)
    app = create_app(mgr)

    with TestClient(app) as client:
        assert client.post("/api/arms/arm4/connect").status_code == 200
        assert (
            client.post(
                "/api/recordings/config",
                json={"task": "pick up the striped cup", "record_video": True},
            ).status_code
            == 200
        )

        # Press Y #1 -> auto-home, switch to cartesian, and start recording
        r1 = client.post("/api/recordings/toggle", json={"arm": "arm4", "discard": False})
        assert r1.status_code == 200

        deadline = time.monotonic() + 5.0
        rec = {}
        while time.monotonic() < deadline:
            rec = client.get("/api/recordings").json()["recording"]
            if rec["recording"]:
                break
            time.sleep(0.05)
        assert rec["recording"] is True
        assert rec["task"] == "pick up the striped cup"
        assert client.get("/api/arms").json()["arms"]["arm4"]["mode"] == "cartesian"

        time.sleep(0.35)

        # Press Y #2 -> stop & save episode, then auto-home
        r2 = client.post("/api/recordings/toggle", json={"arm": "arm4", "discard": False})
        assert r2.status_code == 200

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            rec = client.get("/api/recordings").json()["recording"]
            if not rec["recording"] and not rec["saving"]:
                break
            time.sleep(0.05)
        assert rec["last_event"] == "saved"
        eps = client.get("/api/recordings").json()["episodes"]
        assert len(eps) == 1
        assert eps[0]["task"] == "pick up the striped cup"
        assert eps[0]["has_wrist_video"] is True
        assert eps[0]["has_scene_video"] is True


def test_scene_rgbd_camera_endpoints():
    cfg = load_config()
    mgr = ArmManager(cfg, mock=True)
    app = create_app(mgr)

    with TestClient(app) as client:
        cams = client.get("/api/cameras").json()["cameras"]
        assert "scene" in cams
        assert cams["scene"]["role"] == "scene"
        assert cams["scene"]["depth_supported"] is True

        # Scene RGB snapshot
        r_rgb = client.get("/api/cameras/scene/snapshot")
        assert r_rgb.status_code == 200
        assert r_rgb.headers["content-type"].startswith("image/jpeg")
        assert len(r_rgb.content) > 500

        # Scene colorized depth snapshot (with 3x3 overlay)
        r_dep = client.get("/api/cameras/scene/depth/snapshot?overlay_grid=true")
        assert r_dep.status_code == 200
        assert r_dep.headers["content-type"].startswith("image/jpeg")
        assert len(r_dep.content) > 500

        # Scene metric depth summary + arbitrary (u, v) sampling
        r_sum = client.get("/api/cameras/scene/depth/summary?points=0.5,0.46;0.28,0.65")
        assert r_sum.status_code == 200
        body = r_sum.json()
        assert body["depth_supported"] is True
        assert 0.5 < body["center_m"] < 1.5
        assert len(body["grid_m"]) == 9
        assert len(body["sampled_points"]) == 2
        assert abs(body["sampled_points"][0]["depth_m"] - 0.78) < 0.05
        assert abs(body["sampled_points"][1]["depth_m"] - 0.68) < 0.05

        # Wrist camera has no depth -> clean 404
        assert client.get("/api/cameras/arm4/depth/snapshot").status_code == 404
        assert client.get("/api/cameras/arm4/depth/summary").status_code == 404
