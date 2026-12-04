"""Tests for FastAPI REST + WebSocket teleop server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from r1_control.config import load_config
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
