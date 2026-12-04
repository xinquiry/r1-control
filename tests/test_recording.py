"""Tests for LeRobot Parquet + MP4 trajectory storage, recording, and playback."""

from __future__ import annotations

import json
import time

import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from r1_control.config import load_config
from r1_control.manager import ArmManager
from r1_control.server import create_app


def test_lerobot_record_parquet_video_and_replay(tmp_path):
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
        assert client.post("/api/arms/arm4/connect").status_code == 200
        assert client.post("/api/arms/arm4/mode", json={"mode": "joint"}).status_code == 200

        # Start recording with mock wrist camera enabled
        r = client.post(
            "/api/recordings/start",
            json={"arm": "arm4", "task": "pick cube", "record_video": True},
        )
        assert r.status_code == 200
        assert r.json()["recording"] is True
        assert r.json()["record_video"] is True

        # Move arm slightly and close gripper while recording
        assert (
            client.post(
                "/api/arms/arm4/joints",
                json={"q_rad": [0.15, 0.35, 0.0, 0.45, 0.0, -0.25, 0.0]},
            ).status_code
            == 200
        )
        assert client.post("/api/arms/arm4/gripper", json={"opening": 0.2}).status_code == 200
        time.sleep(0.45)

        r = client.post("/api/recordings/stop", json={"discard": False})
        assert r.status_code == 200
        ep = r.json()["episode"]
        assert ep is not None
        assert ep["episode_index"] == 0
        assert ep["task"] == "pick cube"
        assert ep["length"] >= 5
        assert ep["has_video"] is True

        # Verify LeRobot v2.1 directory layout & Parquet schema on disk
        rec_root = tmp_path / "recordings"
        info = json.loads((rec_root / "meta" / "info.json").read_text(encoding="utf-8"))
        assert info["codebase_version"] == "v2.1"
        assert info["total_episodes"] == 1
        assert info["total_frames"] == ep["length"]

        pq_path = rec_root / ep["data_file"]
        assert pq_path.is_file()
        table = pq.read_table(pq_path)
        assert table.num_rows == ep["length"]
        assert set(table.column_names) >= {
            "episode_index",
            "frame_index",
            "timestamp",
            "task_index",
            "observation.state",
            "observation.velocity",
            "observation.effort",
            "observation.tcp_pose",
            "action",
        }
        assert len(table["observation.state"][0].as_py()) == 8
        assert len(table["action"][0].as_py()) == 8

        # Video endpoint serves valid MP4
        vid_res = client.get("/api/recordings/0/video")
        assert vid_res.status_code == 200
        assert vid_res.headers["content-type"] == "video/mp4"
        assert len(vid_res.content) > 500

        # Replay episode on arm4 at 1.5x speed, wait briefly, then stop cleanly
        play_res = client.post(
            "/api/recordings/0/play",
            json={"arm": "arm4", "speed": 1.5, "loop": False},
        )
        assert play_res.status_code == 200
        assert play_res.json()["active"] is True
        time.sleep(0.6)

        ctrl_res = client.post("/api/recordings/playback/control", json={"action": "stop"})
        assert ctrl_res.status_code == 200
        assert ctrl_res.json()["active"] is False

        # Side mismatch guard: arm4 (right) episode must be rejected on arm2 (left)
        assert client.post("/api/arms/arm2/connect").status_code == 200
        bad_play = client.post("/api/recordings/0/play", json={"arm": "arm2"})
        assert bad_play.status_code == 400

        # Delete removes Parquet, MP4, and updates metadata
        del_res = client.delete("/api/recordings/0")
        assert del_res.status_code == 200
        assert not pq_path.exists()
        assert client.get("/api/recordings").json()["episodes"] == []
