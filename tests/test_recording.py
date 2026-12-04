"""Tests for LeRobot Parquet + MP4 trajectory storage, recording, and playback."""

from __future__ import annotations

import json
import time

import cv2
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
        assert ep["has_wrist_video"] is True
        assert ep["has_scene_video"] is True
        assert set(ep["video_keys"]) == {"observation.images.wrist", "observation.images.scene"}

        # Verify LeRobot directory layout, dual-video features, q01/q99 stats & Parquet schema
        rec_root = tmp_path / "recordings"
        info = json.loads((rec_root / "meta" / "info.json").read_text(encoding="utf-8"))
        assert info["codebase_version"] == "v2.1"
        assert info["total_episodes"] == 1
        assert info["total_frames"] == ep["length"]
        assert info["total_videos"] == 2
        assert "observation.images.wrist" in info["features"]
        assert "observation.images.scene" in info["features"]

        # Verify meta/stats.json and meta/episodes_stats.jsonl include pi0.5 q01/q99 quantiles
        stats = json.loads((rec_root / "meta" / "stats.json").read_text(encoding="utf-8"))
        assert "observation.state" in stats and "action" in stats
        for col, dim in (("observation.state", 8), ("action", 8), ("observation.tcp_pose", 6)):
            s = stats[col]
            assert len(s["q01"]) == dim
            assert len(s["q99"]) == dim
            assert len(s["mean"]) == dim
            assert s["count"] == [ep["length"]]
            assert all(lo <= hi for lo, hi in zip(s["q01"], s["q99"], strict=True))
        ep_stats_lines = (rec_root / "meta" / "episodes_stats.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(ep_stats_lines) == 1
        assert json.loads(ep_stats_lines[0])["episode_index"] == 0

        stats_api = client.get("/api/recordings/stats")
        assert stats_api.status_code == 200
        assert "q01" in stats_api.json()["stats"]["action"]

        pq_path = rec_root / ep["data_file"]
        wrist_mp4 = rec_root / ep["wrist_video_file"]
        scene_mp4 = rec_root / ep["scene_video_file"]
        assert pq_path.is_file()
        assert wrist_mp4.is_file()
        assert scene_mp4.is_file()
        table = pq.read_table(pq_path)
        assert table.num_rows == ep["length"]
        # Verify streaming MP4 frame count matches Parquet rows 1:1 for both cameras
        for mp4 in (wrist_mp4, scene_mp4):
            cap = cv2.VideoCapture(str(mp4))
            try:
                n_vid = 0
                while cap.read()[0]:
                    n_vid += 1
            finally:
                cap.release()
            assert n_vid == ep["length"]
        # Temp streaming video directory must be clean after save
        tmp_vid_dir = rec_root / ".tmp_videos"
        assert not tmp_vid_dir.exists() or list(tmp_vid_dir.glob("*.mp4")) == []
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

        # Video endpoint serves valid MP4 for both wrist and scene cameras
        vid_wrist = client.get("/api/recordings/0/video?camera=wrist")
        assert vid_wrist.status_code == 200
        assert vid_wrist.headers["content-type"] == "video/mp4"
        assert len(vid_wrist.content) > 500

        vid_scene = client.get("/api/recordings/0/video?camera=scene")
        assert vid_scene.status_code == 200
        assert vid_scene.headers["content-type"] == "video/mp4"
        assert len(vid_scene.content) > 500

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

        # Delete removes Parquet, both MP4s, and resets stats
        del_res = client.delete("/api/recordings/0")
        assert del_res.status_code == 200
        assert not pq_path.exists()
        assert not wrist_mp4.exists()
        assert not scene_mp4.exists()
        assert client.get("/api/recordings").json()["episodes"] == []
        assert client.get("/api/recordings/stats").json()["stats"] == {}
