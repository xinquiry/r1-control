"""Tests for the Route 2 VLM Tool-Calling Agent runner and FastAPI endpoints."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from r1_control.camera import CameraManager
from r1_control.config import load_config
from r1_control.manager import ArmManager
from r1_control.server import create_app
from r1_control.vlm_agent import VlmAgentRunner, _trim_images_for_request


def test_trim_images_for_request_keeps_most_recent():
    history = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "frame 1"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "frame 2"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BBB"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "frame 3"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,CCC"}},
            ],
        },
    ]
    trimmed = _trim_images_for_request(history, max_images=2)
    imgs = [
        p["image_url"]["url"]
        for m in trimmed
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p.get("type") == "image_url"
    ]
    assert imgs == [
        "data:image/jpeg;base64,BBB",
        "data:image/jpeg;base64,CCC",
    ]
    # Original history must stay intact
    assert any(p.get("type") == "image_url" for p in history[1]["content"])


def test_vlm_agent_runner_end_to_end_route2_loop(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("INF_API_KEY", "test-secret-key")
    cfg = load_config()
    cfg.poses_file = tmp_path / "poses.json"
    cfg.recordings_dir = tmp_path / "recordings"

    mgr = ArmManager(cfg, mock=True)
    app = create_app(mgr)

    seen_requests: list[dict] = []

    def _mock_llm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b"}]})
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(body)
        turn = len(seen_requests)
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Move slightly up in base frame to inspect.",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "move_tcp_delta",
                                            "arguments": json.dumps(
                                                {
                                                    "arm": "arm4",
                                                    "dz_m": 0.04,
                                                    "frame": "base",
                                                    "observe": "wrist",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 800, "completion_tokens": 60},
                },
            )
        if turn == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Close gripper gently.",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "set_gripper",
                                            "arguments": json.dumps(
                                                {
                                                    "arm": "arm4",
                                                    "opening": 0.25,
                                                    "force_scale": 0.5,
                                                    "observe": "wrist",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 1500, "completion_tokens": 45},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Grasp verified visually.",
                            "content": "任务已完成，已安全抓稳目标。",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 2100, "completion_tokens": 25},
            },
        )

    with TestClient(app) as api_client:
        # Check /api/vlm/status endpoint is live and exposes route2 protocol
        st0 = api_client.get("/api/vlm/status").json()
        assert st0["protocol_version"] == "r1-mcp-route2-v1"
        assert st0["api_key_configured"] is True

        # Connect arm4 first
        assert api_client.post("/api/arms/arm4/connect").status_code == 200
        start_z = api_client.get("/api/arms").json()["arms"]["arm4"]["tcp"]["xyz_m"][2]

        mock_llm = httpx.Client(transport=httpx.MockTransport(_mock_llm_handler))
        cams = CameraManager(cfg, mock=True)
        runner = VlmAgentRunner(
            mgr,
            cams,
            local_server_url="http://testserver",
            traces_dir=tmp_path / "vlm_traces",
            mcp_http_client=api_client,
            llm_http_client=mock_llm,
        )
        try:
            health = runner.check_health("http://mock-vlm/v1", "qwen4-35b-a3b")
            assert health["ok"] is True
            assert health["models"] == ["qwen4-35b-a3b"]

            runner.start(
                "arm4",
                prompt="测试抓取任务",
                base_url="http://mock-vlm/v1",
                model="qwen4-35b-a3b",
                reasoning_effort="low",
                max_steps=6,
                record_video=False,
            )

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                cur = runner.state_dict()
                if not cur["active"]:
                    break
                time.sleep(0.1)

            final = runner.state_dict()
            assert final["active"] is False
            assert final["error"] is None
            assert final["step"] == 3
            assert final["tool_calls_count"] == 2
            assert final["total_prompt_tokens"] == 4400
            assert final["total_completion_tokens"] == 130
            assert "任务已完成" in (final["final_message"] or "")

            # Verify Route 2 protocol purity: 18 tools, zero VLA tools, reasoning_effort forwarded
            assert len(seen_requests) == 3
            tool_names = {t["function"]["name"] for t in seen_requests[0]["tools"]}
            assert len(tool_names) == 18
            assert "run_vla_skill" not in tool_names
            assert seen_requests[0]["reasoning_effort"] == "low"

            # Verify inline wrist images were injected on turns 1, 2, 3 (initial + after move + after grip)
            def _count_imgs(msgs):
                return sum(
                    1
                    for m in msgs
                    if isinstance(m.get("content"), list)
                    for p in m["content"]
                    if p.get("type") == "image_url"
                )

            assert _count_imgs(seen_requests[0]["messages"]) == 1
            assert _count_imgs(seen_requests[1]["messages"]) == 2
            assert _count_imgs(seen_requests[2]["messages"]) == 3

            # Verify arm moved & safely transitioned back to HOLD
            arm_after = api_client.get("/api/arms").json()["arms"]["arm4"]
            assert arm_after["mode"] == "hold"
            assert arm_after["tcp"]["xyz_m"][2] - start_z > 0.02

            # Verify JSONL trace persisted
            trace_file = Path(final["trace_path"])
            assert trace_file.is_file()
            lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
            assert lines[0]["type"] == "session_start"
            assert lines[-1]["type"] == "session_end"
            assert lines[-1]["status"] == "completed"
        finally:
            runner.stop()
            cams.close_all()
            mock_llm.close()
