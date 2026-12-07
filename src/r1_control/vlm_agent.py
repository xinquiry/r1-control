"""In-process Route 2 VLM Tool-Calling Agent runner for Web UI, REST API, and CLI.

Connects an OpenAI-compatible multimodal VLM endpoint (default: Qwen4-35B-A3B-FP8 on
Inspire RTX 4090 48 GB) directly to our ``r1-mcp-route2-v1`` MCP toolset (pure VLM,
strictly NO System 1 VLA tools) so Web Studio users get live step-by-step reasoning,
tool-call visibility, LeRobot recording, and one-click hardware E-STOP protection.

Credentials and defaults are read exclusively from environment variables:
  - ``VLM_API_KEY`` (falls back to ``INF_API_KEY``): Bearer API key (never exposed to UI)
  - ``VLM_BASE_URL``: OpenAI-compatible ``/v1`` base URL
  - ``VLM_MODEL``: Model ID (default: ``qwen4-35b-a3b``)
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from .camera import CameraManager
from .controller import ControlMode
from .manager import ArmManager
from .mcp_server import PROTOCOL_VERSIONS, create_mcp_server, export_tool_schemas
from .recording import TrajectoryRecorder

DEFAULT_VLM_BASE_URL = "https://9gpab9mp99djccqqjb89kqgcb8m5bgkh.openapi-qb-nat2.sii.edu.cn/v1"
DEFAULT_VLM_MODEL = "qwen4-35b-a3b"
DEFAULT_VLM_PROMPT = "请观察当前视野，小步对准并轻柔抓取前方的胶头滴管，确认抓稳后安全抬起 10 cm。"

ReasoningEffort = Literal["low", "high", "xhigh", "none"]
InitialView = Literal["wrist", "multi_view"]

AUTO_IMAGE_SAFETY_CAP = 16


def _extract_mcp_parts(result: Any) -> tuple[str, list[tuple[str, str]]]:
    """Split MCP CallToolResult into (joined_text, [(mime_type, base64_data), ...])."""
    texts: list[str] = []
    images: list[tuple[str, str]] = []
    for item in getattr(result, "content", []) or []:
        item_type = getattr(item, "type", None)
        if item_type == "text":
            texts.append(str(getattr(item, "text", "")))
        elif item_type == "image":
            mime = str(getattr(item, "mimeType", None) or getattr(item, "mime_type", "image/jpeg"))
            data = str(getattr(item, "data", ""))
            if data:
                images.append((mime, data))
    if not texts and getattr(result, "structured_content", None) is not None:
        texts.append(json.dumps(result.structured_content, ensure_ascii=False))
    return ("\n".join(texts) if texts else "{}"), images


def _trim_images_for_request(
    history: list[dict[str, Any]],
    *,
    max_images: int,
) -> list[dict[str, Any]]:
    """Build a request message list keeping only the last ``limit`` images without mutating history.

    When ``max_images <= 0``, keeps up to ``AUTO_IMAGE_SAFETY_CAP`` images so vLLM
    Prefix Caching stays 100% hot throughout typical 8-20 turn tasks while staying safely
    inside 32K context.
    """
    limit = max_images if max_images > 0 else AUTO_IMAGE_SAFETY_CAP
    img_positions: list[tuple[int, int]] = []
    for m_idx, msg in enumerate(history):
        content = msg.get("content")
        if isinstance(content, list):
            for p_idx, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    img_positions.append((m_idx, p_idx))
    if len(img_positions) <= limit:
        return history

    drop_set = set(img_positions[:-limit])
    out: list[dict[str, Any]] = []
    for m_idx, msg in enumerate(history):
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_parts = []
        omitted = 0
        for p_idx, part in enumerate(content):
            if (m_idx, p_idx) in drop_set:
                omitted += 1
            else:
                new_parts.append(part)
        if omitted:
            new_parts.append(
                {
                    "type": "text",
                    "text": f"[{omitted} earlier frame(s) omitted to stay within context budget]",
                }
            )
        out.append({**msg, "content": new_parts})
    return out


def _summarize_tool_result(text: str, image_count: int) -> str:
    try:
        obj = json.loads(text)
    except Exception:
        return text[:180]
    parts: list[str] = []
    if isinstance(obj, dict):
        xyz = obj.get("tcp_xyz_m")
        if isinstance(xyz, list) and len(xyz) == 3:
            parts.append(f"xyz=[{xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}]")
        motion = obj.get("motion")
        if isinstance(motion, dict):
            if "position_error_mm" in motion:
                parts.append(f"err={motion['position_error_mm']}mm")
            if "waypoints_completed" in motion:
                parts.append(f"wp={motion['waypoints_completed']}/{motion['waypoints_total']}")
        gf = obj.get("grasp_feedback")
        if isinstance(gf, dict):
            parts.append(
                f"open={gf.get('opening_after')} dTau={gf.get('delta_tau_nm')} "
                f"contact={gf.get('contact_suspected')}"
            )
        elif isinstance(obj.get("gripper"), dict) and obj["gripper"].get("opening") is not None:
            parts.append(f"grip={obj['gripper']['opening']:.3f}")
        if obj.get("fault"):
            parts.append(f"FAULT={obj['fault']}")
    if image_count:
        parts.append(f"+{image_count}img")
    return " · ".join(parts) if parts else text[:160]


class VlmAgentRunner:
    """Runs Route 2 closed-loop VLM tool-calling rollouts via ``r1-mcp-route2-v1``."""

    def __init__(
        self,
        manager: ArmManager,
        cameras: CameraManager,
        *,
        local_server_url: str = "http://127.0.0.1:8090",
        recorder: TrajectoryRecorder | None = None,
        traces_dir: Path | None = None,
        mcp_http_client: httpx.Client | None = None,
        llm_http_client: httpx.Client | None = None,
    ) -> None:
        self.manager = manager
        self.cameras = cameras
        self.recorder = recorder
        self._local_server_url = local_server_url.rstrip("/")
        self._traces_dir = traces_dir or (manager.config.recordings_dir.parent / "vlm_traces")
        self._mcp_http_client = mcp_http_client
        self._llm_http_client = llm_http_client

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._phase: str = "idle"  # idle | running | stopping
        self._arm_name: str | None = None
        self._profile: Literal["route2"] = "route2"
        self._base_url: str = os.environ.get("VLM_BASE_URL", DEFAULT_VLM_BASE_URL).strip()
        self._model: str = os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL).strip()
        self._prompt: str = os.environ.get("VLM_DEFAULT_PROMPT", DEFAULT_VLM_PROMPT).strip()
        self._reasoning_effort: ReasoningEffort = "low"
        self._max_steps: int = 25
        self._max_images_in_context: int = 0  # 0 = keep all up to AUTO_IMAGE_SAFETY_CAP (max Prefix Cache hit)
        self._initial_view: InitialView = "wrist"
        self._temperature: float = 0.2
        self._record_video: bool = True

        self._start_t: float = 0.0
        self._step: int = 0
        self._tool_calls_count: int = 0
        self._last_llm_ms: float | None = None
        self._total_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._last_models: list[str] = []
        self._final_message: str | None = None
        self._error: str | None = None
        self._last_episode: dict[str, Any] | None = None
        self._trace_path: str | None = None
        self._events: list[dict[str, Any]] = []

    @staticmethod
    def _api_key() -> str:
        return (os.environ.get("VLM_API_KEY") or os.environ.get("INF_API_KEY") or "").strip()

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            active = self._phase in ("running", "stopping")
            elapsed = (
                (time.monotonic() - self._start_t)
                if (active and self._start_t > 0)
                else 0.0
            )
            return {
                "active": active,
                "phase": self._phase,
                "arm": self._arm_name,
                "profile": self._profile,
                "protocol_version": PROTOCOL_VERSIONS[self._profile],
                "base_url": self._base_url,
                "model": self._model,
                "api_key_configured": bool(self._api_key()),
                "prompt": self._prompt,
                "reasoning_effort": self._reasoning_effort,
                "max_steps": self._max_steps,
                "max_images_in_context": self._max_images_in_context,
                "initial_view": self._initial_view,
                "temperature": round(self._temperature, 2),
                "record_video": self._record_video,
                "step": self._step,
                "tool_calls_count": self._tool_calls_count,
                "elapsed_s": round(elapsed, 1),
                "last_llm_ms": round(self._last_llm_ms, 1) if self._last_llm_ms is not None else None,
                "total_prompt_tokens": self._total_prompt_tokens,
                "total_completion_tokens": self._total_completion_tokens,
                "available_models": list(self._last_models),
                "final_message": self._final_message,
                "error": self._error,
                "last_episode": self._last_episode,
                "trace_path": self._trace_path,
                "events": list(self._events[-24:]),
            }

    def check_health(
        self,
        base_url: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError(
                "Server environment variable VLM_API_KEY / INF_API_KEY is not set"
            )
        url = (base_url or self._base_url).strip().rstrip("/")
        if not url:
            raise ValueError("VLM Base URL must not be empty")
        t0 = time.monotonic()
        if self._llm_http_client is not None:
            r = self._llm_http_client.get(
                f"{url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=15.0,
            )
            r.raise_for_status()
            info = r.json()
        else:
            with httpx.Client(
                base_url=url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=15.0,
            ) as client:
                r = client.get("/models")
                r.raise_for_status()
                info = r.json()
        rtt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        models = [
            str(m.get("id"))
            for m in (info.get("data") or [])
            if isinstance(m, dict) and m.get("id")
        ]
        with self._lock:
            self._base_url = url
            if model and model.strip():
                self._model = model.strip()
            elif models and self._model not in models:
                self._model = models[0]
            self._last_models = models
            self._error = None
        return {
            "ok": True,
            "rtt_ms": rtt_ms,
            "base_url": url,
            "models": models,
            "state": self.state_dict(),
        }

    def start(
        self,
        arm_name: str,
        *,
        prompt: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: ReasoningEffort = "low",
        max_steps: int = 25,
        max_images_in_context: int = 0,
        initial_view: InitialView = "wrist",
        temperature: float = 0.2,
        record_video: bool = True,
    ) -> dict[str, Any]:
        if not self._api_key():
            raise RuntimeError("VLM_API_KEY / INF_API_KEY is not configured in server environment")
        ctrl = self.manager.get(arm_name)
        if not ctrl.is_connected:
            raise RuntimeError(f"{arm_name}: connect arm before starting VLM Agent")
        if ctrl.mode in (ControlMode.FAULT, ControlMode.SETTLING):
            raise RuntimeError(f"{arm_name}: clear faults / wait for settling before starting VLM Agent")

        with self._lock:
            if self._phase != "idle":
                raise RuntimeError(f"VLM Agent is already active ({self._phase})")
            clean_url = (base_url or self._base_url).strip().rstrip("/")
            if not clean_url:
                raise ValueError("VLM Base URL must not be empty")
            clean_model = (model or self._model).strip()
            if not clean_model:
                raise ValueError("VLM Model ID must not be empty")
            clean_prompt = (prompt if prompt is not None else self._prompt).strip() or DEFAULT_VLM_PROMPT

            self._phase = "running"
            self._arm_name = arm_name
            self._base_url = clean_url
            self._model = clean_model
            self._prompt = clean_prompt
            self._reasoning_effort = reasoning_effort
            self._max_steps = max(1, min(80, int(max_steps)))
            self._max_images_in_context = max(0, min(16, int(max_images_in_context)))
            self._initial_view = initial_view
            self._temperature = max(0.0, min(1.5, float(temperature)))
            self._record_video = bool(record_video)

            self._start_t = time.monotonic()
            self._step = 0
            self._tool_calls_count = 0
            self._last_llm_ms = None
            self._total_prompt_tokens = 0
            self._total_completion_tokens = 0
            self._final_message = None
            self._error = None
            self._last_episode = None
            self._trace_path = None
            self._events = []
            self._stop_evt.clear()

            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"r1-vlm-{arm_name}",
                daemon=True,
            )
            self._thread.start()
            return self.state_dict()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        with self._lock:
            if self._phase == "running":
                self._phase = "stopping"
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=4.0)
        return self.state_dict()

    def _append_event(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > 40:
                self._events = self._events[-40:]

    def _run_loop(self) -> None:
        with self._lock:
            arm_name = self._arm_name or ""
            base_url = self._base_url
            model = self._model
            prompt = self._prompt
            reasoning_effort = self._reasoning_effort
            max_steps = self._max_steps
            max_images = self._max_images_in_context
            initial_view = self._initial_view
            temperature = self._temperature
            record_video = self._record_video

        api_key = self._api_key()
        ctrl = self.manager.arms.get(arm_name)
        if ctrl is None:
            with self._lock:
                self._error = f"Unknown arm '{arm_name}'"
                self._phase = "idle"
                self._thread = None
            return

        recording_started = False
        trace_file = None
        owns_llm_client = self._llm_http_client is None
        llm_client = self._llm_http_client or httpx.Client(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=90.0,
        )

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        status_label = "completed"

        try:
            # Open JSONL trace log for offline audit & Route 2 SFT/GRPO data collection
            self._traces_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            trace_path = self._traces_dir / f"vlm_{ts}_{arm_name}.jsonl"
            trace_file = trace_path.open("w", encoding="utf-8")
            with self._lock:
                self._trace_path = str(trace_path)

            def _write_trace(rec: dict[str, Any]) -> None:
                if trace_file is not None:
                    trace_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    trace_file.flush()

            _write_trace(
                {
                    "type": "session_start",
                    "timestamp": datetime.now().isoformat(),
                    "protocol_version": PROTOCOL_VERSIONS[self._profile],
                    "profile": self._profile,
                    "arm": arm_name,
                    "base_url": base_url,
                    "model": model,
                    "reasoning_effort": reasoning_effort,
                    "max_steps": max_steps,
                    "max_images_in_context": max_images,
                    "initial_view": initial_view,
                    "temperature": temperature,
                    "prompt": prompt,
                }
            )

            # Optional automatic LeRobot 30 Hz recording
            if record_video and self.recorder is not None:
                try:
                    if not self.recorder.state_dict().get("recording"):
                        self.recorder.start(
                            arm_name,
                            task=f"vlm_route2[{model}]: {prompt}",
                            record_video=True,
                        )
                        recording_started = True
                except Exception:
                    recording_started = False

            # Build genuine Route 2 MCP server & OpenAI tool schemas
            mcp = create_mcp_server(
                base_url=self._local_server_url,
                profile="route2",
                http_client=self._mcp_http_client,
            )
            schema_bundle = export_tool_schemas(profile="route2", schema_format="openai")
            openai_tools = schema_bundle["tools"]

            # Capture initial observation automatically before Turn 1
            init_tool = "capture_multi_view" if initial_view == "multi_view" else "capture_camera"
            init_args: dict[str, Any] = {"arm": arm_name, "overlay_grid": True}
            if init_tool == "capture_multi_view":
                init_args["include_depth"] = False
            init_res = loop.run_until_complete(mcp.call_tool(init_tool, init_args))
            init_text, init_imgs = _extract_mcp_parts(init_res)

            user_parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Target arm: `{arm_name}` (already connected; trajectory recording is "
                        "managed by the host — do NOT call `disconnect_arm`, `start_recording`, "
                        "or `stop_recording`).\n"
                        f"User task: {prompt}\n\n"
                        f"Initial observation ({init_tool}):\n{init_text}"
                    ),
                }
            ]
            for mime, b64 in init_imgs:
                user_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                )

            history: list[dict[str, Any]] = [
                {"role": "system", "content": schema_bundle["instructions"]},
                {"role": "user", "content": user_parts},
            ]

            self._append_event(
                {
                    "step": 0,
                    "kind": "init",
                    "summary": f"{init_tool}: {_summarize_tool_result(init_text, len(init_imgs))}",
                    "elapsed_s": round(time.monotonic() - self._start_t, 1),
                }
            )

            for step_idx in range(1, max_steps + 1):
                if self._stop_evt.is_set():
                    status_label = "stopped"
                    break
                if not ctrl.is_connected or ctrl.mode in (ControlMode.FAULT, ControlMode.SETTLING):
                    status_label = "error"
                    with self._lock:
                        self._error = f"{arm_name}: aborted (mode={ctrl.mode.value})"
                    break

                with self._lock:
                    self._step = step_idx

                req_messages = _trim_images_for_request(history, max_images=max_images)
                req_body: dict[str, Any] = {
                    "model": model,
                    "messages": req_messages,
                    "tools": openai_tools,
                    "tool_choice": "auto",
                    "temperature": temperature,
                    "max_tokens": 1024,
                    "reasoning_effort": reasoning_effort,
                }

                t0 = time.monotonic()
                if self._llm_http_client is not None:
                    resp = llm_client.post(
                        f"{base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json=req_body,
                    )
                else:
                    resp = llm_client.post("/chat/completions", json=req_body)
                resp.raise_for_status()
                llm_ms = (time.monotonic() - t0) * 1000.0
                data = resp.json()

                usage = data.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens") or 0)
                c_tok = int(usage.get("completion_tokens") or 0)

                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                reasoning = str(msg.get("reasoning_content") or "").strip()
                content = str(msg.get("content") or "").strip()
                tool_calls = msg.get("tool_calls") or []

                with self._lock:
                    self._last_llm_ms = llm_ms
                    self._total_prompt_tokens += p_tok
                    self._total_completion_tokens += c_tok

                assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
                if tool_calls:
                    assistant_entry["tool_calls"] = tool_calls
                history.append(assistant_entry)

                if not tool_calls:
                    with self._lock:
                        self._final_message = content or "(Task completed without final text)"
                    ev = {
                        "step": step_idx,
                        "kind": "final",
                        "llm_ms": round(llm_ms, 1),
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "reasoning": reasoning[:240],
                        "content": content[:400],
                        "elapsed_s": round(time.monotonic() - self._start_t, 1),
                    }
                    self._append_event(ev)
                    _write_trace({"type": "step", **ev, "full_reasoning": reasoning, "full_content": content})
                    status_label = "completed"
                    break

                # Execute each tool call sequentially against Route 2 MCP
                turn_images: list[tuple[str, str]] = []
                tool_summaries: list[str] = []
                called_names: list[str] = []
                trace_results: list[dict[str, Any]] = []

                for tc in tool_calls:
                    if self._stop_evt.is_set():
                        status_label = "stopped"
                        break
                    tc_id = str(tc.get("id") or f"call_{step_idx}")
                    fn_obj = tc.get("function") or {}
                    fn_name = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments")
                    called_names.append(fn_name)

                    try:
                        parsed_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str) and raw_args.strip()
                            else (raw_args if isinstance(raw_args, dict) else {})
                        )
                    except Exception as exc:
                        err_text = json.dumps({"error": f"Invalid JSON arguments: {exc}"})
                        history.append({"role": "tool", "tool_call_id": tc_id, "content": err_text})
                        tool_summaries.append(f"{fn_name}: JSON_ERR")
                        trace_results.append({"name": fn_name, "error": str(exc)})
                        continue

                    try:
                        res = loop.run_until_complete(mcp.call_tool(fn_name, parsed_args))
                        res_text, res_imgs = _extract_mcp_parts(res)
                    except Exception as exc:
                        res_text = json.dumps({"error": str(exc)}, ensure_ascii=False)
                        res_imgs = []

                    with self._lock:
                        self._tool_calls_count += 1

                    history.append({"role": "tool", "tool_call_id": tc_id, "content": res_text})
                    turn_images.extend(res_imgs)
                    arg_brief = json.dumps(parsed_args, ensure_ascii=False)
                    if len(arg_brief) > 90:
                        arg_brief = arg_brief[:87] + "..."
                    tool_summaries.append(
                        f"{fn_name}({arg_brief}) → {_summarize_tool_result(res_text, len(res_imgs))}"
                    )
                    trace_results.append(
                        {
                            "name": fn_name,
                            "args": parsed_args,
                            "result_text": res_text,
                            "image_count": len(res_imgs),
                        }
                    )

                if turn_images and not self._stop_evt.is_set():
                    obs_parts: list[dict[str, Any]] = [
                        {
                            "type": "text",
                            "text": f"[Inline observation after {', '.join(called_names)}]",
                        }
                    ]
                    for mime, b64 in turn_images:
                        obs_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            }
                        )
                    history.append({"role": "user", "content": obs_parts})

                ev = {
                    "step": step_idx,
                    "kind": "tool",
                    "llm_ms": round(llm_ms, 1),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning": reasoning[:240],
                    "tools": tool_summaries,
                    "elapsed_s": round(time.monotonic() - self._start_t, 1),
                }
                self._append_event(ev)
                _write_trace(
                    {
                        "type": "step",
                        "step": step_idx,
                        "llm_ms": round(llm_ms, 1),
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "reasoning": reasoning,
                        "content": content,
                        "tool_results": trace_results,
                        "elapsed_s": round(time.monotonic() - self._start_t, 1),
                    }
                )
            else:
                status_label = "max_steps"
                with self._lock:
                    if not self._final_message:
                        self._final_message = f"Reached max_steps={max_steps} limit."

            _write_trace(
                {
                    "type": "session_end",
                    "status": status_label,
                    "steps": self._step,
                    "tool_calls": self._tool_calls_count,
                    "total_prompt_tokens": self._total_prompt_tokens,
                    "total_completion_tokens": self._total_completion_tokens,
                    "elapsed_s": round(time.monotonic() - self._start_t, 2),
                    "final_message": self._final_message,
                    "error": self._error,
                }
            )
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            if trace_file is not None:
                try:
                    trace_file.close()
                except Exception:
                    pass
            if owns_llm_client:
                llm_client.close()
            try:
                loop.close()
            except Exception:
                pass
            # Hold position safely (never cut torque while holding an object or lifted in air)
            try:
                if ctrl.is_connected and ctrl.mode in (ControlMode.JOINT, ControlMode.CARTESIAN):
                    ctrl.set_mode(ControlMode.HOLD)
            except Exception:
                pass
            saved_ep: dict[str, Any] | None = None
            if recording_started and self.recorder is not None:
                try:
                    saved_ep = self.recorder.stop(discard=False)
                except Exception:
                    saved_ep = None
            with self._lock:
                if saved_ep is not None:
                    self._last_episode = saved_ep
                self._phase = "idle"
                self._thread = None
