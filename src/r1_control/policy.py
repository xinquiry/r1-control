"""In-process closed-loop Pi0.5 VLA policy runner for Web UI and API control.

Credentials and default endpoint are loaded exclusively from environment variables:
  - ``INF_API_KEY``: Bearer API key for the remote Pi0.5 inference endpoint (never exposed to UI)
  - ``PI05_POLICY_URL``: Default HTTP base URL for the inference server
  - ``PI05_DEFAULT_PROMPT``: Default language instruction shown in the Web UI
"""

from __future__ import annotations

import base64
import os
import threading
import time
from typing import Any

import httpx
import numpy as np

from .camera import CameraManager
from .controller import ControlMode
from .manager import ArmManager
from .poses import PoseStore
from .recording import TrajectoryRecorder

DEFAULT_POLICY_URL = "https://pbe8koaqohedchbphcecoopggcqkhgok.openapi-qb-nat2.sii.edu.cn"
DEFAULT_PROMPT = "Pick up the striped cup and place it on the white pad."

DEFAULT_MODEL_PRESETS: tuple[tuple[str, str, str, str], ...] = (
    ("baseline", "Baseline (50 Full)", "PI05_URL_BASELINE", DEFAULT_POLICY_URL),
    ("50-lora", "50-LoRA", "PI05_URL_50_LORA", ""),
    ("62-lora", "62-LoRA", "PI05_URL_62_LORA", ""),
    ("62-full", "62-Full", "PI05_URL_62_FULL", ""),
)


def _load_env_presets() -> list[dict[str, str]]:
    presets: list[dict[str, str]] = []
    for key, label, env_var, fallback in DEFAULT_MODEL_PRESETS:
        url = os.environ.get(env_var, "").strip()
        if not url and key == "baseline":
            url = os.environ.get("PI05_POLICY_URL", fallback).strip()
        presets.append({"id": key, "label": label, "url": url})
    return presets


class Pi05PolicyRunner:
    """Runs synchronous closed-loop Pi0.5 rollouts directly against ArmController & CameraManager."""

    def __init__(
        self,
        manager: ArmManager,
        cameras: CameraManager,
        *,
        poses: PoseStore | None = None,
        recorder: TrajectoryRecorder | None = None,
    ) -> None:
        self.manager = manager
        self.cameras = cameras
        self.poses = poses
        self.recorder = recorder

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._phase: str = "idle"  # idle | homing | running | stopping
        self._arm_name: str | None = None
        self._scene_cam: str = "scene"
        self._model_label: str = "baseline"
        self._policy_url: str = os.environ.get("PI05_POLICY_URL", DEFAULT_POLICY_URL).strip()
        self._prompt: str = os.environ.get("PI05_DEFAULT_PROMPT", DEFAULT_PROMPT).strip()
        self._exec_steps: int = 28
        self._speed_scale: float = 1.0
        self._max_duration_s: float = 80.0
        self._max_jump_rad: float = 0.50
        self._fps: float = 30.0
        self._reset_home: bool = True
        self._record_video: bool = True

        self._start_t: float = 0.0
        self._chunk: int = 0
        self._steps: int = 0
        self._last_rtt_ms: float | None = None
        self._last_srv_ms: float | None = None
        self._last_dq0_rad: float | None = None
        self._last_grip: float | None = None
        self._ckpt_name: str | None = None
        self._last_error: str | None = None
        self._last_episode: dict[str, Any] | None = None

    @staticmethod
    def _api_key() -> str:
        return os.environ.get("INF_API_KEY", "").strip()

    def _find_scene_cam(self, preferred: str | None = None) -> str | None:
        if preferred and preferred in self.cameras.cameras and self.cameras.cameras[preferred].exists:
            return preferred
        if "scene" in self.cameras.cameras and self.cameras.cameras["scene"].exists:
            return "scene"
        for name, cam in self.cameras.cameras.items():
            if cam.role == "scene" and cam.exists:
                return name
        return None

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            active = self._phase in ("homing", "running", "stopping")
            elapsed = (time.monotonic() - self._start_t) if (self._phase == "running" and self._start_t > 0) else 0.0
            return {
                "active": active,
                "phase": self._phase,
                "arm": self._arm_name,
                "model_label": self._model_label,
                "policy_url": self._policy_url,
                "prompt": self._prompt,
                "presets": _load_env_presets(),
                "api_key_configured": bool(self._api_key()),
                "exec_steps": self._exec_steps,
                "speed_scale": round(self._speed_scale, 2),
                "max_duration_s": round(self._max_duration_s, 1),
                "max_jump_rad": round(self._max_jump_rad, 2),
                "fps": round(self._fps, 1),
                "reset_home": self._reset_home,
                "record_video": self._record_video,
                "chunk": self._chunk,
                "steps": self._steps,
                "elapsed_s": round(elapsed, 1),
                "last_rtt_ms": round(self._last_rtt_ms, 1) if self._last_rtt_ms is not None else None,
                "last_srv_ms": round(self._last_srv_ms, 1) if self._last_srv_ms is not None else None,
                "last_dq0_rad": round(self._last_dq0_rad, 3) if self._last_dq0_rad is not None else None,
                "last_grip": round(self._last_grip, 3) if self._last_grip is not None else None,
                "ckpt_name": self._ckpt_name,
                "error": self._last_error,
                "last_episode": self._last_episode,
            }

    def check_health(self, policy_url: str | None = None) -> dict[str, Any]:
        api_key = self._api_key()
        if not api_key:
            raise RuntimeError("Server environment variable INF_API_KEY is not set")
        url = (policy_url or self._policy_url).strip().rstrip("/")
        if not url:
            raise ValueError("Policy URL must not be empty")
        t0 = time.monotonic()
        with httpx.Client(
            base_url=url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15.0,
        ) as client:
            r = client.get("/health")
            r.raise_for_status()
            info = r.json()
        rtt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        with self._lock:
            self._policy_url = url
            if isinstance(info, dict) and info.get("ckpt_name"):
                self._ckpt_name = str(info["ckpt_name"])
            self._last_error = None
        return {
            "ok": True,
            "rtt_ms": rtt_ms,
            "policy_url": url,
            "health": info,
            "state": self.state_dict(),
        }

    def start(
        self,
        arm_name: str,
        *,
        model_label: str | None = None,
        prompt: str | None = None,
        policy_url: str | None = None,
        exec_steps: int = 28,
        speed_scale: float = 1.0,
        max_duration_s: float = 80.0,
        max_jump_rad: float = 0.50,
        fps: float = 30.0,
        reset_home: bool = True,
        record_video: bool = True,
    ) -> dict[str, Any]:
        if not self._api_key():
            raise RuntimeError("INF_API_KEY is not configured in the server environment")
        ctrl = self.manager.get(arm_name)
        if not ctrl.is_connected:
            raise RuntimeError(f"{arm_name}: connect arm before starting Pi0.5")
        if ctrl.mode in (ControlMode.FAULT, ControlMode.SETTLING):
            raise RuntimeError(f"{arm_name}: clear faults / wait for settling before starting Pi0.5")
        if arm_name not in self.cameras.cameras or not self.cameras.cameras[arm_name].exists:
            raise RuntimeError(f"{arm_name}: wrist camera not available")
        scene_cam = self._find_scene_cam()
        if scene_cam is None:
            raise RuntimeError("Scene camera (base_0_rgb) not available")

        with self._lock:
            if self._phase != "idle":
                raise RuntimeError(f"Pi0.5 policy is already active ({self._phase})")
            clean_url = (policy_url or self._policy_url).strip().rstrip("/")
            if not clean_url:
                raise ValueError("Policy URL must not be empty")
            clean_prompt = (prompt if prompt is not None else self._prompt).strip() or DEFAULT_PROMPT
            clean_label = (model_label or self._model_label or "custom").strip() or "custom"

            self._phase = "homing" if reset_home else "running"
            self._arm_name = arm_name
            self._scene_cam = scene_cam
            self._model_label = clean_label
            self._policy_url = clean_url
            self._prompt = clean_prompt
            self._exec_steps = max(1, min(50, int(exec_steps)))
            self._speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
            self._max_duration_s = float(np.clip(max_duration_s, 5.0, 300.0))
            self._max_jump_rad = float(np.clip(max_jump_rad, 0.1, 2.0))
            self._fps = float(np.clip(fps, 5.0, 60.0))
            self._reset_home = bool(reset_home)
            self._record_video = bool(record_video)
            self._start_t = 0.0
            self._chunk = 0
            self._steps = 0
            self._last_rtt_ms = None
            self._last_srv_ms = None
            self._last_dq0_rad = None
            self._last_grip = None
            self._last_error = None
            self._last_episode = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"r1-pi05-{arm_name}",
                daemon=True,
            )
            self._thread.start()
            return self.state_dict()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        with self._lock:
            if self._phase in ("homing", "running"):
                self._phase = "stopping"
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        return self.state_dict()

    def _move_to_ready_or_home(self, ctrl, timeout_s: float = 12.0) -> bool:
        ready_pose = self.poses.get_pose(ctrl.name, "ready") if self.poses is not None else None
        if ready_pose is not None:
            ctrl.move_to_joint_pose(
                ready_pose.q_rad,
                gripper_opening=(
                    ready_pose.gripper_opening if ready_pose.gripper_opening is not None else 1.0
                ),
            )
        else:
            ctrl.go_home(settle_and_disconnect=False)
            try:
                ctrl.set_gripper_opening(1.0)
            except Exception:
                pass

        deadline = time.monotonic() + timeout_s
        time.sleep(0.08)
        while not self._stop_evt.is_set() and time.monotonic() < deadline:
            st = ctrl.state_dict()
            if not st["connected"] or st["mode"] in ("fault", "settling", "idle", "disconnected"):
                return False
            if not st.get("motion_active", False):
                time.sleep(0.12)
                return True
            time.sleep(0.05)
        return not self._stop_evt.is_set() and ctrl.is_connected and ctrl.mode == ControlMode.JOINT

    def _run_loop(self) -> None:
        with self._lock:
            arm_name = self._arm_name or ""
            scene_cam_name = self._scene_cam
            model_label = self._model_label
            policy_url = self._policy_url
            prompt = self._prompt
            exec_steps = self._exec_steps
            speed_scale = self._speed_scale
            max_duration_s = self._max_duration_s
            max_jump_rad = self._max_jump_rad
            fps = self._fps
            reset_home = self._reset_home
            record_video = self._record_video

        api_key = self._api_key()
        ctrl = self.manager.arms.get(arm_name)
        wrist_cam = self.cameras.cameras.get(arm_name)
        scene_cam = self.cameras.cameras.get(scene_cam_name)
        recording_started = False

        if ctrl is None or wrist_cam is None or scene_cam is None:
            with self._lock:
                self._last_error = "Arm or cameras unavailable"
                self._phase = "idle"
                self._thread = None
            return

        client = httpx.Client(
            base_url=policy_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )

        try:
            # 1) Fast /health check before moving the arm
            hr = client.get("/health", timeout=15.0)
            hr.raise_for_status()
            hinfo = hr.json()
            if isinstance(hinfo, dict) and hinfo.get("ckpt_name"):
                with self._lock:
                    self._ckpt_name = str(hinfo["ckpt_name"])

            ctrl.set_speed_scale(speed_scale)

            # 2) Optional smooth S-curve reset to ready/home
            if reset_home:
                if not self._move_to_ready_or_home(ctrl):
                    with self._lock:
                        if not self._stop_evt.is_set():
                            self._last_error = f"{arm_name}: homing aborted"
                    return

            if self._stop_evt.is_set():
                return

            if ctrl.mode != ControlMode.JOINT:
                ctrl.set_mode(ControlMode.JOINT)

            # Warm up both cameras
            if scene_cam.get_frame(timeout_s=3.0) is None:
                raise RuntimeError(f"Scene camera '{scene_cam_name}' failed to deliver frame")
            if wrist_cam.get_frame(timeout_s=3.0) is None:
                raise RuntimeError(f"Wrist camera '{arm_name}' failed to deliver frame")

            if record_video and self.recorder is not None:
                try:
                    if not self.recorder.state_dict().get("recording"):
                        tag = f"pi05_eval[{model_label}]" if model_label else "pi05_eval"
                        self.recorder.start(
                            arm_name,
                            task=f"{tag}: {prompt}",
                            record_video=True,
                        )
                        recording_started = True
                except Exception:
                    recording_started = False

            period = 1.0 / fps
            start_wall = time.monotonic()
            last_grip_cmd: float | None = None

            with self._lock:
                self._phase = "running"
                self._start_t = start_wall

            while not self._stop_evt.is_set():
                if (time.monotonic() - start_wall) >= max_duration_s:
                    break
                if not ctrl.is_connected or ctrl.mode != ControlMode.JOINT:
                    with self._lock:
                        self._last_error = f"{arm_name}: aborted (mode={ctrl.mode.value})"
                    break

                sample = ctrl.current_recording_sample()
                if sample is None:
                    raise RuntimeError(f"{arm_name}: no feedback snapshot available")
                state_vec = [float(v) for v in sample["observation.state"]]

                scene_jpg = scene_cam.get_frame(timeout_s=2.0)
                wrist_jpg = wrist_cam.get_frame(timeout_s=2.0)
                if scene_jpg is None or wrist_jpg is None:
                    raise RuntimeError("Camera frame timed out during Pi0.5 rollout")

                payload = {
                    "base_0_rgb": base64.b64encode(scene_jpg).decode("ascii"),
                    "left_wrist_0_rgb": base64.b64encode(wrist_jpg).decode("ascii"),
                    "state": state_vec,
                    "prompt": prompt,
                }
                t0 = time.monotonic()
                resp = client.post("/infer", json=payload)
                resp.raise_for_status()
                rtt_ms = (time.monotonic() - t0) * 1000.0
                data = resp.json()
                actions = np.asarray(data["actions"], dtype=np.float64)
                if actions.ndim != 2 or actions.shape[1] != 8 or not np.isfinite(actions).all():
                    raise RuntimeError(f"Invalid action chunk from server: shape={actions.shape}")

                if self._stop_evt.is_set() or not ctrl.is_connected or ctrl.mode != ControlMode.JOINT:
                    break

                q_now = np.asarray(state_vec[:7], dtype=np.float64)
                dq0 = float(np.max(np.abs(actions[0, :7] - q_now)))
                if dq0 > max_jump_rad:
                    raise RuntimeError(
                        f"Safety abort: chunk start jump {dq0:.3f} rad > limit {max_jump_rad:.2f} rad"
                    )

                srv_ms = float(data.get("inference_ms", 0.0))
                n_exec = min(exec_steps, len(actions))

                with self._lock:
                    self._chunk += 1
                    self._last_rtt_ms = rtt_ms
                    self._last_srv_ms = srv_ms
                    self._last_dq0_rad = dq0
                    self._last_grip = float(state_vec[7])

                aborted = False
                for step_i in range(n_exec):
                    if self._stop_evt.is_set():
                        aborted = True
                        break
                    if not ctrl.is_connected or ctrl.mode != ControlMode.JOINT:
                        with self._lock:
                            self._last_error = f"{arm_name}: aborted (mode={ctrl.mode.value})"
                        aborted = True
                        break
                    t_step = time.monotonic()
                    act = actions[step_i]
                    ctrl.set_joint_target(act[:7].tolist())
                    g_cmd = float(np.clip(act[7], 0.0, 1.0))
                    if last_grip_cmd is None or abs(g_cmd - last_grip_cmd) >= 0.012:
                        if ctrl.config.gripper.enabled:
                            try:
                                ctrl.set_gripper_opening(g_cmd)
                            except Exception:
                                pass
                        last_grip_cmd = g_cmd
                    with self._lock:
                        self._steps += 1
                        self._last_grip = g_cmd
                    sleep_s = period - (time.monotonic() - t_step)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                if aborted:
                    break
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            client.close()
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
