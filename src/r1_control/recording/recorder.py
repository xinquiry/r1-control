"""Background 30 Hz trajectory + dual-camera (wrist + scene RGB) episode recorder."""

from __future__ import annotations

import threading
import time

import numpy as np

from ..camera import CameraManager
from ..manager import ArmManager
from .storage import LeRobotDatasetStore


def _pad_video_to_length(frames: list[np.ndarray], target_len: int) -> list[np.ndarray]:
    """Ensure encoded MP4 frame count matches Parquet row count for exact LeRobot alignment."""
    if not frames or len(frames) == target_len:
        return frames
    if len(frames) < target_len:
        pad = [frames[0]] * (target_len - len(frames))
        return pad + frames
    return frames[:target_len]


class TrajectoryRecorder:
    """Samples live arm state + synchronized wrist & scene RGB cameras at fixed FPS."""

    def __init__(
        self,
        manager: ArmManager,
        cameras: CameraManager,
        store: LeRobotDatasetStore,
        *,
        fps: int = 30,
        max_duration_s: float = 180.0,
    ) -> None:
        self.manager = manager
        self.cameras = cameras
        self.store = store
        self.fps = int(fps)
        self.max_duration_s = float(max_duration_s)

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._active = False
        self._arm_name: str | None = None
        self._arm_side: str = ""
        self._task: str = ""
        self._record_video: bool = False
        self._record_wrist_video: bool = False
        self._record_scene_video: bool = False
        self._scene_cam_name: str | None = None
        self._source_mode: str = ""
        self._start_t: float = 0.0
        self._frames: list[dict] = []
        self._video_frames: list[np.ndarray] = []
        self._scene_video_frames: list[np.ndarray] = []
        self._last_error: str | None = None

    def _find_scene_camera_name(self) -> str | None:
        if "scene" in self.cameras.cameras and self.cameras.cameras["scene"].exists:
            return "scene"
        for name, cam in self.cameras.cameras.items():
            if cam.role == "scene" and cam.exists:
                return name
        return None

    def state_dict(self) -> dict:
        with self._lock:
            duration_s = (time.monotonic() - self._start_t) if self._active else 0.0
            return {
                "recording": self._active,
                "arm": self._arm_name,
                "task": self._task,
                "record_video": self._record_video,
                "record_wrist_video": self._record_wrist_video,
                "record_scene_video": self._record_scene_video,
                "fps": self.fps,
                "frames": len(self._frames),
                "duration_s": round(duration_s, 2),
                "error": self._last_error,
            }

    def start(self, arm_name: str, *, task: str = "", record_video: bool = True) -> dict:
        ctrl = self.manager.get(arm_name)
        if not ctrl.is_connected:
            raise RuntimeError(f"{arm_name}: connect arm before recording")

        with self._lock:
            if self._active:
                raise RuntimeError(f"Already recording on {self._arm_name}")
            has_wrist = arm_name in self.cameras.cameras and self.cameras.cameras[arm_name].exists
            scene_name = self._find_scene_camera_name()
            has_scene = scene_name is not None

            rec_wrist = bool(record_video and has_wrist)
            rec_scene = bool(record_video and has_scene)

            self._active = True
            self._arm_name = arm_name
            self._arm_side = ctrl.config.side
            self._task = task.strip()
            self._record_wrist_video = rec_wrist
            self._record_scene_video = rec_scene
            self._scene_cam_name = scene_name if rec_scene else None
            self._record_video = bool(rec_wrist or rec_scene)
            self._source_mode = ctrl.mode.value
            self._start_t = time.monotonic()
            self._frames = []
            self._video_frames = []
            self._scene_video_frames = []
            self._last_error = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._record_loop, name=f"r1-rec-{arm_name}", daemon=True
            )
            self._thread.start()
            return self.state_dict()

    def stop(self, *, discard: bool = False) -> dict | None:
        self._stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        with self._lock:
            was_active = self._active
            arm = self._arm_name or ""
            side = self._arm_side
            task = self._task
            source_mode = self._source_mode
            frames = list(self._frames)
            video_frames = list(self._video_frames)
            scene_frames = list(self._scene_video_frames)
            self._active = False
            self._arm_name = None
            self._record_video = False
            self._record_wrist_video = False
            self._record_scene_video = False
            self._scene_cam_name = None
            self._frames = []
            self._video_frames = []
            self._scene_video_frames = []

        if not was_active or discard:
            return None
        if len(frames) < 2:
            raise RuntimeError("Recording too short (< 2 frames) — nothing saved")

        # For hand-guided (GUIDE) demonstrations, shift action[t] = state[t+1] so saved episodes
        # can be trained directly with standard imitation learning / VLA policies (ACT, pi0.5, etc.).
        if source_mode == "guide":
            for i in range(len(frames) - 1):
                frames[i]["action"] = list(frames[i + 1]["observation.state"])
            frames[-1]["action"] = list(frames[-1]["observation.state"])

        n = len(frames)
        wrist_out = _pad_video_to_length(video_frames, n) if video_frames else None
        scene_out = _pad_video_to_length(scene_frames, n) if scene_frames else None

        return self.store.save_episode(
            arm=arm,
            side=side,
            task=task,
            fps=float(self.fps),
            source_mode=source_mode,
            frames=frames,
            video_frames_bgr=wrist_out,
            scene_video_frames_bgr=scene_out,
        )

    def _record_loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        last_wrist_bgr: np.ndarray | None = None
        last_scene_bgr: np.ndarray | None = None

        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                arm_name = self._arm_name
                rec_wrist = self._record_wrist_video
                rec_scene = self._record_scene_video
                scene_name = self._scene_cam_name
                start_t = self._start_t
            if not arm_name or arm_name not in self.manager.arms:
                break

            ctrl = self.manager.arms[arm_name]
            if not ctrl.is_connected:
                with self._lock:
                    self._last_error = f"{arm_name} disconnected during recording"
                break

            elapsed = t0 - start_t
            if elapsed > self.max_duration_s:
                break

            sample = ctrl.current_recording_sample()
            if sample is not None:
                sample["timestamp"] = elapsed

                wrist_bgr = None
                if rec_wrist and arm_name in self.cameras.cameras:
                    wrist_bgr = self.cameras.cameras[arm_name].get_latest_bgr(timeout_s=0.05)
                    if wrist_bgr is not None:
                        last_wrist_bgr = wrist_bgr
                    else:
                        wrist_bgr = last_wrist_bgr

                scene_bgr = None
                if rec_scene and scene_name and scene_name in self.cameras.cameras:
                    scene_bgr = self.cameras.cameras[scene_name].get_latest_bgr(timeout_s=0.05)
                    if scene_bgr is not None:
                        last_scene_bgr = scene_bgr
                    else:
                        scene_bgr = last_scene_bgr

                with self._lock:
                    if not self._active:
                        break
                    if sample["mode"] in ("guide", "cartesian", "joint"):
                        self._source_mode = sample["mode"]
                    self._frames.append(sample)
                    if rec_wrist and wrist_bgr is not None:
                        self._video_frames.append(wrist_bgr)
                    if rec_scene and scene_bgr is not None:
                        self._scene_video_frames.append(scene_bgr)

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
