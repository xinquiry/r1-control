"""Background 30 Hz trajectory + wrist-camera episode recorder."""

from __future__ import annotations

import threading
import time

import numpy as np

from ..camera import CameraManager
from ..manager import ArmManager
from .storage import LeRobotDatasetStore


class TrajectoryRecorder:
    """Samples live arm state + optional wrist camera at fixed FPS and writes LeRobot Parquet."""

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
        self._source_mode: str = ""
        self._start_t: float = 0.0
        self._frames: list[dict] = []
        self._video_frames: list[np.ndarray] = []
        self._last_error: str | None = None

    def state_dict(self) -> dict:
        with self._lock:
            duration_s = (time.monotonic() - self._start_t) if self._active else 0.0
            return {
                "recording": self._active,
                "arm": self._arm_name,
                "task": self._task,
                "record_video": self._record_video,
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
            has_cam = arm_name in self.cameras.cameras and self.cameras.cameras[arm_name].exists
            self._active = True
            self._arm_name = arm_name
            self._arm_side = ctrl.config.side
            self._task = task.strip()
            self._record_video = bool(record_video and has_cam)
            self._source_mode = ctrl.mode.value
            self._start_t = time.monotonic()
            self._frames = []
            self._video_frames = []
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
            self._active = False
            self._arm_name = None
            self._frames = []
            self._video_frames = []

        if not was_active or discard:
            return None
        if len(frames) < 2:
            raise RuntimeError("Recording too short (< 2 frames) — nothing saved")

        # For hand-guided (GUIDE) demonstrations, shift action[t] = state[t+1] so saved episodes
        # can be trained directly with standard imitation learning / VLA policies (ACT, pi0, etc.).
        if source_mode == "guide":
            for i in range(len(frames) - 1):
                frames[i]["action"] = list(frames[i + 1]["observation.state"])
            frames[-1]["action"] = list(frames[-1]["observation.state"])

        return self.store.save_episode(
            arm=arm,
            side=side,
            task=task,
            fps=float(self.fps),
            source_mode=source_mode,
            frames=frames,
            video_frames_bgr=video_frames if video_frames else None,
        )

    def _record_loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                arm_name = self._arm_name
                rec_video = self._record_video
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
                frame_bgr = None
                if rec_video and arm_name in self.cameras.cameras:
                    frame_bgr = self.cameras.cameras[arm_name].get_latest_bgr(timeout_s=0.05)

                with self._lock:
                    if not self._active:
                        break
                    # Update source_mode if user moved into GUIDE or CARTESIAN after starting
                    if sample["mode"] in ("guide", "cartesian", "joint"):
                        self._source_mode = sample["mode"]
                    self._frames.append(sample)
                    if rec_video and frame_bgr is not None:
                        self._video_frames.append(frame_bgr)

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
