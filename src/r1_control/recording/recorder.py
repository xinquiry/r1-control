"""Background 30 Hz trajectory + dual-camera (wrist + scene RGB) episode recorder."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from ..camera import CameraManager
from ..controller import ControlMode
from ..manager import ArmManager
from ..poses import PoseStore
from .storage import LeRobotDatasetStore, StreamingVideoWriter, release_process_memory


class TrajectoryRecorder:
    """Samples live arm state + synchronized wrist & scene RGB cameras at fixed FPS.

    Video frames are streamed directly to low-priority FFmpeg encoder pipes rather than
    buffered in RAM, keeping process memory O(1) even across long multi-episode sessions.
    """

    def __init__(
        self,
        manager: ArmManager,
        cameras: CameraManager,
        store: LeRobotDatasetStore,
        *,
        poses: PoseStore | None = None,
        fps: int = 30,
        max_duration_s: float = 180.0,
    ) -> None:
        self.manager = manager
        self.cameras = cameras
        self.store = store
        self.poses = poses
        self.fps = int(fps)
        self.max_duration_s = float(max_duration_s)

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._workflow_cancel = threading.Event()
        self._thread: threading.Thread | None = None

        self._active = False
        self._preparing = False
        self._saving = False
        self._arm_name: str | None = None
        self._arm_side: str = ""
        self._task: str = ""
        self._default_task: str = ""
        self._default_record_video: bool = True
        self._record_video: bool = False
        self._record_wrist_video: bool = False
        self._record_scene_video: bool = False
        self._scene_cam_name: str | None = None
        self._source_mode: str = ""
        self._start_t: float = 0.0
        self._frames: list[dict] = []
        self._wrist_writer: StreamingVideoWriter | None = None
        self._scene_writer: StreamingVideoWriter | None = None
        self._last_error: str | None = None
        self._event_seq: int = 0
        self._last_event: str = ""
        self._last_saved_episode: dict[str, Any] | None = None

    def _find_scene_camera_name(self) -> str | None:
        if "scene" in self.cameras.cameras and self.cameras.cameras["scene"].exists:
            return "scene"
        for name, cam in self.cameras.cameras.items():
            if cam.role == "scene" and cam.exists:
                return name
        return None

    def _bump_event_locked(
        self,
        event: str,
        *,
        episode: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        self._event_seq += 1
        self._last_event = event
        if episode is not None:
            self._last_saved_episode = dict(episode)
        if error is not None:
            self._last_error = error

    def set_defaults(
        self, *, task: str | None = None, record_video: bool | None = None
    ) -> dict[str, Any]:
        with self._lock:
            if task is not None:
                self._default_task = task.strip()
            if record_video is not None:
                self._default_record_video = bool(record_video)
            return self.state_dict()

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            duration_s = (time.monotonic() - self._start_t) if self._active else 0.0
            return {
                "recording": self._active,
                "preparing": self._preparing,
                "saving": self._saving,
                "arm": self._arm_name,
                "task": self._task,
                "default_task": self._default_task,
                "record_video": self._record_video,
                "record_wrist_video": self._record_wrist_video,
                "record_scene_video": self._record_scene_video,
                "fps": self.fps,
                "frames": len(self._frames),
                "duration_s": round(duration_s, 2),
                "error": self._last_error,
                "event_seq": self._event_seq,
                "last_event": self._last_event,
                "last_saved_episode": self._last_saved_episode,
            }

    def start(self, arm_name: str, *, task: str = "", record_video: bool = True) -> dict[str, Any]:
        ctrl = self.manager.get(arm_name)
        if not ctrl.is_connected:
            raise RuntimeError(f"{arm_name}: connect arm before recording")

        with self._lock:
            if self._active:
                raise RuntimeError(f"Already recording on {self._arm_name}")
            clean_task = task.strip()
            if clean_task:
                self._default_task = clean_task
            self._default_record_video = bool(record_video)

            has_wrist = arm_name in self.cameras.cameras and self.cameras.cameras[arm_name].exists
            scene_name = self._find_scene_camera_name()
            has_scene = scene_name is not None

            rec_wrist = bool(record_video and has_wrist)
            rec_scene = bool(record_video and has_scene)

            self._active = True
            self._arm_name = arm_name
            self._arm_side = ctrl.config.side
            self._task = clean_task or self._default_task
            self._record_wrist_video = rec_wrist
            self._record_scene_video = rec_scene
            self._scene_cam_name = scene_name if rec_scene else None
            self._record_video = bool(rec_wrist or rec_scene)
            self._source_mode = ctrl.mode.value
            self._start_t = time.monotonic()
            self._frames = []
            self._wrist_writer = (
                StreamingVideoWriter(
                    self.store.allocate_temp_video_path(f"{arm_name}_wrist"), fps=float(self.fps)
                )
                if rec_wrist
                else None
            )
            self._scene_writer = (
                StreamingVideoWriter(
                    self.store.allocate_temp_video_path(f"{arm_name}_scene"), fps=float(self.fps)
                )
                if rec_scene
                else None
            )
            self._last_error = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._record_loop, name=f"r1-rec-{arm_name}", daemon=True
            )
            self._thread.start()
            return self.state_dict()

    def stop(self, *, discard: bool = False) -> dict[str, Any] | None:
        self._stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            was_active = self._active
            arm = self._arm_name or ""
            side = self._arm_side
            task = self._task
            source_mode = self._source_mode
            frames = list(self._frames)
            wrist_writer = self._wrist_writer
            scene_writer = self._scene_writer
            self._active = False
            self._arm_name = None
            self._record_video = False
            self._record_wrist_video = False
            self._record_scene_video = False
            self._scene_cam_name = None
            self._frames = []
            self._wrist_writer = None
            self._scene_writer = None

        keep_video = bool(was_active and not discard and len(frames) >= 2)
        wrist_path = wrist_writer.close(keep=keep_video) if wrist_writer is not None else None
        scene_path = scene_writer.close(keep=keep_video) if scene_writer is not None else None

        if not was_active or discard:
            release_process_memory()
            return None
        if len(frames) < 2:
            release_process_memory()
            raise RuntimeError("Recording too short (< 2 frames) — nothing saved")

        # For hand-guided (GUIDE) demonstrations, shift action[t] = state[t+1] so saved episodes
        # can be trained directly with standard imitation learning / VLA policies (ACT, pi0.5, etc.).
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
            wrist_video_path=wrist_path,
            scene_video_path=scene_path,
        )

    def cancel_workflow(self) -> None:
        """Abort any pending homing-to-record transition (e.g. on E-STOP)."""
        self._workflow_cancel.set()

    def _move_to_ready_or_home(self, arm_name: str, *, timeout_s: float = 8.0) -> bool:
        """Smoothly move via 7-axis S-curve to saved 'ready' pose (if any) or safe 'home'."""
        ctrl = self.manager.get(arm_name)
        if not ctrl.is_connected or ctrl.mode in (ControlMode.FAULT, ControlMode.SETTLING):
            return False

        ready_pose = self.poses.get_pose(arm_name, "ready") if self.poses is not None else None
        if ready_pose is not None:
            ctrl.move_to_joint_pose(
                ready_pose.q_rad,
                gripper_opening=(
                    ready_pose.gripper_opening
                    if ready_pose.gripper_opening is not None
                    else 1.0
                ),
            )
        else:
            ctrl.go_home(settle_and_disconnect=False)
            try:
                ctrl.set_gripper_opening(1.0)
            except Exception:
                pass

        deadline = time.monotonic() + timeout_s
        time.sleep(0.06)
        while time.monotonic() < deadline:
            if self._workflow_cancel.is_set():
                return False
            st = ctrl.state_dict()
            if not st["connected"] or st["mode"] in ("fault", "settling", "idle", "disconnected"):
                return False
            if not st.get("motion_active", False):
                break
            time.sleep(0.05)

        if self._workflow_cancel.is_set():
            return False
        st = ctrl.state_dict()
        if not st["connected"] or st["mode"] in ("fault", "settling", "idle", "disconnected"):
            return False
        ctrl.set_mode(ControlMode.CARTESIAN)
        return True

    def toggle_with_homing(self, arm_name: str) -> dict[str, Any]:
        """One-button data collection toggle (e.g. gamepad Y button):

        - When idle: smoothly return to 'ready' (or 'home'), switch to CARTESIAN, and start recording.
        - When recording: stop & save episode immediately, then smoothly return to 'ready' (or 'home').
        Runs asynchronously so the 30 Hz gamepad thread never blocks.
        """
        with self._lock:
            if self._preparing or self._saving:
                return self.state_dict()
            currently_recording = self._active
            rec_arm = self._arm_name or arm_name
            task = self._default_task
            rec_video = self._default_record_video
            self._workflow_cancel.clear()
            if currently_recording:
                self._saving = True
            else:
                self._preparing = True
                self._arm_name = arm_name
                self._last_error = None

        if currently_recording:
            threading.Thread(
                target=self._stop_and_home_worker,
                args=(rec_arm, False),
                name=f"r1-rec-stop-{rec_arm}",
                daemon=True,
            ).start()
        else:
            threading.Thread(
                target=self._home_and_start_worker,
                args=(arm_name, task, rec_video),
                name=f"r1-rec-prep-{arm_name}",
                daemon=True,
            ).start()
        return self.state_dict()

    def discard_with_homing(self, arm_name: str | None = None) -> dict[str, Any]:
        """Discard the active recording (e.g. gamepad Select/Back) and return to ready/home."""
        with self._lock:
            if not self._active or self._saving:
                return self.state_dict()
            rec_arm = self._arm_name or arm_name or ""
            self._workflow_cancel.clear()
            self._saving = True

        threading.Thread(
            target=self._stop_and_home_worker,
            args=(rec_arm, True),
            name=f"r1-rec-discard-{rec_arm}",
            daemon=True,
        ).start()
        return self.state_dict()

    def _home_and_start_worker(self, arm_name: str, task: str, record_video: bool) -> None:
        try:
            ok = self._move_to_ready_or_home(arm_name)
            if not ok:
                with self._lock:
                    self._preparing = False
                    self._arm_name = None
                    self._bump_event_locked("cancelled", error=f"{arm_name}: homing aborted")
                return
            with self._lock:
                self._preparing = False
                self._arm_name = None
            self.start(arm_name, task=task, record_video=record_video)
            with self._lock:
                self._bump_event_locked("started")
        except Exception as exc:
            with self._lock:
                self._preparing = False
                self._arm_name = None
                self._bump_event_locked("error", error=str(exc))

    def _stop_and_home_worker(self, arm_name: str, discard: bool) -> None:
        ep: dict[str, Any] | None = None
        err: str | None = None
        try:
            ep = self.stop(discard=discard)
        except Exception as exc:
            err = str(exc)

        # Return arm to ready/home AFTER recording has stopped so homing never pollutes the episode.
        if arm_name and not self._workflow_cancel.is_set():
            try:
                self._move_to_ready_or_home(arm_name)
            except Exception:
                pass

        with self._lock:
            self._saving = False
            if err is not None:
                self._bump_event_locked("error", error=err)
            elif discard:
                self._bump_event_locked("discarded")
            elif ep is not None:
                self._bump_event_locked("saved", episode=ep)
            else:
                self._bump_event_locked("stopped")

    def _record_loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        last_wrist_bgr: np.ndarray | None = None
        last_scene_bgr: np.ndarray | None = None
        wrist_pending = 0
        scene_pending = 0

        with self._lock:
            wrist_writer = self._wrist_writer
            scene_writer = self._scene_writer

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
                if rec_wrist and wrist_writer is not None and arm_name in self.cameras.cameras:
                    wrist_bgr = self.cameras.cameras[arm_name].get_latest_bgr(
                        timeout_s=0.05, copy=False
                    )

                scene_bgr = None
                if (
                    rec_scene
                    and scene_writer is not None
                    and scene_name
                    and scene_name in self.cameras.cameras
                ):
                    scene_bgr = self.cameras.cameras[scene_name].get_latest_bgr(
                        timeout_s=0.05, copy=False
                    )

                with self._lock:
                    if not self._active:
                        break
                    if sample["mode"] in ("guide", "cartesian", "joint"):
                        self._source_mode = sample["mode"]
                    self._frames.append(sample)

                if rec_wrist and wrist_writer is not None:
                    if wrist_bgr is not None:
                        if wrist_pending > 0:
                            for _ in range(wrist_pending):
                                wrist_writer.write_frame(wrist_bgr)
                            wrist_pending = 0
                        wrist_writer.write_frame(wrist_bgr)
                        last_wrist_bgr = wrist_bgr
                    elif last_wrist_bgr is not None:
                        wrist_writer.write_frame(last_wrist_bgr)
                    else:
                        wrist_pending += 1

                if rec_scene and scene_writer is not None:
                    if scene_bgr is not None:
                        if scene_pending > 0:
                            for _ in range(scene_pending):
                                scene_writer.write_frame(scene_bgr)
                            scene_pending = 0
                        scene_writer.write_frame(scene_bgr)
                        last_scene_bgr = scene_bgr
                    elif last_scene_bgr is not None:
                        scene_writer.write_frame(last_scene_bgr)
                    else:
                        scene_pending += 1

            sleep_s = period - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
