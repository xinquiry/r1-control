"""Safe S-curve-approach + speed-scaled trajectory playback for recorded episodes."""

from __future__ import annotations

import threading
import time

import numpy as np

from ..controller import ControlMode
from ..manager import ArmManager
from .storage import LeRobotDatasetStore, LoadedTrajectory


class TrajectoryPlayer:
    """Plays back a saved LeRobot Parquet episode safely through ArmController's JOINT mode."""

    def __init__(self, manager: ArmManager, store: LeRobotDatasetStore) -> None:
        self.manager = manager
        self.store = store
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._phase: str = "idle"  # idle | approaching | playing | paused
        self._episode_index: int | None = None
        self._arm_name: str | None = None
        self._task: str = ""
        self._speed: float = 1.0
        self._loop: bool = False
        self._progress: float = 0.0
        self._current_s: float = 0.0
        self._duration_s: float = 0.0
        self._loop_count: int = 0
        self._last_error: str | None = None

    def state_dict(self) -> dict:
        with self._lock:
            return {
                "active": self._phase in ("approaching", "playing", "paused"),
                "phase": self._phase,
                "episode_index": self._episode_index,
                "arm": self._arm_name,
                "task": self._task,
                "speed": round(self._speed, 2),
                "loop": self._loop,
                "progress": round(self._progress, 3),
                "current_s": round(self._current_s, 2),
                "duration_s": round(self._duration_s, 2),
                "loop_count": self._loop_count,
                "error": self._last_error,
            }

    def start(
        self,
        episode_index: int,
        *,
        arm_name: str | None = None,
        speed: float = 1.0,
        loop: bool = False,
    ) -> dict:
        traj = self.store.load_trajectory(episode_index)
        target_arm = arm_name or traj.arm
        ctrl = self.manager.get(target_arm)
        if not ctrl.is_connected:
            raise RuntimeError(f"{target_arm}: connect arm before playback")
        if ctrl.config.side != traj.side:
            raise ValueError(
                f"Side mismatch: episode {episode_index} was recorded on a {traj.side} arm, "
                f"cannot replay on {target_arm} ({ctrl.config.side})"
            )

        self.stop()
        with self._lock:
            self._phase = "approaching"
            self._episode_index = traj.episode_index
            self._arm_name = target_arm
            self._task = traj.task
            self._speed = float(np.clip(speed, 0.2, 2.0))
            self._loop = bool(loop)
            self._progress = 0.0
            self._current_s = 0.0
            self._duration_s = float(traj.timestamps[-1]) if len(traj.timestamps) else 0.0
            self._loop_count = 0
            self._last_error = None
            self._stop_evt.clear()
            self._thread = threading.Thread(
                target=self._play_loop,
                args=(traj, target_arm),
                name=f"r1-play-{target_arm}",
                daemon=True,
            )
            self._thread.start()
            return self.state_dict()

    def pause(self) -> dict:
        with self._lock:
            if self._phase == "playing":
                self._phase = "paused"
            return self.state_dict()

    def resume(self) -> dict:
        with self._lock:
            if self._phase == "paused":
                self._phase = "playing"
            return self.state_dict()

    def set_options(self, *, speed: float | None = None, loop: bool | None = None) -> dict:
        with self._lock:
            if speed is not None:
                self._speed = float(np.clip(speed, 0.2, 2.0))
            if loop is not None:
                self._loop = bool(loop)
            return self.state_dict()

    def stop(self) -> dict:
        self._stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        with self._lock:
            self._phase = "idle"
            self._episode_index = None
            self._arm_name = None
            self._progress = 0.0
            self._current_s = 0.0
            return self.state_dict()

    def _approach_start(self, ctrl, traj: LoadedTrajectory) -> bool:
        """Smooth S-curve approach to frame 0 so playback never jumps."""
        with self._lock:
            self._phase = "approaching"
            self._progress = 0.0
            self._current_s = 0.0

        q0 = traj.q_rad[0]
        g0 = float(traj.gripper[0])
        ctrl.move_to_joint_pose(q0.tolist(), gripper_opening=g0)

        deadline = time.monotonic() + 25.0
        while not self._stop_evt.is_set() and time.monotonic() < deadline:
            if not ctrl.is_connected or ctrl.mode != ControlMode.JOINT:
                return False
            st = ctrl.state_dict()
            if not st.get("motion_active", False):
                q_now = np.array([j["q_rad"] for j in st["joints"]], dtype=float)
                if len(q_now) == 7 and float(np.max(np.abs(q_now - q0))) < 0.06:
                    return True
                # Give a short settle window after S-curve completes
                time.sleep(0.1)
                return ctrl.is_connected and ctrl.mode == ControlMode.JOINT
            time.sleep(0.03)
        return False

    def _play_loop(self, traj: LoadedTrajectory, arm_name: str) -> None:
        ts = traj.timestamps
        duration = float(ts[-1]) if len(ts) else 0.0
        step_dt = 0.02  # 50 Hz target streaming into 100 Hz ArmController

        try:
            while not self._stop_evt.is_set():
                if arm_name not in self.manager.arms:
                    break
                ctrl = self.manager.arms[arm_name]
                if not ctrl.is_connected:
                    break

                if not self._approach_start(ctrl, traj):
                    break

                with self._lock:
                    self._phase = "playing"

                play_t = 0.0
                prev_wall = time.monotonic()
                last_grip = float(traj.gripper[0])

                while not self._stop_evt.is_set():
                    now = time.monotonic()
                    dt = min(0.08, max(0.0, now - prev_wall))
                    prev_wall = now

                    if not ctrl.is_connected or ctrl.mode != ControlMode.JOINT:
                        with self._lock:
                            self._last_error = "Playback aborted (mode changed or E-STOP)"
                        return

                    with self._lock:
                        phase = self._phase
                        speed = self._speed

                    if phase == "paused":
                        time.sleep(0.03)
                        continue

                    play_t += dt * speed
                    clamped_t = min(play_t, duration)

                    # Linear interpolation along recorded timestamps
                    q_interp = np.array(
                        [float(np.interp(clamped_t, ts, traj.q_rad[:, j])) for j in range(7)],
                        dtype=float,
                    )
                    g_interp = float(np.interp(clamped_t, ts, traj.gripper))

                    ctrl.set_joint_target(q_interp.tolist())
                    if abs(g_interp - last_grip) >= 0.015 or clamped_t >= duration:
                        if ctrl.config.gripper.enabled and ctrl.state_dict().get("gripper"):
                            ctrl.set_gripper_opening(g_interp)
                        last_grip = g_interp

                    with self._lock:
                        self._current_s = clamped_t
                        self._progress = (clamped_t / duration) if duration > 1e-4 else 1.0

                    if play_t >= duration:
                        break

                    sleep_s = step_dt - (time.monotonic() - now)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                with self._lock:
                    self._loop_count += 1
                    should_loop = self._loop
                if not should_loop:
                    break
        except Exception as exc:  # pragma: no cover
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._phase = "idle"
                self._episode_index = None
                self._arm_name = None
                self._progress = 0.0
                self._current_s = 0.0
