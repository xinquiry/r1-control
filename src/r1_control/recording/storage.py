"""LeRobot v2.1/v3.0-compatible Parquet + dual-camera MP4 + q01/q99 stats dataset storage."""

from __future__ import annotations

import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CHUNKS_SIZE = 1000
VIDEO_KEY = "observation.images.wrist"
SCENE_VIDEO_KEY = "observation.images.scene"

PARQUET_SCHEMA = pa.schema(
    [
        ("episode_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("timestamp", pa.float32()),
        ("task_index", pa.int64()),
        ("observation.state", pa.list_(pa.float32(), 8)),
        ("observation.velocity", pa.list_(pa.float32(), 7)),
        ("observation.effort", pa.list_(pa.float32(), 8)),
        ("observation.tcp_pose", pa.list_(pa.float32(), 6)),
        ("action", pa.list_(pa.float32(), 8)),
    ]
)

STATE_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6", "J7", "gripper"]
VEL_NAMES = ["J1", "J2", "J3", "J4", "J5", "J6", "J7"]
TCP_NAMES = ["x", "y", "z", "roll", "pitch", "yaw"]

STATS_COLUMNS = (
    "observation.state",
    "observation.velocity",
    "observation.effort",
    "observation.tcp_pose",
    "action",
    "timestamp",
)


@dataclass(slots=True)
class LoadedTrajectory:
    episode_index: int
    arm: str
    side: str
    task: str
    fps: float
    timestamps: np.ndarray  # (N,) float64 seconds
    q_rad: np.ndarray  # (N, 7) float64 radians
    gripper: np.ndarray  # (N,) float64 normalized 0..1


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _compute_feature_stats(arr: np.ndarray) -> dict[str, Any]:
    """Compute LeRobot / pi0.5 normalization statistics including q01 and q99 quantiles."""
    data = np.asarray(arr, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    return {
        "min": [round(float(v), 6) for v in np.min(data, axis=0)],
        "max": [round(float(v), 6) for v in np.max(data, axis=0)],
        "mean": [round(float(v), 6) for v in np.mean(data, axis=0)],
        "std": [round(float(v), 6) for v in np.std(data, axis=0)],
        "q01": [round(float(v), 6) for v in np.quantile(data, 0.01, axis=0)],
        "q99": [round(float(v), 6) for v in np.quantile(data, 0.99, axis=0)],
        "count": [int(data.shape[0])],
    }


def _lower_subprocess_priority() -> None:
    """Run background video encoding at lower CPU priority so the 50 Hz arm loop never starves."""
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass


def release_process_memory() -> None:
    """Release unused Python, PyArrow, and glibc heap pages back to the OS."""
    gc.collect()
    try:
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


class StreamingVideoWriter:
    """Real-time streaming MP4 encoder (H.264 via FFmpeg pipe, OpenCV fallback).

    Encodes frames incrementally as they are captured so RAM usage stays O(1)
    (~1 frame) instead of buffering gigabytes of raw BGR frames in memory.
    """

    def __init__(self, out_path: Path, fps: float) -> None:
        self.path = Path(out_path)
        self.fps = float(fps)
        self.frame_count = 0
        self.width = 0
        self.height = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._failed = False
        self._closed = False

    def _open(self, width: int, height: int) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-g",
                "15",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=_lower_subprocess_priority if sys.platform != "win32" else None,
                )
                return True
            except Exception:
                self._proc = None

        for codec in ("avc1", "mp4v"):
            writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*codec),
                self.fps,
                (self.width, self.height),
            )
            if writer.isOpened():
                self._cv_writer = writer
                return True
            writer.release()

        self._failed = True
        return False

    def write_frame(self, img: np.ndarray) -> bool:
        if self._closed or self._failed:
            return False
        if self._proc is None and self._cv_writer is None:
            h, w = img.shape[:2]
            if not self._open(w, h):
                return False

        frame = img
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = cv2.resize(frame, (self.width, self.height))

        if self._proc is not None:
            stdin = self._proc.stdin
            if stdin is None:
                self._failed = True
                return False
            try:
                if not frame.flags["C_CONTIGUOUS"]:
                    frame = np.ascontiguousarray(frame)
                stdin.write(memoryview(frame))
                self.frame_count += 1
                return True
            except (BrokenPipeError, OSError):
                self._failed = True
                return False

        if self._cv_writer is not None:
            self._cv_writer.write(frame)
            self.frame_count += 1
            return True

        return False

    def close(self, *, keep: bool = True) -> Path | None:
        if self._closed:
            return self.path if (keep and self.path.is_file() and self.path.stat().st_size > 0) else None
        self._closed = True

        ok = False
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if not keep:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                else:
                    proc.wait(timeout=30.0)
                    ok = proc.returncode == 0
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
                ok = True
            finally:
                self._cv_writer = None

        if keep and ok and not self._failed and self.frame_count > 0 and self.path.is_file():
            if self.path.stat().st_size > 0:
                return self.path

        self.path.unlink(missing_ok=True)
        return None


def _encode_video_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> bool:
    """Encode BGR frames to browser-playable MP4 (H.264 via ffmpeg when available, else OpenCV)."""
    if not frames_bgr:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    writer = StreamingVideoWriter(tmp_path, fps=fps)
    for img in frames_bgr:
        if not writer.write_frame(img):
            break
    encoded = writer.close(keep=True)
    if encoded is not None:
        os.replace(encoded, out_path)
        return True
    tmp_path.unlink(missing_ok=True)
    return False


class LeRobotDatasetStore:
    """Thread-safe LeRobot Parquet + dual-camera MP4 + q01/q99 stats store under `root_dir`."""

    def __init__(self, root_dir: str | Path, *, default_fps: int = 30) -> None:
        self.root = Path(root_dir)
        self.default_fps = int(default_fps)
        self._lock = threading.RLock()
        self._episodes: dict[int, dict] = {}
        self._tasks: dict[str, int] = {}
        self._cleanup_stale_temp_videos()
        self._load_meta_locked()

    @property
    def tmp_video_dir(self) -> Path:
        return self.root / ".tmp_videos"

    def _cleanup_stale_temp_videos(self) -> None:
        if not self.tmp_video_dir.is_dir():
            return
        for item in self.tmp_video_dir.glob("*.mp4"):
            try:
                item.unlink(missing_ok=True)
            except OSError:
                pass

    def allocate_temp_video_path(self, tag: str) -> Path:
        self.tmp_video_dir.mkdir(parents=True, exist_ok=True)
        return self.tmp_video_dir / f"{tag}_{uuid.uuid4().hex}.mp4"

    @property
    def meta_dir(self) -> Path:
        return self.root / "meta"

    def _chunk_id(self, episode_index: int) -> str:
        return f"chunk-{episode_index // CHUNKS_SIZE:03d}"

    def _data_rel(self, episode_index: int) -> str:
        return f"data/{self._chunk_id(episode_index)}/episode_{episode_index:06d}.parquet"

    def _video_rel(self, episode_index: int, video_key: str = VIDEO_KEY) -> str:
        return f"videos/{self._chunk_id(episode_index)}/{video_key}/episode_{episode_index:06d}.mp4"

    def _load_meta_locked(self) -> None:
        self._episodes.clear()
        self._tasks.clear()

        tasks_path = self.meta_dir / "tasks.jsonl"
        if tasks_path.is_file():
            for line in tasks_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    self._tasks[str(item["task"])] = int(item["task_index"])
                except Exception:
                    continue

        eps_path = self.meta_dir / "episodes.jsonl"
        if eps_path.is_file():
            for line in eps_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ep = json.loads(line)
                    idx = int(ep["episode_index"])
                    # Backfill newer dual-video keys for older single-camera episodes
                    if "has_wrist_video" not in ep:
                        ep["has_wrist_video"] = bool(ep.get("has_video") and ep.get("video_file"))
                        ep["wrist_video_file"] = ep.get("video_file") if ep["has_wrist_video"] else None
                    if "has_scene_video" not in ep:
                        ep["has_scene_video"] = False
                        ep["scene_video_file"] = None
                    self._episodes[idx] = ep
                except Exception:
                    continue

    def _write_stats_locked(self, eps_sorted: list[dict]) -> None:
        """Recompute global meta/stats.json and meta/episodes_stats.jsonl with q01/q99 quantiles."""
        per_col_chunks: dict[str, list[np.ndarray]] = {col: [] for col in STATS_COLUMNS}
        ep_stat_lines: list[str] = []

        for ep in eps_sorted:
            data_abs = self.root / str(ep["data_file"])
            if not data_abs.is_file():
                continue
            try:
                table = pq.read_table(data_abs, columns=list(STATS_COLUMNS))
            except Exception:
                continue
            ep_stats: dict[str, Any] = {}
            for col in STATS_COLUMNS:
                if col not in table.column_names:
                    continue
                arr = np.asarray(table[col].to_pylist(), dtype=np.float64)
                if arr.size == 0:
                    continue
                per_col_chunks[col].append(arr)
                ep_stats[col] = _compute_feature_stats(arr)
            ep_stat_lines.append(
                json.dumps(
                    {"episode_index": int(ep["episode_index"]), "stats": ep_stats},
                    ensure_ascii=False,
                )
            )

        global_stats: dict[str, Any] = {}
        for col, chunks in per_col_chunks.items():
            if chunks:
                merged = np.concatenate(chunks, axis=0)
                global_stats[col] = _compute_feature_stats(merged)

        _atomic_write_text(
            self.meta_dir / "stats.json",
            json.dumps(global_stats, indent=2, ensure_ascii=False) + "\n",
        )
        ep_stats_text = "\n".join(ep_stat_lines)
        if ep_stats_text:
            ep_stats_text += "\n"
        _atomic_write_text(self.meta_dir / "episodes_stats.jsonl", ep_stats_text)

    def _write_meta_locked(self) -> None:
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        eps_sorted = [self._episodes[k] for k in sorted(self._episodes)]
        tasks_sorted = sorted(self._tasks.items(), key=lambda kv: kv[1])

        eps_text = "\n".join(json.dumps(ep, ensure_ascii=False) for ep in eps_sorted)
        if eps_text:
            eps_text += "\n"
        _atomic_write_text(self.meta_dir / "episodes.jsonl", eps_text)

        tasks_text = "\n".join(
            json.dumps({"task_index": tid, "task": task}, ensure_ascii=False)
            for task, tid in tasks_sorted
        )
        if tasks_text:
            tasks_text += "\n"
        _atomic_write_text(self.meta_dir / "tasks.jsonl", tasks_text)

        total_frames = sum(int(ep.get("length", 0)) for ep in eps_sorted)
        total_videos = sum(
            (1 if ep.get("has_wrist_video") else 0) + (1 if ep.get("has_scene_video") else 0)
            for ep in eps_sorted
        )
        video_meta_info = {
            "video.fps": float(self.default_fps),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
        }
        features: dict[str, Any] = {
            "observation.state": {"dtype": "float32", "shape": [8], "names": STATE_NAMES},
            "observation.velocity": {"dtype": "float32", "shape": [7], "names": VEL_NAMES},
            "observation.effort": {"dtype": "float32", "shape": [8], "names": STATE_NAMES},
            "observation.tcp_pose": {"dtype": "float32", "shape": [6], "names": TCP_NAMES},
            "action": {"dtype": "float32", "shape": [8], "names": STATE_NAMES},
            VIDEO_KEY: {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
                "info": video_meta_info,
            },
            SCENE_VIDEO_KEY: {
                "dtype": "video",
                "shape": [480, 640, 3],
                "names": ["height", "width", "channel"],
                "info": video_meta_info,
            },
        }
        info = {
            "codebase_version": "v2.1",
            "robot_type": "unitree_r1_7a",
            "total_episodes": len(eps_sorted),
            "total_frames": total_frames,
            "total_tasks": len(tasks_sorted),
            "total_videos": total_videos,
            "chunks_size": CHUNKS_SIZE,
            "fps": self.default_fps,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
        }
        _atomic_write_text(
            self.meta_dir / "info.json", json.dumps(info, indent=2, ensure_ascii=False) + "\n"
        )
        self._write_stats_locked(eps_sorted)

    def _get_or_create_task_index_locked(self, task: str) -> int:
        clean = task.strip() or "teleop_demo"
        if clean not in self._tasks:
            next_id = max(self._tasks.values(), default=-1) + 1
            self._tasks[clean] = next_id
        return self._tasks[clean]

    def list_episodes(self, arm: str | None = None) -> list[dict]:
        with self._lock:
            eps = list(self._episodes.values())
            if arm is not None:
                eps = [ep for ep in eps if ep.get("arm") == arm]
            eps.sort(key=lambda ep: int(ep["episode_index"]), reverse=True)
            return [dict(ep) for ep in eps]

    def get_episode_meta(self, episode_index: int) -> dict | None:
        with self._lock:
            ep = self._episodes.get(int(episode_index))
            return dict(ep) if ep is not None else None

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            stats_path = self.meta_dir / "stats.json"
            if not stats_path.is_file():
                if self._episodes:
                    self._write_meta_locked()
                else:
                    return {}
            try:
                return json.loads(stats_path.read_text(encoding="utf-8"))
            except Exception:
                return {}

    def video_path(
        self, episode_index: int, camera: Literal["wrist", "scene"] | None = None
    ) -> Path | None:
        meta = self.get_episode_meta(episode_index)
        if not meta:
            return None

        if camera == "scene":
            rel = meta.get("scene_video_file")
        elif camera == "wrist":
            rel = meta.get("wrist_video_file") or (
                meta.get("video_file") if meta.get("has_wrist_video", True) else None
            )
        else:
            rel = (
                meta.get("wrist_video_file")
                or meta.get("video_file")
                or meta.get("scene_video_file")
            )

        if not rel:
            return None
        path = self.root / str(rel)
        return path if path.is_file() else None

    def save_episode(
        self,
        *,
        arm: str,
        side: str,
        task: str,
        fps: float,
        source_mode: str,
        frames: list[dict],
        video_frames_bgr: list[np.ndarray] | None = None,
        scene_video_frames_bgr: list[np.ndarray] | None = None,
        wrist_video_path: Path | None = None,
        scene_video_path: Path | None = None,
    ) -> dict:
        if len(frames) < 2:
            if wrist_video_path is not None:
                wrist_video_path.unlink(missing_ok=True)
            if scene_video_path is not None:
                scene_video_path.unlink(missing_ok=True)
            raise ValueError("Episode must contain at least 2 frames")

        with self._lock:
            ep_idx = max(self._episodes.keys(), default=-1) + 1
            clean_task = task.strip() or f"{arm}_demo_{ep_idx:03d}"
            task_idx = self._get_or_create_task_index_locked(clean_task)

        n = len(frames)
        table = pa.table(
            {
                "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
                "frame_index": pa.array(list(range(n)), type=pa.int64()),
                "timestamp": pa.array([float(f["timestamp"]) for f in frames], type=pa.float32()),
                "task_index": pa.array([task_idx] * n, type=pa.int64()),
                "observation.state": pa.array(
                    [f["observation.state"] for f in frames], type=pa.list_(pa.float32(), 8)
                ),
                "observation.velocity": pa.array(
                    [f["observation.velocity"] for f in frames], type=pa.list_(pa.float32(), 7)
                ),
                "observation.effort": pa.array(
                    [f["observation.effort"] for f in frames], type=pa.list_(pa.float32(), 8)
                ),
                "observation.tcp_pose": pa.array(
                    [f["observation.tcp_pose"] for f in frames], type=pa.list_(pa.float32(), 6)
                ),
                "action": pa.array([f["action"] for f in frames], type=pa.list_(pa.float32(), 8)),
            },
            schema=PARQUET_SCHEMA,
        )

        data_rel = self._data_rel(ep_idx)
        data_abs = self.root / data_rel
        data_abs.parent.mkdir(parents=True, exist_ok=True)
        tmp_pq = data_abs.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp_pq, compression="snappy")
        os.replace(tmp_pq, data_abs)

        has_wrist_video = False
        wrist_video_rel: str | None = None
        if wrist_video_path is not None and wrist_video_path.is_file() and wrist_video_path.stat().st_size > 0:
            cand = self._video_rel(ep_idx, VIDEO_KEY)
            dest = self.root / cand
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(wrist_video_path, dest)
            has_wrist_video = True
            wrist_video_rel = cand
        elif video_frames_bgr:
            cand = self._video_rel(ep_idx, VIDEO_KEY)
            if _encode_video_mp4(video_frames_bgr, self.root / cand, fps=fps):
                has_wrist_video = True
                wrist_video_rel = cand

        has_scene_video = False
        scene_video_rel: str | None = None
        if scene_video_path is not None and scene_video_path.is_file() and scene_video_path.stat().st_size > 0:
            cand = self._video_rel(ep_idx, SCENE_VIDEO_KEY)
            dest = self.root / cand
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(scene_video_path, dest)
            has_scene_video = True
            scene_video_rel = cand
        elif scene_video_frames_bgr:
            cand = self._video_rel(ep_idx, SCENE_VIDEO_KEY)
            if _encode_video_mp4(scene_video_frames_bgr, self.root / cand, fps=fps):
                has_scene_video = True
                scene_video_rel = cand

        video_keys = []
        if has_wrist_video:
            video_keys.append(VIDEO_KEY)
        if has_scene_video:
            video_keys.append(SCENE_VIDEO_KEY)
        has_video = bool(has_wrist_video or has_scene_video)
        primary_video_rel = wrist_video_rel or scene_video_rel

        duration_s = float(frames[-1]["timestamp"])
        meta = {
            "episode_index": ep_idx,
            "arm": arm,
            "side": side,
            "tasks": [clean_task],
            "task": clean_task,
            "task_index": task_idx,
            "length": n,
            "fps": round(float(fps), 2),
            "duration_s": round(duration_s, 3),
            "source_mode": source_mode,
            "has_video": has_video,
            "has_wrist_video": has_wrist_video,
            "has_scene_video": has_scene_video,
            "video_key": video_keys[0] if video_keys else None,
            "video_keys": video_keys,
            "data_file": data_rel,
            "video_file": primary_video_rel,
            "wrist_video_file": wrist_video_rel,
            "scene_video_file": scene_video_rel,
            "created_at": time.time(),
        }
        with self._lock:
            self._episodes[ep_idx] = meta
            self._write_meta_locked()
        release_process_memory()
        return dict(meta)

    def load_trajectory(self, episode_index: int) -> LoadedTrajectory:
        meta = self.get_episode_meta(episode_index)
        if meta is None:
            raise KeyError(f"Episode {episode_index} not found")
        data_abs = self.root / str(meta["data_file"])
        if not data_abs.is_file():
            raise FileNotFoundError(f"Parquet file missing: {data_abs}")

        table = pq.read_table(data_abs, columns=["timestamp", "observation.state", "action"])
        ts = np.asarray(table["timestamp"].to_pylist(), dtype=np.float64)
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        return LoadedTrajectory(
            episode_index=int(meta["episode_index"]),
            arm=str(meta["arm"]),
            side=str(meta["side"]),
            task=str(meta["task"]),
            fps=float(meta.get("fps", self.default_fps)),
            timestamps=ts,
            q_rad=states[:, :7],
            gripper=states[:, 7],
        )

    def delete_episode(self, episode_index: int) -> None:
        with self._lock:
            ep = self._episodes.pop(int(episode_index), None)
            if ep is None:
                raise KeyError(f"Episode {episode_index} not found")
            data_abs = self.root / str(ep["data_file"])
            if data_abs.is_file():
                data_abs.unlink(missing_ok=True)
            for key in ("video_file", "wrist_video_file", "scene_video_file"):
                rel = ep.get(key)
                if rel:
                    vid_abs = self.root / str(rel)
                    if vid_abs.is_file():
                        vid_abs.unlink(missing_ok=True)
            self._write_meta_locked()
