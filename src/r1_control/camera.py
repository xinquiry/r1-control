"""Lazy on-demand V4L2/OpenCV MJPEG camera streamer with mock fallback."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .config import SystemConfig


class CameraStream:
    """Single camera capture worker that auto-starts on demand and auto-stops when idle."""

    def __init__(
        self,
        name: str,
        device: str,
        *,
        mock: bool = False,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        jpeg_quality: int = 75,
        idle_timeout_s: float = 6.0,
    ) -> None:
        self.name = name
        self.device = device
        self.mock = mock
        self.width = width
        self.height = height
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self.idle_timeout_s = idle_timeout_s

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._frame: bytes | None = None
        self._bgr: np.ndarray | None = None
        self._frame_seq = 0
        self._last_access = 0.0
        self._last_error: str | None = None

    @property
    def exists(self) -> bool:
        return True if self.mock else Path(self.device).exists()

    def info(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "device": self.device,
                "label": Path(self.device).name,
                "exists": self.exists,
                "mock": self.mock,
                "active": self._thread is not None and self._thread.is_alive(),
                "error": self._last_error,
            }

    def _ensure_started(self) -> None:
        with self._lock:
            self._last_access = time.monotonic()
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._last_error = None
            self._thread = threading.Thread(
                target=self._capture_loop, name=f"r1-cam-{self.name}", daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        self._stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
            self._cond.notify_all()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def get_frame(self, timeout_s: float = 2.0) -> bytes | None:
        self._ensure_started()
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._last_access = time.monotonic()
            while self._frame is None and not self._stop_evt.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=rem)
            return self._frame

    def get_latest_bgr(self, timeout_s: float = 0.25) -> np.ndarray | None:
        """Return a copy of the latest BGR image without re-decoding JPEG."""
        self._ensure_started()
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._last_access = time.monotonic()
            while self._bgr is None and not self._stop_evt.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=rem)
            return None if self._bgr is None else self._bgr.copy()

    def mjpeg_generator(self) -> Iterator[bytes]:
        self._ensure_started()
        last_seq = -1
        while not self._stop_evt.is_set():
            with self._lock:
                self._last_access = time.monotonic()
                if self._frame_seq == last_seq:
                    self._cond.wait(timeout=1.0)
                if self._frame is None:
                    continue
                if self._frame_seq == last_seq:
                    continue
                frame = self._frame
                last_seq = self._frame_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                + frame
                + b"\r\n"
            )

    def _encode_mock_frame(self, idx: int) -> tuple[np.ndarray, bytes]:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (22, 18, 15)
        cv2.putText(
            img,
            f"{self.name} (MOCK CAMERA)",
            (28, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (240, 190, 60),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            time.strftime("%H:%M:%S") + f"  frame={idx}",
            (28, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (180, 200, 220),
            1,
            cv2.LINE_AA,
        )
        cx = int(320 + 180 * np.sin(idx * 0.08))
        cv2.circle(img, (cx, 230), 28, (212, 182, 6), -1)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return img, (buf.tobytes() if ok else b"")

    def _capture_loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        cap = None
        idx = 0
        try:
            if not self.mock:
                resolved = (
                    str(Path(self.device).resolve()) if Path(self.device).exists() else self.device
                )
                backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
                cap = cv2.VideoCapture(resolved, backend)
                if not cap.isOpened():
                    with self._lock:
                        self._last_error = f"Could not open camera {self.device}"
                        self._cond.notify_all()
                    return
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                with self._lock:
                    if t0 - self._last_access > self.idle_timeout_s:
                        break

                if self.mock:
                    bgr, jpg = self._encode_mock_frame(idx)
                    idx += 1
                else:
                    assert cap is not None
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        time.sleep(0.05)
                        continue
                    ok_enc, buf = cv2.imencode(
                        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                    )
                    if not ok_enc:
                        continue
                    jpg = buf.tobytes()

                with self._lock:
                    self._bgr = bgr
                    self._frame = jpg
                    self._frame_seq += 1
                    self._last_error = None
                    self._cond.notify_all()

                sleep_s = period - (time.monotonic() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except Exception as exc:  # pragma: no cover
            with self._lock:
                self._last_error = str(exc)
                self._cond.notify_all()
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._thread = None


class CameraManager:
    """Manages optional cameras attached to configured arms."""

    def __init__(self, config: SystemConfig, *, mock: bool = False) -> None:
        self.config = config
        self.mock = mock
        self.cameras: dict[str, CameraStream] = self._build(mock)

    def _build(self, mock: bool) -> dict[str, CameraStream]:
        return {
            name: CameraStream(name, arm.camera, mock=mock)
            for name, arm in self.config.arms.items()
            if arm.camera
        }

    def set_mock(self, mock: bool) -> None:
        if bool(mock) == self.mock:
            return
        self.close_all()
        self.mock = bool(mock)
        self.cameras = self._build(self.mock)

    def list_info(self) -> dict[str, dict]:
        return {name: cam.info() for name, cam in self.cameras.items()}

    def get(self, name: str) -> CameraStream:
        if name not in self.cameras:
            raise KeyError(f"No camera configured for '{name}'. Available: {sorted(self.cameras)}")
        return self.cameras[name]

    def close_all(self) -> None:
        for cam in self.cameras.values():
            cam.close()
