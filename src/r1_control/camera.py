"""Lazy on-demand V4L2/OpenCV MJPEG & 16-bit Depth (RGB-D) camera streamer with mock fallback."""

from __future__ import annotations

import errno
import fcntl
import json
import mmap
import os
import re
import select
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from .config import SceneCameraConfig, SystemConfig

# Verified Linux 64-bit V4L2 ioctl ABI constants (x86_64 & aarch64).
_V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
_V4L2_MEMORY_MMAP = 1
_VIDIOC_ENUM_FMT = 0xC0405602  # sizeof(v4l2_fmtdesc) = 64
_VIDIOC_G_FMT = 0xC0D05604  # sizeof(v4l2_format) = 208
_VIDIOC_S_FMT = 0xC0D05605  # sizeof(v4l2_format) = 208
_VIDIOC_REQBUFS = 0xC0145608  # sizeof(v4l2_requestbuffers) = 20
_VIDIOC_QUERYBUF = 0xC0585609  # sizeof(v4l2_buffer) = 88
_VIDIOC_QBUF = 0xC058560F
_VIDIOC_DQBUF = 0xC0585611
_VIDIOC_STREAMON = 0x40045612
_VIDIOC_STREAMOFF = 0x40045613

_DEPTH_FOURCCS = frozenset({"Z16 ", "Y16 "})
_RGB_FOURCCS = ("MJPG", "YUYV", "BGR3", "RGB3")

_GRID_NAMES = (
    ("top_left", "top_center", "top_right"),
    ("mid_left", "center", "mid_right"),
    ("bottom_left", "bottom_center", "bottom_right"),
)


def _fourcc_to_int(code: str) -> int:
    b = code.encode("ascii")
    if len(b) != 4:
        raise ValueError(f"FourCC must be 4 ASCII chars: {code!r}")
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


def _int_to_fourcc(val: int) -> str:
    return bytes((val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF, (val >> 24) & 0xFF)).decode(
        "ascii", errors="replace"
    )


def _enum_v4l2_capture_formats(dev_path: str) -> list[str]:
    """Query V4L2 capture pixel formats on Linux without starting streaming."""
    if not sys.platform.startswith("linux"):
        return []
    formats: list[str] = []
    try:
        fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return []
    try:
        idx = 0
        while idx < 32:
            buf = bytearray(64)
            struct.pack_into("<II", buf, 0, idx, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            try:
                fcntl.ioctl(fd, _VIDIOC_ENUM_FMT, buf, True)
            except OSError as exc:
                if exc.errno == errno.EINVAL:
                    break
                break
            pixfmt = struct.unpack_from("<I", buf, 44)[0]
            formats.append(_int_to_fourcc(pixfmt))
            idx += 1
    finally:
        os.close(fd)
    return formats


def _v4l2_sysfs_identity(video_name: str) -> str:
    """Collect readable identity strings (card name, USB product/serial) for /sys/class/video4linux/<video_name>."""
    parts: list[str] = [video_name]
    base = Path("/sys/class/video4linux") / video_name
    for rel in ("name", "device/interface", "device/../product", "device/../serial", "device/../manufacturer"):
        p = base / rel
        try:
            if p.exists():
                parts.append(p.read_text(encoding="utf-8", errors="ignore").strip())
        except OSError:
            pass
    return " ".join(p for p in parts if p)


def resolve_v4l2_device(spec: str | None, *, want_depth: bool = False) -> str | None:
    """Resolve either an explicit device path or `auto:<pattern>` to a real V4L2 node.

    Using `auto:Orbbec_Gemini_335` cleanly separates the RGB (MJPG/YUYV) and Depth (Z16)
    interfaces even when Linux udev `/dev/v4l/by-id/` symlinks collide across USB interfaces.
    """
    if not spec:
        return None
    if not spec.startswith("auto:"):
        p = Path(spec)
        return str(p.resolve()) if p.exists() else None

    if not sys.platform.startswith("linux"):
        return None

    pattern = spec[len("auto:") :].strip().lower()
    tokens = [tok for tok in pattern.replace("_", " ").replace("-", " ").split() if tok]
    sys_v4l = Path("/sys/class/video4linux")
    if not sys_v4l.exists():
        return None

    entries: list[tuple[int, str]] = []
    for child in sys_v4l.iterdir():
        if not child.name.startswith("video"):
            continue
        suffix = child.name[5:]
        if not suffix.isdigit():
            continue
        entries.append((int(suffix), child.name))
    entries.sort(key=lambda item: item[0])

    # Collect matching nodes along with their formats.
    best_rgb: tuple[int, str] | None = None
    for _, vname in entries:
        ident = _v4l2_sysfs_identity(vname).lower()
        if "v4l2loopback" in ident or "kasm" in ident:
            continue
        if tokens and not all(tok in ident for tok in tokens):
            continue
        dev_path = f"/dev/{vname}"
        fmts = _enum_v4l2_capture_formats(dev_path)
        if not fmts:
            continue
        if want_depth:
            if any(f in _DEPTH_FOURCCS for f in fmts):
                return dev_path
        else:
            for rank, preferred in enumerate(_RGB_FOURCCS):
                if preferred in fmts:
                    if best_rgb is None or rank < best_rgb[0]:
                        best_rgb = (rank, dev_path)
                    break

    return best_rgb[1] if best_rgb is not None else None


class V4L2DepthCapture:
    """Pure-Python Linux V4L2 mmap reader for 16-bit depth cameras (e.g. Orbbec Gemini 335 Z16).

    OpenCV's V4L2 backend rejects Z16-only UVC depth nodes during `open()`. Driving V4L2
    directly via ioctl + mmap gives zero-dependency 16-bit millimeter depth at 30 fps.
    """

    def __init__(self, device: str, width: int = 640, height: int = 480, num_buffers: int = 4) -> None:
        self.device = device
        self.req_width = int(width)
        self.req_height = int(height)
        self.num_buffers = max(2, int(num_buffers))

        self._fd: int = -1
        self._mmaps: list[mmap.mmap] = []
        self._buf_lengths: list[int] = []
        self._streaming = False
        self.width = self.req_width
        self.height = self.req_height
        self.bytesperline = self.req_width * 2
        self.pixelformat = "Z16 "

    def open(self) -> None:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("V4L2DepthCapture is only supported on Linux")
        fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        self._fd = fd
        try:
            negotiated = False
            last_err: OSError | None = None
            for code in ("Z16 ", "Y16 "):
                fmt = bytearray(208)
                struct.pack_into(
                    "<I", fmt, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE
                )
                struct.pack_into(
                    "<III", fmt, 8, self.req_width, self.req_height, _fourcc_to_int(code)
                )
                try:
                    fcntl.ioctl(fd, _VIDIOC_S_FMT, fmt, True)
                    w, h, pix = struct.unpack_from("<III", fmt, 8)
                    bpl = struct.unpack_from("<I", fmt, 24)[0]
                    got = _int_to_fourcc(pix)
                    if got in _DEPTH_FOURCCS and w > 0 and h > 0:
                        self.width = int(w)
                        self.height = int(h)
                        self.bytesperline = int(bpl) if bpl >= w * 2 else int(w * 2)
                        self.pixelformat = got
                        negotiated = True
                        break
                except OSError as exc:
                    last_err = exc
            if not negotiated:
                raise RuntimeError(
                    f"Failed to negotiate Z16/Y16 depth format on {self.device}: {last_err}"
                )

            req = bytearray(20)
            struct.pack_into(
                "<III", req, 0, self.num_buffers, _V4L2_BUF_TYPE_VIDEO_CAPTURE, _V4L2_MEMORY_MMAP
            )
            fcntl.ioctl(fd, _VIDIOC_REQBUFS, req, True)
            count = struct.unpack_from("<I", req, 0)[0]
            if count < 2:
                raise RuntimeError(f"V4L2 allocated insufficient depth buffers ({count})")

            for idx in range(count):
                qbuf = bytearray(88)
                struct.pack_into("<II", qbuf, 0, idx, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", qbuf, 60, _V4L2_MEMORY_MMAP)
                fcntl.ioctl(fd, _VIDIOC_QUERYBUF, qbuf, True)
                offset = struct.unpack_from("<I", qbuf, 64)[0]
                length = struct.unpack_from("<I", qbuf, 72)[0]
                mm = mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset)
                self._mmaps.append(mm)
                self._buf_lengths.append(length)
                fcntl.ioctl(fd, _VIDIOC_QBUF, qbuf, True)

            buf_type = struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE)
            fcntl.ioctl(fd, _VIDIOC_STREAMON, buf_type)
            self._streaming = True
        except BaseException:
            self.close()
            raise

    def read(self, timeout_s: float = 1.0) -> np.ndarray | None:
        if self._fd < 0 or not self._streaming:
            return None
        rlist, _, _ = select.select([self._fd], [], [], timeout_s)
        if not rlist:
            return None
        dq = bytearray(88)
        struct.pack_into("<II", dq, 0, 0, _V4L2_BUF_TYPE_VIDEO_CAPTURE)
        struct.pack_into("<I", dq, 60, _V4L2_MEMORY_MMAP)
        try:
            fcntl.ioctl(self._fd, _VIDIOC_DQBUF, dq, True)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EINTR):
                return None
            raise

        idx = struct.unpack_from("<I", dq, 0)[0]
        bytesused = struct.unpack_from("<I", dq, 8)[0]
        frame: np.ndarray | None = None
        try:
            mm = self._mmaps[idx]
            need = self.height * self.bytesperline
            if bytesused >= need:
                raw = mm[:need]
                u8 = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.bytesperline)
                frame = u8[:, : self.width * 2].copy().view(np.uint16).reshape(self.height, self.width)
        finally:
            fcntl.ioctl(self._fd, _VIDIOC_QBUF, dq, True)
        return frame

    def close(self) -> None:
        if self._fd >= 0 and self._streaming:
            try:
                buf_type = struct.pack("<I", _V4L2_BUF_TYPE_VIDEO_CAPTURE)
                fcntl.ioctl(self._fd, _VIDIOC_STREAMOFF, buf_type)
            except OSError:
                pass
            self._streaming = False
        for mm in self._mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
        self._buf_lengths.clear()
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def sample_depth_summary(
    depth_m: np.ndarray,
    *,
    min_m: float = 0.15,
    max_m: float = 2.50,
    points: list[tuple[float, float]] | None = None,
    intrinsics: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Summarize a float32 depth map (meters) into a compact VLM-friendly dictionary."""
    h, w = depth_m.shape[:2]
    valid_mask = np.isfinite(depth_m) & (depth_m >= min_m) & (depth_m <= max_m)
    valid_vals = depth_m[valid_mask]
    valid_ratio = float(valid_vals.size) / float(max(1, h * w))

    # Central 7x7 patch median
    cy, cx = h // 2, w // 2
    patch = depth_m[max(0, cy - 3) : min(h, cy + 4), max(0, cx - 3) : min(w, cx + 4)]
    pvalid = patch[np.isfinite(patch) & (patch >= min_m) & (patch <= max_m)]
    center_m = round(float(np.median(pvalid)), 3) if pvalid.size > 0 else None

    # 3x3 spatial depth grid (robust median per cell)
    grid_m: dict[str, float | None] = {}
    for r in range(3):
        y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
        for c in range(3):
            x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
            cell = depth_m[y0:y1, x0:x1]
            cvalid = cell[np.isfinite(cell) & (cell >= min_m) & (cell <= max_m)]
            grid_m[_GRID_NAMES[r][c]] = (
                round(float(np.median(cvalid)), 3) if cvalid.size >= 16 else None
            )

    summary: dict[str, Any] = {
        "resolution": [int(w), int(h)],
        "range_m": [round(float(min_m), 2), round(float(max_m), 2)],
        "valid_ratio": round(valid_ratio, 3),
        "min_m": round(float(np.percentile(valid_vals, 2)), 3) if valid_vals.size > 0 else None,
        "max_m": round(float(np.percentile(valid_vals, 98)), 3) if valid_vals.size > 0 else None,
        "center_m": center_m,
        "grid_m": grid_m,
    }

    if points:
        measured: list[dict[str, Any]] = []
        for u, v in points:
            u_clamped = max(0.0, min(1.0, float(u)))
            v_clamped = max(0.0, min(1.0, float(v)))
            px = min(w - 1, max(0, int(round(u_clamped * (w - 1)))))
            py = min(h - 1, max(0, int(round(v_clamped * (h - 1)))))
            sub = depth_m[max(0, py - 3) : min(h, py + 4), max(0, px - 3) : min(w, px + 4)]
            svalid = sub[np.isfinite(sub) & (sub >= min_m) & (sub <= max_m)]
            d_m = round(float(np.median(svalid)), 3) if svalid.size > 0 else None
            entry: dict[str, Any] = {
                "uv": [round(u_clamped, 3), round(v_clamped, 3)],
                "pixel": [px, py],
                "depth_m": d_m,
            }
            if d_m is not None and intrinsics is not None:
                fx, fy, icx, icy = intrinsics
                if fx > 0 and fy > 0:
                    entry["camera_xyz_m"] = [
                        round((px - icx) * d_m / fx, 4),
                        round((py - icy) * d_m / fy, 4),
                        round(d_m, 4),
                    ]
            measured.append(entry)
        summary["sampled_points"] = measured

    return summary


def colorize_depth(
    depth_m: np.ndarray,
    *,
    min_m: float = 0.15,
    max_m: float = 2.50,
    overlay_grid: bool = False,
) -> np.ndarray:
    """Render a float32 depth map (meters) as an intuitive Turbo colormap BGR image with legend."""
    h, w = depth_m.shape[:2]
    valid = np.isfinite(depth_m) & (depth_m >= min_m) & (depth_m <= max_m)
    span = max(1e-3, max_m - min_m)
    # Near = warm (red/orange), Far = cool (blue) -> invert normalized distance for intuitive proximity cue
    norm = np.clip((depth_m - min_m) / span, 0.0, 1.0)
    u8 = ((1.0 - norm) * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = (24, 22, 20)

    if overlay_grid:
        for frac in (1 / 3, 2 / 3):
            x = int(round(w * frac))
            y = int(round(h * frac))
            cv2.line(vis, (x, 0), (x, h), (220, 220, 220), 1, cv2.LINE_AA)
            cv2.line(vis, (0, y), (w, y), (220, 220, 220), 1, cv2.LINE_AA)
        for r in range(3):
            y0, y1 = int(r * h / 3), int((r + 1) * h / 3)
            for c in range(3):
                x0, x1 = int(c * w / 3), int((c + 1) * w / 3)
                cell = depth_m[y0:y1, x0:x1]
                cvalid = cell[np.isfinite(cell) & (cell >= min_m) & (cell <= max_m)]
                label = f"{float(np.median(cvalid)):.2f}m" if cvalid.size >= 16 else "--"
                tx, ty = x0 + 8, y0 + 22
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Compact bottom legend bar (near -> far)
    bar_w = min(180, w // 3)
    bar_h = 10
    bx0, by0 = w - bar_w - 14, h - bar_h - 14
    grad = np.linspace(255, 0, bar_w, dtype=np.uint8).reshape(1, bar_w)
    grad_img = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), cv2.COLORMAP_TURBO)
    cv2.rectangle(vis, (bx0 - 6, by0 - 18), (bx0 + bar_w + 6, by0 + bar_h + 6), (15, 18, 26), -1)
    vis[by0 : by0 + bar_h, bx0 : bx0 + bar_w] = grad_img
    cv2.putText(
        vis, f"{min_m:.2f}m", (bx0, by0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 240, 245), 1, cv2.LINE_AA
    )
    cv2.putText(
        vis,
        f"{max_m:.2f}m",
        (bx0 + bar_w - 42, by0 - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return vis

_V4L_BY_ID = re.compile(r"/dev/v4l/by-id/usb-(?P<name>[^_/]+)_")
_MACOS_CAMERA_CACHE: tuple[float, tuple[str, ...]] | None = None
_MACOS_CAMERA_TTL_S = 10.0


def _macos_camera_names() -> tuple[str, ...]:
    """Video device names in OpenCV's AVFoundation index order (macOS only).

    OpenCV (cap_avfoundation_mac.mm) sorts capture devices by uniqueID, so index 0 is not
    necessarily the built-in camera and system_profiler's own order does not match. The
    listing is cached briefly so UI polling stays cheap while hot-plugged cameras still show up.
    """
    global _MACOS_CAMERA_CACHE
    if sys.platform != "darwin":
        return ()
    now = time.monotonic()
    if _MACOS_CAMERA_CACHE is not None and now - _MACOS_CAMERA_CACHE[0] < _MACOS_CAMERA_TTL_S:
        return _MACOS_CAMERA_CACHE[1]
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
        items = json.loads(out).get("SPCameraDataType", [])
        items = sorted(items, key=lambda it: str(it.get("spcamera_unique-id", "")))
        names = tuple(str(it.get("_name", "")) for it in items)
    except (OSError, subprocess.SubprocessError, ValueError):
        names = ()
    _MACOS_CAMERA_CACHE = (now, names)
    return names


def _invalidate_macos_camera_cache() -> None:
    global _MACOS_CAMERA_CACHE
    _MACOS_CAMERA_CACHE = None


def resolve_macos_camera(device: str | None) -> int | None:
    """Map a Linux camera spec to an OpenCV AVFoundation index on macOS (RGB only).

    Accepts the same specs the config uses on Linux: a `/dev/v4l/by-id/usb-<NAME>_...` path,
    a bare device name, or `auto:<pattern>`. Returns None off macOS or when nothing matches.
    """
    if not device or sys.platform != "darwin":
        return None
    names = _macos_camera_names()
    if device.startswith("auto:"):
        pattern = device[len("auto:") :].strip().lower()
        tokens = [tok for tok in pattern.replace("_", " ").replace("-", " ").split() if tok]
        for idx, name in enumerate(names):
            if tokens and all(tok in name.lower() for tok in tokens):
                return idx
        return None
    m = _V4L_BY_ID.search(device)
    name = m.group("name") if m else device
    return names.index(name) if name in names else None


class CameraStream:
    """Single camera capture worker (RGB + optional 16-bit Depth) with lazy auto-start/idle-stop."""

    def __init__(
        self,
        name: str,
        device: str,
        *,
        role: Literal["wrist", "scene"] = "wrist",
        label: str | None = None,
        depth_device: str | None = None,
        depth_scale_m: float = 0.001,
        min_depth_m: float = 0.15,
        max_depth_m: float = 2.50,
        intrinsics: tuple[float, float, float, float] | None = None,
        mock: bool = False,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        jpeg_quality: int = 75,
        idle_timeout_s: float = 6.0,
    ) -> None:
        self.name = name
        self.role = role
        self.device = device
        self.label = label or Path(device).name
        self.depth_device = depth_device
        self.depth_scale_m = float(depth_scale_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.intrinsics = intrinsics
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
        self._frame_t = 0.0  # monotonic time of the latest captured RGB frame
        self._last_access = 0.0
        self._last_error: str | None = None
        # A camera that stops delivering frames (USB glitch, host sleep, re-plug) is reopened
        # after reopen_after_s, and a frame older than stale_after_s is never served as live.
        self.reopen_after_s = 1.5
        self.stale_after_s = 2.0

        # Independent depth capture state so depth works even if RGB is busy (or vice versa)
        self._depth_lock = threading.Lock()
        self._depth_cond = threading.Condition(self._depth_lock)
        self._depth_thread: threading.Thread | None = None
        self._depth_stop_evt = threading.Event()
        self._depth_m: np.ndarray | None = None
        self._depth_jpg: bytes | None = None
        self._depth_seq = 0
        self._depth_last_access = 0.0
        self._depth_error: str | None = None

        # Cached auto-resolution so info() polling doesn't repeatedly scan sysfs
        self._resolve_cache: dict[bool, tuple[float, str | None]] = {}

    def _resolve_node(self, *, want_depth: bool = False) -> str | None:
        spec = self.depth_device if want_depth else self.device
        if not spec:
            return None
        if not spec.startswith("auto:"):
            p = Path(spec)
            return str(p.resolve()) if p.exists() else None
        now = time.monotonic()
        cached = self._resolve_cache.get(want_depth)
        if cached is not None and (now - cached[0]) < 3.0:
            if cached[1] is None or Path(cached[1]).exists():
                return cached[1]
        resolved = resolve_v4l2_device(spec, want_depth=want_depth)
        self._resolve_cache[want_depth] = (now, resolved)
        return resolved

    @property
    def exists(self) -> bool:
        if self.mock:
            return True
        if self._resolve_node(want_depth=False) is not None:
            return True
        return resolve_macos_camera(self.device) is not None

    @property
    def depth_configured(self) -> bool:
        return bool(self.depth_device)

    @property
    def depth_exists(self) -> bool:
        if not self.depth_device:
            return False
        if self.mock:
            return True
        return self._resolve_node(want_depth=True) is not None

    def info(self) -> dict[str, Any]:
        resolved_rgb = None if self.mock else self._resolve_node(want_depth=False)
        if not self.mock and resolved_rgb is None:
            mac_idx = resolve_macos_camera(self.device)
            if mac_idx is not None:
                resolved_rgb = f"avfoundation:{mac_idx}"
        resolved_depth = None if (self.mock or not self.depth_device) else self._resolve_node(want_depth=True)
        with self._lock:
            rgb_active = self._thread is not None and self._thread.is_alive()
            rgb_err = self._last_error
            frame_age = round(time.monotonic() - self._frame_t, 2) if self._frame is not None else None
        with self._depth_lock:
            dep_active = self._depth_thread is not None and self._depth_thread.is_alive()
            dep_err = self._depth_error
        return {
            "name": self.name,
            "role": self.role,
            "device": resolved_rgb or self.device,
            "label": self.label,
            "exists": True if self.mock else (resolved_rgb is not None),
            "mock": self.mock,
            "active": rgb_active,
            "frame_age_s": frame_age,
            "error": rgb_err,
            "depth_supported": bool(self.depth_device) and (True if self.mock else (resolved_depth is not None)),
            "depth_device": resolved_depth or self.depth_device,
            "depth_exists": bool(self.depth_device) and (True if self.mock else (resolved_depth is not None)),
            "depth_active": dep_active,
            "depth_error": dep_err,
            "min_depth_m": self.min_depth_m,
            "max_depth_m": self.max_depth_m,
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

    def _ensure_depth_started(self) -> None:
        if not self.depth_device:
            return
        with self._depth_lock:
            self._depth_last_access = time.monotonic()
            if self._depth_thread is not None and self._depth_thread.is_alive():
                return
            self._depth_stop_evt.clear()
            self._depth_error = None
            self._depth_thread = threading.Thread(
                target=self._depth_loop, name=f"r1-depth-{self.name}", daemon=True
            )
            self._depth_thread.start()

    def close(self) -> None:
        self._stop_evt.set()
        self._depth_stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
            self._cond.notify_all()
        with self._depth_lock:
            dthread = self._depth_thread
            self._depth_thread = None
            self._depth_cond.notify_all()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        if dthread is not None and dthread.is_alive():
            dthread.join(timeout=1.5)

    def _has_fresh_frame_locked(self) -> bool:
        if self._frame is None:
            return False
        return (time.monotonic() - self._frame_t) <= self.stale_after_s

    def get_frame(self, timeout_s: float = 2.0) -> bytes | None:
        self._ensure_started()
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._last_access = time.monotonic()
            while not self._has_fresh_frame_locked() and not self._stop_evt.is_set():
                if self._last_error is not None and (
                    self._thread is None or not self._thread.is_alive()
                ):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=min(rem, 0.25))
            return self._frame if self._has_fresh_frame_locked() else None

    def get_latest_bgr(self, timeout_s: float = 0.25, *, copy: bool = True) -> np.ndarray | None:
        """Return the latest BGR image without re-decoding JPEG.

        Pass ``copy=False`` for read-only consumers (e.g. streaming encoders) to avoid
        allocating a fresh ~900 KB buffer on every tick; the capture loop replaces
        ``self._bgr`` with a new array each frame and never mutates it in place.
        """
        self._ensure_started()
        deadline = time.monotonic() + timeout_s
        with self._lock:
            self._last_access = time.monotonic()
            while not self._has_fresh_frame_locked() and not self._stop_evt.is_set():
                if self._last_error is not None and (
                    self._thread is None or not self._thread.is_alive()
                ):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=min(rem, 0.25))
            if self._bgr is None or not self._has_fresh_frame_locked():
                return None
            return self._bgr.copy() if copy else self._bgr

    def get_depth_m(self, timeout_s: float = 2.0) -> np.ndarray | None:
        """Return a copy of the latest float32 depth map in meters."""
        if not self.depth_device:
            return None
        self._ensure_depth_started()
        deadline = time.monotonic() + timeout_s
        with self._depth_lock:
            self._depth_last_access = time.monotonic()
            while self._depth_m is None and not self._depth_stop_evt.is_set():
                if self._depth_error is not None and (
                    self._depth_thread is None or not self._depth_thread.is_alive()
                ):
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._depth_cond.wait(timeout=rem)
            return None if self._depth_m is None else self._depth_m.copy()

    def get_depth_colormap_frame(
        self, timeout_s: float = 2.0, *, overlay_grid: bool = False
    ) -> bytes | None:
        depth_m = self.get_depth_m(timeout_s=timeout_s)
        if depth_m is None:
            return None
        if not overlay_grid:
            with self._depth_lock:
                if self._depth_jpg is not None:
                    return self._depth_jpg
        vis = colorize_depth(
            depth_m,
            min_m=self.min_depth_m,
            max_m=self.max_depth_m,
            overlay_grid=overlay_grid,
        )
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if ok else None

    def get_depth_summary(
        self,
        *,
        points: list[tuple[float, float]] | None = None,
        timeout_s: float = 2.0,
    ) -> dict[str, Any] | None:
        depth_m = self.get_depth_m(timeout_s=timeout_s)
        if depth_m is None:
            return None
        return sample_depth_summary(
            depth_m,
            min_m=self.min_depth_m,
            max_m=self.max_depth_m,
            points=points,
            intrinsics=self.intrinsics,
        )

    def mjpeg_generator(self) -> Iterator[bytes]:
        self._ensure_started()
        last_seq = -1
        while not self._stop_evt.is_set():
            with self._lock:
                self._last_access = time.monotonic()
                if self._frame_seq == last_seq:
                    self._cond.wait(timeout=1.0)
                if self._frame is None:
                    if self._last_error is not None and (
                        self._thread is None or not self._thread.is_alive()
                    ):
                        break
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

    def depth_mjpeg_generator(self) -> Iterator[bytes]:
        self._ensure_depth_started()
        last_seq = -1
        while not self._depth_stop_evt.is_set():
            with self._depth_lock:
                self._depth_last_access = time.monotonic()
                if self._depth_seq == last_seq:
                    self._depth_cond.wait(timeout=1.0)
                if self._depth_jpg is None:
                    if self._depth_error is not None and (
                        self._depth_thread is None or not self._depth_thread.is_alive()
                    ):
                        break
                    continue
                if self._depth_seq == last_seq:
                    continue
                frame = self._depth_jpg
                last_seq = self._depth_seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                + frame
                + b"\r\n"
            )

    def _encode_mock_frame(self, idx: int) -> tuple[np.ndarray, bytes]:
        if self.role == "scene":
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            img[:] = (36, 38, 42)
            # Simulated tabletop + cup + target block for scene camera preview
            cv2.rectangle(img, (40, 120), (600, 440), (52, 56, 62), -1)
            cv2.circle(img, (320, 220), 42, (235, 240, 245), -1)
            cv2.rectangle(img, (150, 280), (220, 350), (210, 145, 45), -1)
            cv2.putText(
                img,
                f"{self.label} (MOCK SCENE RGB-D)",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 220, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                time.strftime("%H:%M:%S") + f"  frame={idx}",
                (20, 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (180, 200, 220),
                1,
                cv2.LINE_AA,
            )
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            return img, (buf.tobytes() if ok else b"")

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

    def _synthesize_mock_depth_m(self, idx: int) -> np.ndarray:
        """Synthesize a realistic tilted tabletop + objects depth map (meters) for simulation."""
        h, w = self.height, self.width
        ys = np.linspace(1.25, 0.65, h, dtype=np.float32)[:, None]
        depth = np.repeat(ys, w, axis=1)
        # Simulated cup near center-top (closer to camera: ~0.78m)
        yy, xx = np.ogrid[:h, :w]
        cup_mask = (xx - int(w * 0.50)) ** 2 + (yy - int(h * 0.46)) ** 2 <= int(min(w, h) * 0.09) ** 2
        depth[cup_mask] = 0.78 + 0.005 * np.sin(idx * 0.1)
        # Simulated block at bottom-left (~0.68m)
        depth[int(h * 0.58) : int(h * 0.73), int(w * 0.23) : int(w * 0.34)] = 0.68
        return depth

    def _open_capture(self):
        """Open the RGB device; returns an opened cv2.VideoCapture, or None with the error recorded."""
        self._resolve_cache.pop(False, None)  # a re-plugged camera may come back on another node
        resolved: str | int | None = self._resolve_node(want_depth=False)
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        if resolved is None:
            _invalidate_macos_camera_cache()
            mac_idx = resolve_macos_camera(self.device)
            if mac_idx is not None:
                resolved, backend = mac_idx, cv2.CAP_AVFOUNDATION
        if resolved is None:
            with self._lock:
                self._last_error = f"Camera device not found: {self.device}"
                self._cond.notify_all()
            return None
        cap = cv2.VideoCapture(resolved, backend)
        if not cap.isOpened():
            cap.release()
            with self._lock:
                self._last_error = (
                    f"Could not open camera {resolved} (device may be busy by another process)"
                )
                self._cond.notify_all()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        period = 1.0 / max(1, self.fps)
        cap = None
        idx = 0
        fail_since: float | None = None
        try:
            if not self.mock:
                cap = self._open_capture()
                if cap is None:
                    return

            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                with self._lock:
                    if t0 - self._last_access > self.idle_timeout_s:
                        break

                if self.mock:
                    bgr, jpg = self._encode_mock_frame(idx)
                    idx += 1
                else:
                    ok, bgr = cap.read() if cap is not None else (False, None)
                    if not ok or bgr is None:
                        now = time.monotonic()
                        fail_since = now if fail_since is None else fail_since
                        if now - fail_since >= self.reopen_after_s:
                            # The stream stalled (USB glitch, host sleep, re-plug). Drop the frozen
                            # frame so nobody mistakes it for live video, then reopen the device.
                            if cap is not None:
                                cap.release()
                            with self._lock:
                                self._frame = None
                                self._bgr = None
                                self._cond.notify_all()
                            cap = self._open_capture()
                            if cap is None:
                                fail_since = time.monotonic()
                                time.sleep(1.0)
                            else:
                                fail_since = None
                                with self._lock:
                                    self._last_error = (
                                        f"Camera {self.device} stopped delivering frames; reopened"
                                    )
                        else:
                            time.sleep(0.05)
                        continue
                    fail_since = None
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
                    self._frame_t = time.monotonic()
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

    def _depth_loop(self) -> None:
        period = 1.0 / max(1, min(self.fps, 15))
        cap: V4L2DepthCapture | None = None
        idx = 0
        try:
            if not self.mock:
                resolved = self._resolve_node(want_depth=True)
                if not resolved:
                    with self._depth_lock:
                        self._depth_error = f"Depth camera device not found: {self.depth_device}"
                        self._depth_cond.notify_all()
                    return
                cap = V4L2DepthCapture(resolved, width=self.width, height=self.height)
                cap.open()

            while not self._depth_stop_evt.is_set():
                t0 = time.monotonic()
                with self._depth_lock:
                    if t0 - self._depth_last_access > self.idle_timeout_s:
                        break

                if self.mock:
                    depth_m = self._synthesize_mock_depth_m(idx)
                    idx += 1
                else:
                    assert cap is not None
                    raw_u16 = cap.read(timeout_s=0.5)
                    if raw_u16 is None:
                        continue
                    depth_m = raw_u16.astype(np.float32) * self.depth_scale_m

                vis = colorize_depth(
                    depth_m,
                    min_m=self.min_depth_m,
                    max_m=self.max_depth_m,
                    overlay_grid=False,
                )
                ok_enc, buf = cv2.imencode(
                    ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                )
                if not ok_enc:
                    continue

                with self._depth_lock:
                    self._depth_m = depth_m
                    self._depth_jpg = buf.tobytes()
                    self._depth_seq += 1
                    self._depth_error = None
                    self._depth_cond.notify_all()

                sleep_s = period - (time.monotonic() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except Exception as exc:  # pragma: no cover
            with self._depth_lock:
                self._depth_error = str(exc)
                self._depth_cond.notify_all()
        finally:
            if cap is not None:
                cap.close()
            with self._depth_lock:
                self._depth_thread = None


class CameraManager:
    """Manages wrist cameras attached to configured arms and external RGB-D scene cameras."""

    def __init__(self, config: SystemConfig, *, mock: bool = False) -> None:
        self.config = config
        self.mock = mock
        self.cameras: dict[str, CameraStream] = self._build(mock)

    def _build(self, mock: bool) -> dict[str, CameraStream]:
        cams: dict[str, CameraStream] = {}
        for name, arm in self.config.arms.items():
            if arm.camera:
                cams[name] = CameraStream(name, arm.camera, role="wrist", mock=mock)
        for name, sc in self.config.scene_cameras.items():
            cams[name] = self._build_scene_stream(sc, mock=mock)
        return cams

    @staticmethod
    def _build_scene_stream(sc: SceneCameraConfig, *, mock: bool) -> CameraStream:
        intr = (
            (sc.fx, sc.fy, sc.cx, sc.cy)
            if (sc.fx is not None and sc.fy is not None and sc.cx is not None and sc.cy is not None)
            else None
        )
        return CameraStream(
            sc.name,
            sc.device,
            role="scene",
            label=sc.label or sc.name,
            depth_device=sc.depth_device,
            depth_scale_m=sc.depth_scale_m,
            min_depth_m=sc.min_depth_m,
            max_depth_m=sc.max_depth_m,
            intrinsics=intr,
            mock=mock,
            width=sc.width,
            height=sc.height,
            fps=sc.fps,
        )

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
