"""A stalled camera must be reopened, and a frozen frame must never be served as live."""

from __future__ import annotations

import time

import numpy as np

from r1_control import camera


class _FakeCap:
    """First instance delivers a few frames then stalls; later instances follow `later_ok`."""

    instances = 0
    later_ok = True

    def __init__(self, *_args, **_kwargs) -> None:
        type(self).instances += 1
        self.index = type(self).instances
        self.reads = 0

    def isOpened(self) -> bool:  # noqa: N802 - mirrors the cv2 API
        return self.index == 1 or type(self).later_ok

    def set(self, *_args) -> bool:
        return True

    def read(self):
        self.reads += 1
        if self.index == 1 and self.reads > 3:
            time.sleep(0.01)
            return False, None
        return True, np.full((48, 64, 3), self.index, dtype=np.uint8)

    def release(self) -> None:
        pass


def _stream(monkeypatch, tmp_path, *, later_ok: bool) -> camera.CameraStream:
    _FakeCap.instances = 0
    _FakeCap.later_ok = later_ok
    monkeypatch.setattr(camera.cv2, "VideoCapture", _FakeCap)
    device = tmp_path / "video-test"
    device.write_bytes(b"")
    stream = camera.CameraStream("t", str(device), fps=100)
    stream.reopen_after_s = 0.2
    stream.stale_after_s = 0.3
    return stream


def test_stalled_camera_is_reopened(monkeypatch, tmp_path):
    stream = _stream(monkeypatch, tmp_path, later_ok=True)
    try:
        assert stream.get_frame(timeout_s=2.0) is not None
        deadline = time.monotonic() + 5.0
        while _FakeCap.instances < 2 and time.monotonic() < deadline:
            stream.get_frame(timeout_s=0.1)
        assert _FakeCap.instances >= 2
        bgr = stream.get_latest_bgr(timeout_s=2.0)
        assert bgr is not None and int(bgr[0, 0, 0]) >= 2  # frame comes from the reopened device
        info = stream.info()
        assert info["error"] is None and info["frame_age_s"] is not None
    finally:
        stream.close()


def test_frozen_frame_is_not_served(monkeypatch, tmp_path):
    stream = _stream(monkeypatch, tmp_path, later_ok=False)
    try:
        assert stream.get_frame(timeout_s=2.0) is not None
        time.sleep(0.8)  # > stale_after_s and > reopen_after_s; reopening keeps failing
        assert stream.get_frame(timeout_s=0.3) is None
        assert stream.get_latest_bgr(timeout_s=0.1) is None
        assert stream.info()["error"]
    finally:
        stream.close()
