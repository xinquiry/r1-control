"""macOS host-compat helpers (FTDI port and camera name resolution)."""

from __future__ import annotations

import sys

import pytest

from r1_control import camera, config

BY_ID = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBNVS3Y-if00-port0"


def test_serial_port_unchanged_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert config.resolve_serial_port(BY_ID) == BY_ID


def test_serial_port_maps_ftdi_by_id_on_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(config.glob, "glob", lambda pattern: [])
    assert config.resolve_serial_port(BY_ID) == "/dev/cu.usbserial-FTBNVS3Y"


def test_serial_port_non_ftdi_passthrough(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert config.resolve_serial_port("/dev/does-not-exist") == "/dev/does-not-exist"


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("/dev/v4l/by-id/usb-JR0002_JR0002_JR0002-video-index0", 1),
        ("JR0002", 1),
        ("auto:Orbbec_Gemini_335", 2),
        ("/dev/v4l/by-id/usb-JR0003_JR0003_JR0003-video-index0", None),
        ("auto:no_such_camera", None),
        (None, None),
    ],
)
def test_macos_camera_index(monkeypatch, device, expected):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        camera, "_macos_camera_names", lambda: ("JR0001", "JR0002", "Orbbec Gemini 335")
    )
    assert camera.resolve_macos_camera(device) == expected


def test_macos_camera_lookup_is_noop_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert camera.resolve_macos_camera("JR0002") is None


def test_camera_stream_info_reports_macos_camera_exists(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        camera, "_macos_camera_names", lambda: ("JR0001", "JR0002", "Orbbec Gemini 335")
    )
    stream = camera.CameraStream(
        "arm4", "/dev/v4l/by-id/usb-JR0002_JR0002_JR0002-video-index0", mock=False
    )
    info = stream.info()
    assert stream.exists is True
    assert info["exists"] is True
    assert info["device"] == "avfoundation:1"
