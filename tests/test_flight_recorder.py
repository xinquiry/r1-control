"""Fault flight recorder: a fault must leave a CSV with the seconds around it."""

from __future__ import annotations

import csv
import time

from r1_control.config import load_config
from r1_control.controller import ArmController, ControlMode


def _wait_for_log(log_dir, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        files = sorted(log_dir.glob("*.csv"))
        if files and files[-1].stat().st_size > 0:
            time.sleep(0.1)  # let the writer finish
            return files
        time.sleep(0.05)
    return []


def test_hardware_fault_writes_flight_log(tmp_path):
    cfg = load_config().get_arm("arm4")
    ctrl = ArmController(cfg, mock=True)
    ctrl.fault_log_dir = tmp_path
    try:
        ctrl.connect()
        ctrl.set_mode("hold")
        time.sleep(0.6)

        bus = ctrl._bus
        healthy_snapshot = bus.snapshot

        def faulty_snapshot():
            snap = healthy_snapshot()
            snap.arm[2].error_code = 0x8  # transient undervoltage on J3
            return snap

        bus.snapshot = faulty_snapshot
        files = _wait_for_log(tmp_path)
        assert ctrl.mode == ControlMode.FAULT
        assert len(files) == 1 and files[0].name.startswith("arm4_")

        lines = files[0].read_text().splitlines()
        assert lines[0] == "# fault: J3 hardware error 0x8"
        assert lines[1].startswith("# arm: arm4")
        rows = list(csv.DictReader(lines[2:]))
        assert len(rows) > 30
        for column in ("t", "dt_ms", "mode", "J1_q", "J3_error_code", "J7_tau", "J4_max_temp", "J2_q_cmd"):
            assert column in rows[0]
        modes = [r["mode"] for r in rows]
        assert "hold" in modes and modes[-1] == "fault"  # before and after the fault
        assert rows[0]["J3_error_code"] == "0" and rows[-1]["J3_error_code"] == "8"
    finally:
        ctrl.disconnect(graceful=False)


def test_old_flight_logs_are_pruned(tmp_path):
    cfg = load_config().get_arm("arm4")
    ctrl = ArmController(cfg, mock=True)
    ctrl.fault_log_dir = tmp_path
    ctrl.fault_log_keep = 3
    for i in range(5):
        (tmp_path / f"arm4_20000101_00000{i}.csv").write_text("old\n")
    (tmp_path / "arm2_20000101_000000.csv").write_text("other arm\n")
    ctrl._write_flight_log([[0.0, 10.0, "fault"]], "test", 0)
    mine = sorted(p.name for p in tmp_path.glob("arm4_*.csv"))
    assert len(mine) == 3 and mine[0] == "arm4_20000101_000003.csv"
    assert (tmp_path / "arm2_20000101_000000.csv").exists()
