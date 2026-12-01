"""Host-side Linux joystick (/dev/input/js0) reader for ThinkPad-attached gamepads.

Uses the standard Linux kernel joystick API (<linux/joystick.h>, 8-byte events),
requiring zero external dependencies and natively supporting Xbox 360 / SHANWAN
(0x045e:0x028e via kernel xpad driver), DualShock/DualSense, and Switch Pro pads.
"""

from __future__ import annotations

import fcntl
import os
import select
import struct
import sys
import threading
import time
from pathlib import Path

from .controller import ControlMode
from .manager import ArmManager

JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JSIOCGNAME_128 = 0x80806A13  # _IOC(_IOC_READ, 'j', 0x13, 128)

DEADZONE = 0.12


def apply_deadzone(value: float, dz: float = DEADZONE) -> float:
    mag = abs(value)
    if mag < dz:
        return 0.0
    scaled = (mag - dz) / (1.0 - dz)
    return (1.0 if value >= 0 else -1.0) * scaled * scaled


class HostGamepadService:
    """Background reader for Linux /dev/input/js0 that drives a bound ArmController."""

    def __init__(self, manager: ArmManager, device: str = "/dev/input/js0") -> None:
        self.manager = manager
        self.device = device
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._connected = False
        self._name = ""
        self._bound_arm: str | None = None
        self._require_deadman = True
        self._axes: dict[int, float] = {}
        self._buttons: dict[int, bool] = {}
        self._output_twist = [0.0] * 6
        self._was_moving = False

    def start(self) -> None:
        if not sys.platform.startswith("linux"):
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._run, name="r1-host-gamepad", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def configure(
        self,
        *,
        arm: str | None = None,
        unbind: bool = False,
        require_deadman: bool | None = None,
    ) -> dict:
        with self._lock:
            if unbind:
                self._zero_bound_locked()
                self._bound_arm = None
            elif arm is not None:
                if arm not in self.manager.arms:
                    raise KeyError(f"Unknown arm '{arm}'")
                if self._bound_arm != arm:
                    self._zero_bound_locked()
                self._bound_arm = arm
            if require_deadman is not None:
                self._require_deadman = bool(require_deadman)
            return self.state_dict()

    def _zero_bound_locked(self) -> None:
        if self._was_moving and self._bound_arm and self._bound_arm in self.manager.arms:
            ctrl = self.manager.arms[self._bound_arm]
            if ctrl.is_connected and ctrl.mode == ControlMode.CARTESIAN:
                ctrl.set_cartesian_velocity([0.0] * 6)
        self._was_moving = False
        self._output_twist = [0.0] * 6

    def state_dict(self) -> dict:
        with self._lock:
            # Linux xpad mapping for Xbox 360 / SHANWAN:
            # axes: 0=LX, 1=LY, 2=LT(-1..1), 3=RX, 4=RY, 5=RT(-1..1)
            lx = self._axes.get(0, 0.0)
            ly = self._axes.get(1, 0.0)
            lt = max(0.0, min(1.0, (self._axes.get(2, -1.0) + 1.0) * 0.5))
            rx = self._axes.get(3, 0.0)
            ry = self._axes.get(4, 0.0)
            rt = max(0.0, min(1.0, (self._axes.get(5, -1.0) + 1.0) * 0.5))
            return {
                "supported": sys.platform.startswith("linux"),
                "device": self.device,
                "connected": self._connected,
                "id": self._name,
                "bound_arm": self._bound_arm,
                "require_deadman": self._require_deadman,
                "lx": round(lx, 3),
                "ly": round(ly, 3),
                "rx": round(rx, 3),
                "ry": round(ry, 3),
                "lt": round(lt, 3),
                "rt": round(rt, 3),
                "lb": bool(self._buttons.get(4, False)),
                "rb": bool(self._buttons.get(5, False)),
                "active_buttons": sorted(idx for idx, v in self._buttons.items() if v),
                "raw_axes": [round(self._axes.get(i, 0.0), 2) for i in range(6)],
                "output_twist": [round(v, 3) for v in self._output_twist],
            }

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            if not Path(self.device).exists():
                time.sleep(0.5)
                continue

            fd = -1
            try:
                fd = os.open(self.device, os.O_RDONLY | os.O_NONBLOCK)
                buf = bytearray(128)
                try:
                    fcntl.ioctl(fd, JSIOCGNAME_128, buf)
                    name = buf.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                except OSError:
                    name = Path(self.device).name

                with self._lock:
                    self._connected = True
                    self._name = name
                    self._axes.clear()
                    self._buttons.clear()

                last_tick = time.monotonic()
                while not self._stop_evt.is_set():
                    ready, _, _ = select.select([fd], [], [], 0.02)
                    if ready:
                        while True:
                            try:
                                raw = os.read(fd, 8)
                            except BlockingIOError:
                                break
                            if len(raw) < 8:
                                raise OSError("Joystick disconnected")
                            _ts, value, ev_type, number = struct.unpack("<IhBB", raw)
                            is_init = bool(ev_type & JS_EVENT_INIT)
                            base_type = ev_type & ~JS_EVENT_INIT
                            if base_type == JS_EVENT_BUTTON:
                                pressed = bool(value)
                                prev = self._buttons.get(number, False)
                                with self._lock:
                                    self._buttons[number] = pressed
                                if not is_init and pressed and not prev:
                                    self._on_button_press(number)
                            elif base_type == JS_EVENT_AXIS:
                                norm = max(-1.0, min(1.0, value / 32767.0))
                                with self._lock:
                                    self._axes[number] = norm

                    now = time.monotonic()
                    if now - last_tick >= 0.033:
                        last_tick = now
                        self._dispatch_continuous()
            except OSError:
                time.sleep(0.5)
            finally:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                with self._lock:
                    self._zero_bound_locked()
                    self._connected = False
                    self._name = ""
                    self._axes.clear()
                    self._buttons.clear()

    def _on_button_press(self, btn: int) -> None:
        # B (1) or Start (7) -> global E-STOP
        if btn in (1, 7):
            with self._lock:
                self._was_moving = False
                self._output_twist = [0.0] * 6
            self.manager.estop_all("Host Gamepad E-STOP")
            return

        with self._lock:
            arm_name = self._bound_arm
        if not arm_name or arm_name not in self.manager.arms:
            return
        ctrl = self.manager.arms[arm_name]
        if not ctrl.is_connected:
            return
        # A (0) -> Open gripper, X (2) -> Close gripper
        if btn == 0:
            try:
                ctrl.set_gripper_opening(1.0)
            except Exception:
                pass
        elif btn == 2:
            try:
                ctrl.set_gripper_opening(0.0)
            except Exception:
                pass

    def _dispatch_continuous(self) -> None:
        with self._lock:
            arm_name = self._bound_arm
            require_deadman = self._require_deadman
            lx = apply_deadzone(self._axes.get(0, 0.0))
            ly = apply_deadzone(self._axes.get(1, 0.0))
            lt = max(0.0, min(1.0, (self._axes.get(2, -1.0) + 1.0) * 0.5))
            rx = apply_deadzone(self._axes.get(3, 0.0))
            ry = apply_deadzone(self._axes.get(4, 0.0))
            rt = max(0.0, min(1.0, (self._axes.get(5, -1.0) + 1.0) * 0.5))
            lb = bool(self._buttons.get(4, False))
            rb = bool(self._buttons.get(5, False))

        enabled = (not require_deadman) or lb
        v_lin = 0.18
        v_ang = 0.75
        twist = (
            [
                -ly * v_lin,
                -lx * v_lin,
                0.0 if rb else -ry * v_lin,
                rx * v_ang if rb else 0.0,
                -ry * v_ang if rb else 0.0,
                0.0 if rb else -rx * v_ang,
            ]
            if enabled
            else [0.0] * 6
        )

        with self._lock:
            self._output_twist = twist

        if not arm_name or arm_name not in self.manager.arms:
            return
        ctrl = self.manager.arms[arm_name]
        if not ctrl.is_connected:
            return

        # Analog triggers LT / RT control gripper opening incrementally
        if lt > 0.15 or rt > 0.15:
            delta = (lt - rt) * 0.04
            if abs(delta) > 0.004:
                st = ctrl.state_dict()
                g = st.get("gripper")
                if g and g.get("detected"):
                    base = g.get("goal_opening", g.get("opening", 0.5))
                    ctrl.set_gripper_opening(max(0.0, min(1.0, base + delta)))

        if ctrl.mode == ControlMode.CARTESIAN:
            moving = any(abs(v) > 1e-4 for v in twist)
            if moving:
                ctrl.set_cartesian_velocity(twist)
                with self._lock:
                    self._was_moving = True
            elif self._was_moving:
                ctrl.set_cartesian_velocity([0.0] * 6)
                with self._lock:
                    self._was_moving = False
