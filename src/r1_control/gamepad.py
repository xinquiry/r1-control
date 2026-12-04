"""Host-side Linux joystick (/dev/input/js*) reader for ThinkPad-attached gamepads.

Uses the standard Linux kernel joystick API (<linux/joystick.h>, 8-byte events)
plus kernel semantic axis/button maps (JSIOCGAXMAP / JSIOCGBTNMAP), requiring
zero external dependencies while automatically:
- Skipping non-gamepad devices (e.g. virtual mice like `mouce-library-fake-mouse`)
- Supporting Xbox 360 / xpad (0x045e:0x028e), SHANWAN Android/HID (0x2563:0x0526),
  DualShock/DualSense, and Switch Pro controllers with identical logical controls.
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

JSIOCGAXES = 0x80016A11
JSIOCGBUTTONS = 0x80016A12
JSIOCGNAME_128 = 0x80806A13  # _IOC(_IOC_READ, 'j', 0x13, 128)
JSIOCGAXMAP = 0x80406A32  # _IOR('j', 0x32, __u8[ABS_CNT=64])
JSIOCGBTNMAP = 0x84006A34  # _IOR('j', 0x34, __u16[512])

# Standard <linux/input-event-codes.h> ABS_* axis codes
ABS_X = 0x00
ABS_Y = 0x01
ABS_Z = 0x02
ABS_RX = 0x03
ABS_RY = 0x04
ABS_RZ = 0x05
ABS_GAS = 0x09
ABS_BRAKE = 0x0A

# Standard <linux/input-event-codes.h> BTN_* button codes
BTN_A = 0x130  # BTN_SOUTH
BTN_B = 0x131  # BTN_EAST
BTN_X = 0x133  # BTN_NORTH
BTN_Y = 0x134  # BTN_WEST
BTN_TL = 0x136  # LB
BTN_TR = 0x137  # RB
BTN_SELECT = 0x13A  # Back / Select
BTN_START = 0x13B  # Start

IGNORED_NAME_TOKENS = (
    "mouse",
    "mouce",
    "keyboard",
    "touchpad",
    "trackpoint",
    "accel",
    "gyro",
    "lid",
    "power button",
    "video bus",
)

DEADZONE = 0.12


def apply_deadzone(value: float, dz: float = DEADZONE) -> float:
    mag = abs(value)
    if mag < dz:
        return 0.0
    scaled = (mag - dz) / (1.0 - dz)
    return (1.0 if value >= 0 else -1.0) * scaled * scaled


def _is_ignored_device_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in IGNORED_NAME_TOKENS)


def _read_js_metadata(fd: int, fallback_name: str) -> tuple[str, list[int], list[int]]:
    buf = bytearray(128)
    try:
        fcntl.ioctl(fd, JSIOCGNAME_128, buf)
        name = buf.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip() or fallback_name
    except OSError:
        name = fallback_name

    n_axes = 0
    n_btns = 0
    try:
        b = bytearray(1)
        fcntl.ioctl(fd, JSIOCGAXES, b)
        n_axes = b[0]
    except OSError:
        pass
    try:
        b = bytearray(1)
        fcntl.ioctl(fd, JSIOCGBUTTONS, b)
        n_btns = b[0]
    except OSError:
        pass

    axmap: list[int] = []
    if n_axes > 0:
        try:
            raw_ax = bytearray(64)
            fcntl.ioctl(fd, JSIOCGAXMAP, raw_ax)
            axmap = list(raw_ax[: min(n_axes, 64)])
        except OSError:
            axmap = []

    btnmap: list[int] = []
    if n_btns > 0:
        try:
            raw_btn = bytearray(1024)
            fcntl.ioctl(fd, JSIOCGBTNMAP, raw_btn)
            cnt = min(n_btns, 512)
            btnmap = list(struct.unpack("<" + "H" * cnt, raw_btn[: cnt * 2]))
        except OSError:
            btnmap = []

    return name, axmap, btnmap


def resolve_axis_indices(axmap: list[int]) -> dict[str, int | None]:
    """Map semantic gamepad axes (lx, ly, rx, ry, lt, rt) from kernel ABS_* map."""
    if not axmap:
        # Classic Linux xpad fallback
        return {"lx": 0, "ly": 1, "lt": 2, "rx": 3, "ry": 4, "rt": 5}

    code_to_idx = {code: idx for idx, code in enumerate(axmap)}
    lx = code_to_idx.get(ABS_X, 0)
    ly = code_to_idx.get(ABS_Y, 1)

    # Right stick: Xbox xpad uses ABS_RX/ABS_RY; HID/Android gamepads use ABS_Z/ABS_RZ.
    if ABS_RX in code_to_idx or ABS_RY in code_to_idx:
        rx = code_to_idx.get(ABS_RX)
        ry = code_to_idx.get(ABS_RY)
        lt = code_to_idx.get(ABS_BRAKE, code_to_idx.get(ABS_Z))
        rt = code_to_idx.get(ABS_GAS, code_to_idx.get(ABS_RZ))
    else:
        rx = code_to_idx.get(ABS_Z)
        ry = code_to_idx.get(ABS_RZ)
        lt = code_to_idx.get(ABS_BRAKE)
        rt = code_to_idx.get(ABS_GAS)

    return {"lx": lx, "ly": ly, "rx": rx, "ry": ry, "lt": lt, "rt": rt}


def resolve_button_indices(btnmap: list[int]) -> dict[str, int | None]:
    """Map semantic gamepad buttons (a, b, x, y, lb, rb, select, start) from kernel BTN_* map."""
    if not btnmap:
        # Classic Linux xpad fallback
        return {"a": 0, "b": 1, "x": 2, "y": 3, "lb": 4, "rb": 5, "select": 6, "start": 7}

    code_to_idx = {code: idx for idx, code in enumerate(btnmap)}
    return {
        "a": code_to_idx.get(BTN_A, 0),
        "b": code_to_idx.get(BTN_B, 1),
        "x": code_to_idx.get(BTN_X, 2),
        "y": code_to_idx.get(BTN_Y, 3),
        "lb": code_to_idx.get(BTN_TL, 4),
        "rb": code_to_idx.get(BTN_TR, 5),
        "select": code_to_idx.get(BTN_SELECT, 6),
        "start": code_to_idx.get(BTN_START, 7),
    }


def find_gamepad_device(preferred: str | None = None) -> str | None:
    """Auto-discover a real Linux /dev/input/js* gamepad, skipping virtual mice/sensors."""
    candidates: list[Path] = []
    if preferred:
        p = Path(preferred)
        if p.exists():
            candidates.append(p)
    dev_dir = Path("/dev/input")
    if dev_dir.is_dir():
        for p in sorted(dev_dir.glob("js*")):
            if p not in candidates:
                candidates.append(p)

    for path in candidates:
        fd = -1
        try:
            fd = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK)
            name, axmap, btnmap = _read_js_metadata(fd, path.name)
            if _is_ignored_device_name(name):
                continue
            if len(axmap) < 2 or len(btnmap) < 4:
                continue
            return str(path)
        except OSError:
            continue
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


class HostGamepadService:
    """Background reader for Linux /dev/input/js* that drives a bound ArmController."""

    def __init__(
        self,
        manager: ArmManager,
        device: str | None = None,
        *,
        recorder=None,
    ) -> None:
        self.manager = manager
        self.recorder = recorder
        self._preferred_device = device
        self.device = device or "/dev/input/js0"
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

        self._connected = False
        self._name = ""
        self._bound_arm: str | None = None
        self._require_deadman = True
        self._axes: dict[int, float] = {}
        self._buttons: dict[int, bool] = {}
        self._axis_map: dict[str, int | None] = resolve_axis_indices([])
        self._btn_map: dict[str, int | None] = resolve_button_indices([])
        self._output_twist = [0.0] * 6
        self._was_moving = False
        self._was_triggering = False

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

    def _read_logical_locked(self) -> tuple[float, float, float, float, float, float, bool, bool]:
        am = self._axis_map
        bm = self._btn_map
        lx = self._axes.get(am["lx"], 0.0) if am["lx"] is not None else 0.0
        ly = self._axes.get(am["ly"], 0.0) if am["ly"] is not None else 0.0
        rx = self._axes.get(am["rx"], 0.0) if am["rx"] is not None else 0.0
        ry = self._axes.get(am["ry"], 0.0) if am["ry"] is not None else 0.0
        lt_raw = self._axes.get(am["lt"], -1.0) if am["lt"] is not None else -1.0
        rt_raw = self._axes.get(am["rt"], -1.0) if am["rt"] is not None else -1.0
        lt = max(0.0, min(1.0, (lt_raw + 1.0) * 0.5))
        rt = max(0.0, min(1.0, (rt_raw + 1.0) * 0.5))
        lb = bool(self._buttons.get(bm["lb"], False)) if bm["lb"] is not None else False
        rb = bool(self._buttons.get(bm["rb"], False)) if bm["rb"] is not None else False
        return lx, ly, rx, ry, lt, rt, lb, rb

    def state_dict(self) -> dict:
        with self._lock:
            lx, ly, rx, ry, lt, rt, lb, rb = self._read_logical_locked()
            n_raw = max(6, (max(self._axes.keys()) + 1) if self._axes else 6)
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
                "lb": lb,
                "rb": rb,
                "active_buttons": sorted(idx for idx, v in self._buttons.items() if v),
                "raw_axes": [round(self._axes.get(i, 0.0), 2) for i in range(n_raw)],
                "output_twist": [round(v, 3) for v in self._output_twist],
            }

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            dev_path = find_gamepad_device(self._preferred_device)
            if dev_path is None:
                time.sleep(0.5)
                continue

            fd = -1
            try:
                fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
                name, axmap, btnmap = _read_js_metadata(fd, Path(dev_path).name)
                if _is_ignored_device_name(name):
                    time.sleep(0.5)
                    continue

                with self._lock:
                    self.device = dev_path
                    self._connected = True
                    self._name = name
                    self._axis_map = resolve_axis_indices(axmap)
                    self._btn_map = resolve_button_indices(btnmap)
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
        with self._lock:
            bm = dict(self._btn_map)
            arm_name = self._bound_arm

        # B or Start -> global E-STOP
        if btn in (bm.get("b"), bm.get("start")):
            with self._lock:
                self._was_moving = False
                self._output_twist = [0.0] * 6
            if self.recorder is not None:
                self.recorder.cancel_workflow()
            self.manager.estop_all("Host Gamepad E-STOP")
            return

        if not arm_name or arm_name not in self.manager.arms:
            return
        ctrl = self.manager.arms[arm_name]
        if not ctrl.is_connected:
            return
        # Y -> One-button home + start recording / stop & save + home
        if btn == bm.get("y") and self.recorder is not None:
            try:
                self.recorder.toggle_with_homing(arm_name)
            except Exception:
                pass
            return
        # Select/Back -> Discard active recording + home
        if btn == bm.get("select") and self.recorder is not None:
            try:
                self.recorder.discard_with_homing(arm_name)
            except Exception:
                pass
            return
        # A -> Open gripper, X -> Close gripper
        if btn == bm.get("a"):
            try:
                ctrl.set_gripper_opening(1.0)
            except Exception:
                pass
        elif btn == bm.get("x"):
            try:
                ctrl.set_gripper_opening(0.0)
            except Exception:
                pass

    def _dispatch_continuous(self) -> None:
        with self._lock:
            arm_name = self._bound_arm
            require_deadman = self._require_deadman
            lx_raw, ly_raw, rx_raw, ry_raw, lt, rt, lb, rb = self._read_logical_locked()
            lx = apply_deadzone(lx_raw)
            ly = apply_deadzone(ly_raw)
            rx = apply_deadzone(rx_raw)
            ry = apply_deadzone(ry_raw)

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

        # Analog triggers LT / RT control gripper opening smoothly at ~0.42 stroke/s
        # (matched to Dex1's physical 0.50 stroke/s speed and keyboard `[]` keys) with
        # immediate stop on release when not grasping an object.
        if lt > 0.15 or rt > 0.15:
            delta = (lt - rt) * 0.015
            if abs(delta) > 0.002:
                st = ctrl.state_dict()
                g = st.get("gripper")
                if g and g.get("detected"):
                    cur_open = float(g.get("opening", 0.5))
                    cur_goal = float(g.get("goal_opening", cur_open))
                    # Keep goal leashed within +/-0.06 of live opening so releasing stops on a dime.
                    base = max(cur_open - 0.06, min(cur_open + 0.06, cur_goal))
                    ctrl.set_gripper_opening(max(0.0, min(1.0, base + delta)))
                    with self._lock:
                        self._was_triggering = True
        elif self._was_triggering:
            st = ctrl.state_dict()
            g = st.get("gripper")
            if g and g.get("detected") and not g.get("grasping"):
                ctrl.set_gripper_opening(float(g.get("opening", 0.5)))
            with self._lock:
                self._was_triggering = False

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
