"""Multi-arm registry & lifecycle manager with safe runtime sim/hardware switching."""

from __future__ import annotations

import threading

from .bus import is_native_available
from .config import SystemConfig, load_config
from .controller import ArmController


class ArmManager:
    """Manages multiple R1-7A + Dex1 ArmController instances."""

    def __init__(self, config: SystemConfig | None = None, *, mock: bool = False) -> None:
        self.config = config or load_config()
        self._lock = threading.RLock()
        self.mock = bool(mock)
        self.arms: dict[str, ArmController] = self._build_arms(self.mock)

    def _build_arms(self, mock: bool) -> dict[str, ArmController]:
        return {
            name: ArmController(arm_cfg, mock=mock) for name, arm_cfg in self.config.arms.items()
        }

    @property
    def native_available(self) -> bool:
        return is_native_available()

    def set_mock(self, mock: bool) -> dict[str, dict]:
        """Safely switch between Simulation (mock=True) and Real Hardware (mock=False).

        Always stops and disconnects every arm first; never auto-enables FOC.
        """
        target = bool(mock)
        if not target and not self.native_available:
            raise RuntimeError(
                "Real hardware mode requires compiled r1_control._native (Linux ThinkPad only)."
            )
        with self._lock:
            if target == self.mock:
                return self.list_states()
            self.estop_all("Switching simulation/hardware backend")
            self.close_all()
            self.mock = target
            self.arms = self._build_arms(target)
            return self.list_states()

    def get(self, name: str) -> ArmController:
        with self._lock:
            if name not in self.arms:
                raise KeyError(f"Unknown arm '{name}'. Available: {sorted(self.arms)}")
            return self.arms[name]

    def list_states(self) -> dict[str, dict]:
        with self._lock:
            return {name: ctrl.state_dict() for name, ctrl in self.arms.items()}

    def estop_all(self, reason: str = "Global emergency stop") -> dict[str, dict]:
        with self._lock:
            for ctrl in self.arms.values():
                if ctrl.is_connected:
                    ctrl.estop(reason)
            return self.list_states()

    def close_all(self) -> None:
        with self._lock:
            for ctrl in self.arms.values():
                if ctrl.is_connected:
                    ctrl.disconnect()
