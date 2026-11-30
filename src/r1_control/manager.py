"""Multi-arm registry & lifecycle manager."""

from __future__ import annotations

from .config import SystemConfig, load_config
from .controller import ArmController


class ArmManager:
    """Manages multiple R1-7A + Dex1 ArmController instances."""

    def __init__(self, config: SystemConfig | None = None, *, mock: bool = False) -> None:
        self.config = config or load_config()
        self.mock = mock
        self.arms: dict[str, ArmController] = {
            name: ArmController(arm_cfg, mock=mock)
            for name, arm_cfg in self.config.arms.items()
        }

    def get(self, name: str) -> ArmController:
        if name not in self.arms:
            raise KeyError(f"Unknown arm '{name}'. Available: {sorted(self.arms)}")
        return self.arms[name]

    def list_states(self) -> dict[str, dict]:
        return {name: ctrl.state_dict() for name, ctrl in self.arms.items()}

    def estop_all(self, reason: str = "Global emergency stop") -> dict[str, dict]:
        for ctrl in self.arms.values():
            if ctrl.is_connected:
                ctrl.estop(reason)
        return self.list_states()

    def close_all(self) -> None:
        for ctrl in self.arms.values():
            if ctrl.is_connected:
                ctrl.disconnect()
