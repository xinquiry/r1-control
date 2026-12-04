"""Thread-safe JSON persistence for per-arm saved poses (last, park, and named bookmarks)."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SavedPose:
    name: str
    kind: str  # "last" | "park" | "custom"
    q_rad: list[float]
    tcp_xyz_m: list[float] | None = None
    gripper_opening: float | None = None
    updated_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "q_rad": [round(float(v), 5) for v in self.q_rad],
            "tcp_xyz_m": (
                [round(float(v), 4) for v in self.tcp_xyz_m] if self.tcp_xyz_m is not None else None
            ),
            "gripper_opening": (
                round(float(self.gripper_opening), 3) if self.gripper_opening is not None else None
            ),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SavedPose:
        q = [float(v) for v in data["q_rad"]]
        if len(q) != 7:
            raise ValueError("SavedPose requires 7 joint angles")
        tcp = data.get("tcp_xyz_m")
        grip = data.get("gripper_opening")
        return cls(
            name=str(data["name"]),
            kind=str(data.get("kind", "custom")),
            q_rad=q,
            tcp_xyz_m=[float(v) for v in tcp] if tcp is not None and len(tcp) == 3 else None,
            gripper_opening=float(grip) if grip is not None else None,
            updated_at=float(data.get("updated_at", 0.0)),
        )


class PoseStore:
    """Persists per-arm `last`, `park`, and named custom poses to a local JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, dict] = {}
        self._load_locked()

    def _load_locked(self) -> None:
        if not self.path.is_file():
            self._data = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._data = raw
        except Exception:
            self._data = {}

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _arm_bucket_locked(self, arm_name: str) -> dict:
        bucket = self._data.get(arm_name)
        if not isinstance(bucket, dict):
            bucket = {"last": None, "park": None, "saved": {}}
            self._data[arm_name] = bucket
        bucket.setdefault("last", None)
        bucket.setdefault("park", None)
        if not isinstance(bucket.get("saved"), dict):
            bucket["saved"] = {}
        return bucket

    def list_poses(self, arm_name: str) -> dict:
        with self._lock:
            bucket = self._arm_bucket_locked(arm_name)
            saved_list = sorted(
                bucket["saved"].values(),
                key=lambda item: float(item.get("updated_at", 0.0)),
                reverse=True,
            )
            return {
                "last": bucket["last"],
                "park": bucket["park"],
                "saved": saved_list,
            }

    def save_pose(
        self,
        arm_name: str,
        *,
        kind: str,
        q_rad: Sequence[float],
        name: str | None = None,
        tcp_xyz_m: Sequence[float] | None = None,
        gripper_opening: float | None = None,
    ) -> dict:
        if len(q_rad) != 7:
            raise ValueError("q_rad must have 7 values")
        if kind not in ("last", "park", "custom"):
            raise ValueError(f"Invalid pose kind '{kind}'")

        clean_name = (name or "").strip()
        if kind == "custom" and not clean_name:
            raise ValueError("Custom pose requires a non-empty name")
        if kind == "custom" and clean_name.lower() in ("last", "park", "home"):
            raise ValueError(f"Pose name '{clean_name}' is reserved")
        if kind != "custom":
            clean_name = kind

        pose = SavedPose(
            name=clean_name,
            kind=kind,
            q_rad=[float(v) for v in q_rad],
            tcp_xyz_m=[float(v) for v in tcp_xyz_m] if tcp_xyz_m is not None else None,
            gripper_opening=float(gripper_opening) if gripper_opening is not None else None,
            updated_at=time.time(),
        )
        payload = pose.to_dict()
        with self._lock:
            bucket = self._arm_bucket_locked(arm_name)
            if kind == "last":
                bucket["last"] = payload
            elif kind == "park":
                bucket["park"] = payload
            else:
                bucket["saved"][clean_name] = payload
            self._save_locked()
            return self.list_poses(arm_name)

    def get_pose(self, arm_name: str, target: str) -> SavedPose | None:
        with self._lock:
            bucket = self._arm_bucket_locked(arm_name)
            raw = None
            if target == "last":
                raw = bucket.get("last")
            elif target == "park":
                raw = bucket.get("park")
            else:
                raw = bucket["saved"].get(target)
            if not raw:
                return None
            return SavedPose.from_dict(raw)

    def delete_pose(self, arm_name: str, target: str) -> dict:
        with self._lock:
            bucket = self._arm_bucket_locked(arm_name)
            if target == "last":
                bucket["last"] = None
            elif target == "park":
                bucket["park"] = None
            else:
                if target not in bucket["saved"]:
                    raise KeyError(f"Saved pose '{target}' not found for {arm_name}")
                del bucket["saved"][target]
            self._save_locked()
            return self.list_poses(arm_name)
