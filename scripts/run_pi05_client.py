#!/usr/bin/env python3
"""Safe closed-loop Pi0.5 real-robot client for Unitree R1-7A + Dex1-1 via r1 serve.

Connects a running `r1 serve` instance (default http://127.0.0.1:8090) to a remote
Pi0.5 inference endpoint (HTTP JSON `/infer`), streaming synchronized dual-camera
snapshots (`scene` -> `base_0_rgb`, `arm4` -> `left_wrist_0_rgb`) + 8-D physical
joint/gripper state and executing returned absolute-joint action chunks safely.

Safety features:
  - `--dry-run` mode validates live cameras, arm state, and remote inference with zero motion
  - Optional smooth S-curve reset to `ready` (or `home`) before rollout starts
  - Configurable `speed_scale` and first-step jump guard (`--max-jump-rad`)
  - Instant abort on Ctrl-C (switches arm to HOLD) or any Web UI / Gamepad E-STOP
  - Optional `--async-prefetch` to hide ~485 ms network+GPU RTT for seamless motion

Usage:
  export INF_API_KEY="<your-api-key>"
  # 1) Zero-motion live camera + state dry run:
  .venv/bin/python scripts/run_pi05_client.py --dry-run
  # 2) Real-robot closed-loop rollout (resets to home/ready, executes 18 steps/chunk):
  .venv/bin/python scripts/run_pi05_client.py --reset-home --speed-scale 0.7 --exec-steps 18
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np

DEFAULT_POLICY_URL = "https://pbe8koaqohedchbphcecoopggcqkhgok.openapi-qb-nat2.sii.edu.cn"
DEFAULT_PROMPT = "Pick up the striped cup and place it on the white pad."


class Pi05RolloutClient:
    """Closed-loop client bridging ThinkPad `r1 serve` and a remote Pi0.5 `/infer` server."""

    def __init__(
        self,
        *,
        r1_url: str,
        policy_url: str,
        api_key: str,
        arm: str,
        scene_cam: str,
        prompt: str,
        fps: float,
        exec_steps: int,
        speed_scale: float,
        max_jump_rad: float,
        max_duration_s: float,
        async_prefetch: bool,
        save_log: Path | None,
    ) -> None:
        self.r1_url = r1_url.rstrip("/")
        self.policy_url = policy_url.rstrip("/")
        self.api_key = api_key
        self.arm = arm
        self.scene_cam = scene_cam
        self.prompt = prompt
        self.fps = float(fps)
        self.exec_steps = int(exec_steps)
        self.speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
        self.max_jump_rad = float(max_jump_rad)
        self.max_duration_s = float(max_duration_s)
        self.async_prefetch = bool(async_prefetch)
        self.save_log = save_log

        self._stop_requested = False
        self._r1 = httpx.Client(base_url=self.r1_url, timeout=15.0)
        self._policy = httpx.Client(
            base_url=self.policy_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )
        self._cam_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pi05-cam")
        self._infer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05-infer")
        self._log_fp = None
        if self.save_log is not None:
            self.save_log.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = self.save_log.open("a", encoding="utf-8")

    def close(self) -> None:
        self._cam_pool.shutdown(wait=False)
        self._infer_pool.shutdown(wait=False)
        self._r1.close()
        self._policy.close()
        if self._log_fp is not None:
            self._log_fp.close()
            self._log_fp = None

    def request_stop(self) -> None:
        self._stop_requested = True

    def _log(self, rec: dict[str, Any]) -> None:
        if self._log_fp is not None:
            self._log_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._log_fp.flush()

    # ---- Policy server helpers ----
    def check_policy_health(self) -> dict[str, Any]:
        t0 = time.monotonic()
        r = self._policy.get("/health")
        r.raise_for_status()
        info = r.json()
        ms = (time.monotonic() - t0) * 1000.0
        print(
            f"[policy] /health OK ({ms:.0f} ms) | ckpt={info.get('ckpt_name')} "
            f"horizon={info.get('action_horizon')} dim={info.get('active_action_dims', info.get('action_dim'))} "
            f"fps={info.get('fps')} norm={info.get('norm_mode')}"
        )
        return info

    def infer_chunk(
        self, scene_jpg: bytes, wrist_jpg: bytes, state: list[float]
    ) -> tuple[np.ndarray, float, float, dict[str, Any]]:
        payload = {
            "base_0_rgb": base64.b64encode(scene_jpg).decode("ascii"),
            "left_wrist_0_rgb": base64.b64encode(wrist_jpg).decode("ascii"),
            "state": [float(v) for v in state],
            "prompt": self.prompt,
        }
        t0 = time.monotonic()
        r = self._policy.post("/infer", json=payload)
        r.raise_for_status()
        rtt_ms = (time.monotonic() - t0) * 1000.0
        data = r.json()
        actions = np.asarray(data["actions"], dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 8:
            raise RuntimeError(f"Unexpected action chunk shape: {actions.shape}")
        if not np.isfinite(actions).all():
            raise RuntimeError("Policy returned NaN/Inf actions!")
        srv_ms = float(data.get("inference_ms", 0.0))
        return actions, rtt_ms, srv_ms, data

    # ---- r1 serve helpers ----
    def get_arm_state(self) -> dict[str, Any]:
        r = self._r1.get("/api/arms")
        r.raise_for_status()
        arms = r.json()["arms"]
        if self.arm not in arms:
            raise RuntimeError(f"Arm '{self.arm}' not found on {self.r1_url}")
        return arms[self.arm]

    @staticmethod
    def extract_state_vec(arm_state: dict[str, Any]) -> list[float]:
        joints = arm_state.get("joints") or []
        if len(joints) != 7:
            raise RuntimeError(f"Expected 7 joints from r1 serve, got {len(joints)}")
        q = [float(j["q_rad"]) for j in joints]
        grip_info = arm_state.get("gripper")
        grip = float(grip_info["opening"]) if grip_info and grip_info.get("opening") is not None else 1.0
        return q + [float(np.clip(grip, 0.0, 1.0))]

    def _fetch_snapshot(self, cam_name: str) -> bytes:
        r = self._r1.get(f"/api/cameras/{cam_name}/snapshot")
        r.raise_for_status()
        if len(r.content) < 1000:
            raise RuntimeError(f"Camera '{cam_name}' returned tiny/invalid JPEG ({len(r.content)} B)")
        return r.content

    def capture_observation(self) -> tuple[bytes, bytes, list[float], dict[str, Any]]:
        """Capture synchronized scene + wrist JPEG snapshots and 8-D physical arm state."""
        f_scene = self._cam_pool.submit(self._fetch_snapshot, self.scene_cam)
        f_wrist = self._cam_pool.submit(self._fetch_snapshot, self.arm)
        arm_state = self.get_arm_state()
        scene_jpg = f_scene.result(timeout=5.0)
        wrist_jpg = f_wrist.result(timeout=5.0)
        state_vec = self.extract_state_vec(arm_state)
        return scene_jpg, wrist_jpg, state_vec, arm_state

    def ensure_connected(self, auto_connect: bool) -> dict[str, Any]:
        st = self.get_arm_state()
        if st["connected"]:
            return st
        if not auto_connect:
            raise RuntimeError(
                f"Arm '{self.arm}' is disconnected. Connect it in Web UI first or pass --connect."
            )
        print(f"[r1] Connecting {self.arm}...")
        r = self._r1.post(f"/api/arms/{self.arm}/connect")
        r.raise_for_status()
        return r.json()

    def set_tuning(self) -> None:
        r = self._r1.post(f"/api/arms/{self.arm}/tuning", json={"speed_scale": self.speed_scale})
        r.raise_for_status()

    def reset_to_ready_or_home(self, timeout_s: float = 12.0) -> None:
        """Smoothly move to saved 'ready' pose (if any) or 'home' + open gripper (1.0)."""
        poses_res = self._r1.get(f"/api/arms/{self.arm}/poses")
        poses_res.raise_for_status()
        saved_names = {p["name"] for p in poses_res.json().get("saved", [])}

        if "ready" in saved_names:
            print(f"[r1] Moving {self.arm} to saved 'ready' pose...")
            r = self._r1.post(
                f"/api/arms/{self.arm}/poses/restore",
                json={"target": "ready", "restore_gripper": True},
            )
            r.raise_for_status()
        else:
            print(f"[r1] Moving {self.arm} to 'home' pose + gripper open (1.0)...")
            r = self._r1.post(f"/api/arms/{self.arm}/home")
            r.raise_for_status()
            self._r1.post(f"/api/arms/{self.arm}/gripper", json={"opening": 1.0}).raise_for_status()

        deadline = time.monotonic() + timeout_s
        time.sleep(0.1)
        while time.monotonic() < deadline:
            if self._stop_requested:
                raise RuntimeError("Aborted during reset")
            st = self.get_arm_state()
            if not st["connected"] or st["mode"] in ("fault", "settling", "idle", "disconnected"):
                raise RuntimeError(f"Reset aborted: mode={st['mode']} fault={st.get('fault')}")
            if not st.get("motion_active", False):
                break
            time.sleep(0.05)
        time.sleep(0.15)

    def ensure_joint_mode(self) -> None:
        st = self.get_arm_state()
        if st["mode"] != "joint":
            r = self._r1.post(f"/api/arms/{self.arm}/mode", json={"mode": "joint"})
            r.raise_for_status()

    def hold_arm(self) -> None:
        try:
            st = self.get_arm_state()
            if st["connected"] and st["mode"] in ("joint", "cartesian"):
                self._r1.post(f"/api/arms/{self.arm}/mode", json={"mode": "hold"})
        except Exception:
            pass

    def send_action_step(self, q_rad: np.ndarray, grip: float, last_grip: float | None) -> tuple[dict[str, Any], float]:
        r = self._r1.post(f"/api/arms/{self.arm}/joints", json={"q_rad": [float(v) for v in q_rad]})
        r.raise_for_status()
        arm_state = r.json()
        g_clamped = float(np.clip(grip, 0.0, 1.0))
        if last_grip is None or abs(g_clamped - last_grip) >= 0.012:
            gr = self._r1.post(f"/api/arms/{self.arm}/gripper", json={"opening": g_clamped})
            gr.raise_for_status()
            last_grip = g_clamped
        return arm_state, last_grip

    # ---- Execution modes ----
    def run_dry_run(self, iters: int = 3) -> None:
        print(f"\n=== DRY RUN ({iters} live inferences, ZERO robot motion) ===")
        st = self.get_arm_state()
        connected = bool(st["connected"])
        print(f"[r1] {self.arm}: connected={connected} mode={st['mode']}")

        for i in range(1, iters + 1):
            scene_jpg = self._fetch_snapshot(self.scene_cam)
            wrist_jpg = self._fetch_snapshot(self.arm)
            arm_state = self.get_arm_state()
            if arm_state["connected"] and len(arm_state.get("joints") or []) == 7:
                state_vec = self.extract_state_vec(arm_state)
                src = "live"
            else:
                # Fallback to home pose if arm is not powered on yet
                state_vec = [0.0, 0.02, 0.0, 0.02, 0.0, -0.45, 0.0, 1.0]
                src = "home-fallback (arm disconnected)"

            actions, rtt_ms, srv_ms, _ = self.infer_chunk(scene_jpg, wrist_jpg, state_vec)
            q_now = np.asarray(state_vec[:7], dtype=np.float64)
            dq0 = float(np.max(np.abs(actions[0, :7] - q_now)))
            dq_end = float(np.max(np.abs(actions[-1, :7] - q_now)))
            g_min, g_max = float(actions[:, 7].min()), float(actions[:, 7].max())
            print(
                f"  [dry #{i}] state={src} | scene={len(scene_jpg)//1024}KB wrist={len(wrist_jpg)//1024}KB | "
                f"rtt={rtt_ms:.0f}ms (srv={srv_ms:.0f}ms) | "
                f"max|pred0-q|={dq0:.3f}rad max|pred49-q|={dq_end:.3f}rad | "
                f"grip={actions[0,7]:.2f}->{actions[-1,7]:.2f} (min={g_min:.2f}, max={g_max:.2f})"
            )
            if i < iters:
                time.sleep(0.3)
        print("=== DRY RUN OK: cameras, state, and Pi0.5 server are ready! ===")

    def run_rollout(self, *, auto_connect: bool, reset_home: bool, record_eval: bool) -> None:
        self.ensure_connected(auto_connect=auto_connect)
        self.set_tuning()
        if reset_home:
            self.reset_to_ready_or_home()
        self.ensure_joint_mode()

        # Warm up both camera streams before starting rollout timer
        self._fetch_snapshot(self.scene_cam)
        self._fetch_snapshot(self.arm)

        recording_started = False
        if record_eval:
            try:
                rr = self._r1.post(
                    "/api/recordings/start",
                    json={"arm": self.arm, "task": f"pi05_eval: {self.prompt}", "record_video": True},
                )
                if rr.status_code == 200:
                    recording_started = True
                    print("[r1] Dual-camera rollout recording STARTED.")
            except Exception as exc:
                print(f"[warn] Could not start eval recording: {exc}")

        period = 1.0 / self.fps
        start_wall = time.monotonic()
        chunk_idx = 0
        total_steps = 0
        last_grip: float | None = None
        pending_future: Future | None = None
        pending_t0 = 0.0

        print(
            f"\n=== STARTING PI0.5 CLOSED-LOOP ROLLOUT ===\n"
            f"  arm={self.arm} fps={self.fps:.1f} exec_steps={self.exec_steps} "
            f"speed_scale={self.speed_scale} max_jump={self.max_jump_rad}rad "
            f"async_prefetch={self.async_prefetch} max_dur={self.max_duration_s:.0f}s\n"
            f"  prompt: {self.prompt}\n"
            f"  Press Ctrl-C (or Web UI / Gamepad E-STOP) at any time to stop safely.\n"
        )

        try:
            while not self._stop_requested:
                elapsed = time.monotonic() - start_wall
                if elapsed >= self.max_duration_s:
                    print(f"[done] Reached max duration ({self.max_duration_s:.0f}s).")
                    break

                # Obtain next action chunk (either from async prefetch or fresh synchronous call)
                start_offset = 0
                if pending_future is not None:
                    actions, rtt_ms, srv_ms, meta = pending_future.result(timeout=60.0)
                    pending_future = None
                    # Compensate for steps that elapsed while the prefetched chunk was in flight
                    age_s = time.monotonic() - pending_t0
                    start_offset = min(max(0, int(round(age_s * self.fps))), len(actions) - 5)
                    arm_state = self.get_arm_state()
                    state_vec = self.extract_state_vec(arm_state)
                else:
                    scene_jpg, wrist_jpg, state_vec, arm_state = self.capture_observation()
                    if not arm_state["connected"] or arm_state["mode"] != "joint":
                        print(f"[abort] Arm mode changed to '{arm_state['mode']}' (fault={arm_state.get('fault')}).")
                        break
                    actions, rtt_ms, srv_ms, meta = self.infer_chunk(scene_jpg, wrist_jpg, state_vec)

                chunk_idx += 1
                q_now = np.asarray(state_vec[:7], dtype=np.float64)
                first_act = actions[start_offset]
                jump_rad = float(np.max(np.abs(first_act[:7] - q_now)))
                if jump_rad > self.max_jump_rad:
                    print(
                        f"[SAFETY ABORT] Chunk #{chunk_idx} first-step jump {jump_rad:.3f} rad "
                        f"exceeds --max-jump-rad={self.max_jump_rad:.3f} rad!"
                    )
                    break

                end_idx = min(len(actions), start_offset + self.exec_steps)
                n_exec = end_idx - start_offset
                prefetch_trigger = start_offset + max(1, n_exec // 2)

                h50_gmin = float(actions[start_offset:, 7].min())
                print(
                    f"[chunk #{chunk_idx:02d} | t={time.monotonic()-start_wall:5.1f}s | "
                    f"rtt={rtt_ms:4.0f}ms (srv={srv_ms:4.0f}ms) | "
                    f"dq0={jump_rad:.3f}rad | grip={state_vec[7]:.2f}->{actions[end_idx-1,7]:.2f} "
                    f"(h50_min={h50_gmin:.2f}) | steps {start_offset}..{end_idx-1}/{len(actions)}]"
                )
                self._log(
                    {
                        "chunk": chunk_idx,
                        "t_s": round(time.monotonic() - start_wall, 3),
                        "rtt_ms": round(rtt_ms, 1),
                        "srv_ms": round(srv_ms, 1),
                        "start_offset": start_offset,
                        "end_idx": end_idx,
                        "jump_rad": round(jump_rad, 4),
                        "state": [round(v, 4) for v in state_vec],
                        "pred_first": [round(float(v), 4) for v in first_act],
                        "pred_last": [round(float(v), 4) for v in actions[end_idx - 1]],
                    }
                )

                aborted = False
                for step_i in range(start_offset, end_idx):
                    if self._stop_requested:
                        aborted = True
                        break
                    t_step = time.monotonic()

                    # Optional async prefetch midway through executing current chunk
                    if (
                        self.async_prefetch
                        and pending_future is None
                        and step_i == prefetch_trigger
                        and (time.monotonic() - start_wall) < (self.max_duration_s - 0.5)
                    ):
                        try:
                            sc_j, wr_j, st_v, _ = self.capture_observation()
                            pending_t0 = time.monotonic()
                            pending_future = self._infer_pool.submit(
                                self.infer_chunk, sc_j, wr_j, st_v
                            )
                        except Exception as exc:
                            print(f"[warn] Async prefetch skipped: {exc}")

                    act = actions[step_i]
                    arm_state, last_grip = self.send_action_step(act[:7], float(act[7]), last_grip)
                    total_steps += 1

                    if not arm_state["connected"] or arm_state["mode"] != "joint":
                        print(
                            f"[abort] Arm exited JOINT mode (mode={arm_state['mode']}, "
                            f"fault={arm_state.get('fault')})."
                        )
                        aborted = True
                        break

                    sleep_s = period - (time.monotonic() - t_step)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                if aborted:
                    break
        finally:
            if pending_future is not None:
                pending_future.cancel()
            self.hold_arm()
            if recording_started:
                try:
                    sr = self._r1.post("/api/recordings/stop", json={"discard": False})
                    if sr.status_code == 200 and sr.json().get("episode"):
                        ep = sr.json()["episode"]
                        print(
                            f"[r1] Eval recording saved: episode #{ep['episode_index']} "
                            f"({ep['duration_s']}s, {ep['length']} frames)"
                        )
                except Exception as exc:
                    print(f"[warn] Failed to stop eval recording: {exc}")
            print(
                f"=== ROLLOUT STOPPED (chunks={chunk_idx}, steps={total_steps}, "
                f"arm switched to HOLD) ==="
            )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--policy-url",
        default=os.environ.get("PI05_POLICY_URL", DEFAULT_POLICY_URL),
        help="Pi0.5 HTTP server base URL",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("INF_API_KEY", ""),
        help="Bearer API key (defaults to $INF_API_KEY)",
    )
    p.add_argument("--r1-url", default="http://127.0.0.1:8090", help="r1 serve base URL")
    p.add_argument("--arm", default="arm4", help="Target arm name on r1 serve (default: arm4)")
    p.add_argument("--scene-cam", default="scene", help="Scene camera name on r1 serve (default: scene)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Language prompt matching training")
    p.add_argument("--fps", type=float, default=30.0, help="Action playback frequency in Hz (default: 30)")
    p.add_argument(
        "-k",
        "--exec-steps",
        type=int,
        default=18,
        help="Steps to execute per 50-step chunk (recommended: 15-20, default: 18)",
    )
    p.add_argument(
        "--speed-scale",
        type=float,
        default=0.7,
        help="ArmController speed scale 0.1..1.0 (default: 0.7 for safe testing)",
    )
    p.add_argument(
        "--max-jump-rad",
        type=float,
        default=0.50,
        help="Safety abort if chunk start deviates > max-jump-rad from live joints (default: 0.50)",
    )
    p.add_argument(
        "--max-duration",
        type=float,
        default=60.0,
        help="Maximum rollout duration in seconds (default: 60)",
    )
    p.add_argument(
        "--connect",
        action="store_true",
        help="Auto-connect the arm if disconnected before starting",
    )
    p.add_argument(
        "--reset-home",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Smoothly move to 'ready'/'home' pose before rollout (default: True)",
    )
    p.add_argument(
        "--async-prefetch",
        action="store_true",
        help="Prefetch the next chunk midway through execution to eliminate inter-chunk pause",
    )
    p.add_argument(
        "--record",
        action="store_true",
        help="Record dual-camera rollout video via r1 serve while evaluating",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Capture live cameras + state and query /infer without moving the robot",
    )
    p.add_argument("--dry-run-iters", type=int, default=3, help="Number of dry-run inferences")
    p.add_argument("--save-log", type=Path, default=None, help="Optional JSONL rollout log path")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if not args.api_key:
        print("ERROR: Set INF_API_KEY environment variable or pass --api-key.", file=sys.stderr)
        return 2

    client = Pi05RolloutClient(
        r1_url=args.r1_url,
        policy_url=args.policy_url,
        api_key=args.api_key,
        arm=args.arm,
        scene_cam=args.scene_cam,
        prompt=args.prompt,
        fps=args.fps,
        exec_steps=args.exec_steps,
        speed_scale=args.speed_scale,
        max_jump_rad=args.max_jump_rad,
        max_duration_s=args.max_duration,
        async_prefetch=args.async_prefetch,
        save_log=args.save_log,
    )

    def _on_signal(_signum, _frame):
        print("\n[signal] Stop requested — halting rollout safely...")
        client.request_stop()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        client.check_policy_health()
        if args.dry_run:
            client.run_dry_run(iters=args.dry_run_iters)
        else:
            client.run_rollout(
                auto_connect=args.connect,
                reset_home=args.reset_home,
                record_eval=args.record,
            )
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
