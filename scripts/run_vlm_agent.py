#!/usr/bin/env python3
"""CLI launcher for the Route 2 VLM Tool-Calling Agent (bridged to running `r1 serve`).

Triggers ``/api/vlm/start`` on ``r1 serve`` so the Web Studio UI simultaneously displays
live 3D arm pose, wrist/scene cameras, thinking steps, and the hardware E-STOP button.

Example:
    python scripts/run_vlm_agent.py \
        --arm arm4 \
        --prompt "请观察视野，轻柔抓取前方杯子里的胶头滴管并抬起 10 cm。" \
        --reasoning-effort low \
        --max-steps 25
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

from r1_control.vlm_agent import DEFAULT_VLM_BASE_URL, DEFAULT_VLM_MODEL, DEFAULT_VLM_PROMPT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Route 2 VLM Agent via r1 serve")
    parser.add_argument("--server-url", default="http://127.0.0.1:8090", help="r1 serve base URL")
    parser.add_argument("--arm", default="arm4", help="Target arm name (default: arm4)")
    parser.add_argument("--prompt", default=DEFAULT_VLM_PROMPT, help="Task instruction for VLM")
    parser.add_argument("--base-url", default=None, help=f"OpenAI /v1 base URL (default: {DEFAULT_VLM_BASE_URL})")
    parser.add_argument("--model", default=None, help=f"Model ID (default: {DEFAULT_VLM_MODEL})")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "high", "xhigh", "none"],
        default="low",
        help="Qwen4 reasoning_effort (default: low)",
    )
    parser.add_argument("--max-steps", type=int, default=25, help="Max LLM turns (default: 25)")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Max images kept in context (0 = auto up to 16 for max Prefix Cache hit)",
    )
    parser.add_argument(
        "--initial-view",
        choices=["wrist", "multi_view"],
        default="wrist",
        help="Initial observation view (default: wrist)",
    )
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--no-record", action="store_true", help="Disable auto LeRobot video recording")
    parser.add_argument("--check-only", action="store_true", help="Check VLM /v1/models health and exit")
    args = parser.parse_args(argv)

    with httpx.Client(base_url=args.server_url.rstrip("/"), timeout=30.0) as client:
        if args.check_only:
            r = client.post(
                "/api/vlm/health",
                json={"base_url": args.base_url, "model": args.model},
            )
            r.raise_for_status()
            info = r.json()
            print(f"OK ({info['rtt_ms']} ms) · models={info['models']} · url={info['base_url']}")
            return 0

        payload = {
            "arm": args.arm,
            "prompt": args.prompt,
            "base_url": args.base_url,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "max_steps": args.max_steps,
            "max_images_in_context": args.max_images,
            "initial_view": args.initial_view,
            "temperature": args.temperature,
            "record_video": not args.no_record,
        }
        r = client.post("/api/vlm/start", json=payload)
        if r.status_code >= 400:
            print(f"Failed to start VLM Agent ({r.status_code}): {r.text}", file=sys.stderr)
            return 1
        st = r.json()
        print(
            f"[VLM Route 2] Started on {st['arm']} · model={st['model']} "
            f"· effort={st['reasoning_effort']} · max_steps={st['max_steps']}"
        )

        printed_keys: set[tuple[int, str]] = set()
        try:
            while True:
                time.sleep(0.4)
                st = client.get("/api/vlm/status").json()
                for ev in st.get("events", []):
                    key = (int(ev.get("step", -1)), str(ev.get("kind", "")))
                    if key in printed_keys:
                        continue
                    printed_keys.add(key)
                    if ev["kind"] == "init":
                        print(f"  [init  {ev['elapsed_s']:5.1f}s] {ev['summary']}")
                    elif ev["kind"] == "tool":
                        print(
                            f"  [step {ev['step']:2d} · {ev['llm_ms']:6.0f}ms · "
                            f"in={ev['prompt_tokens']} out={ev['completion_tokens']}]"
                        )
                        if ev.get("reasoning"):
                            print(f"    think: {ev['reasoning']}")
                        for line in ev.get("tools", []):
                            print(f"    call : {line}")
                    elif ev["kind"] == "final":
                        print(
                            f"  [DONE {ev['step']:2d} · {ev['llm_ms']:6.0f}ms · {ev['elapsed_s']:.1f}s]\n"
                            f"    {ev.get('content', '')}"
                        )
                if not st.get("active"):
                    break
        except KeyboardInterrupt:
            print("\n[Ctrl-C] Stopping VLM Agent cleanly into HOLD...")
            client.post("/api/vlm/stop")
            return 130

        if st.get("error"):
            print(f"\n[ERROR] {st['error']}", file=sys.stderr)
            return 1
        print(
            f"\n[Summary] steps={st['step']} · tool_calls={st['tool_calls_count']} · "
            f"tokens={st['total_prompt_tokens']}/{st['total_completion_tokens']} · "
            f"trace={st.get('trace_path')}"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
