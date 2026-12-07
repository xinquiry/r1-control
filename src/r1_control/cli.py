"""CLI entry point (`r1`) for R1-7A multi-arm + Dex1 control."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import uvicorn

from .bus import is_native_available
from .camera import resolve_macos_camera, resolve_v4l2_device
from .config import load_config, repo_root
from .manager import ArmManager
from .server import create_app


def _cmd_devices(args) -> int:
    cfg = load_config(args.config)
    print(f"SDK dir: {cfg.sdk_dir} ({'OK' if cfg.sdk_dir.exists() else 'MISSING'})")
    for name, arm in cfg.arms.items():
        port_ok = Path(arm.port).exists()
        calib_ok = arm.calibration.exists()
        urdf_ok = arm.urdf.exists()
        cam_str = ""
        if arm.camera:
            cam_ok = Path(arm.camera).exists() or resolve_macos_camera(arm.camera) is not None
            cam_str = f" | camera={'OK' if cam_ok else 'MISSING'}({arm.camera})"
        print(
            f"  {name:5s} [{arm.side:5s}] enabled={str(arm.enabled):5s} "
            f"| port={'OK' if port_ok else 'MISSING'} "
            f"| calib={'OK' if calib_ok else 'MISSING'} "
            f"| urdf={'OK' if urdf_ok else 'MISSING'}{cam_str}"
        )
    if cfg.scene_cameras:
        print("Scene cameras:")
        for name, sc in cfg.scene_cameras.items():
            rgb_node = resolve_v4l2_device(sc.device, want_depth=False)
            if rgb_node is None and (mac_idx := resolve_macos_camera(sc.device)) is not None:
                rgb_node = f"avfoundation:{mac_idx}"
            dep_node = resolve_v4l2_device(sc.depth_device, want_depth=True) if sc.depth_device else None
            print(
                f"  {name:8s} ({sc.label or name}) "
                f"| rgb={'OK' if rgb_node else 'MISSING'}({rgb_node or sc.device}) "
                f"| depth={'OK' if dep_node else ('MISSING' if sc.depth_device else 'NONE')}({dep_node or sc.depth_device})"
            )
    return 0


def _cmd_status(args) -> int:
    cfg = load_config(args.config)
    mgr = ArmManager(cfg, mock=args.mock)
    targets = [args.arm] if args.arm else [n for n, a in cfg.arms.items() if a.enabled]
    results = {}
    try:
        for name in targets:
            ctrl = mgr.get(name)
            try:
                st = ctrl.connect(timeout_s=args.timeout)
                results[name] = st
            except Exception as exc:
                results[name] = {"error": str(exc)}
            finally:
                ctrl.disconnect()
    finally:
        mgr.close_all()

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return 0

    for name, st in results.items():
        if "error" in st:
            print(f"[{name}] ERROR: {st['error']}")
            continue
        q_deg = [j["q_deg"] for j in st["joints"]]
        temps = [j["temp_c"] for j in st["joints"]]
        volts = [j["voltage_v"] for j in st["joints"]]
        print(f"[{name}] ({st['side']}) mode={st['mode']} V={volts[0] if volts else 0:.1f}V")
        print("  J1..J7 (deg):", " ".join(f"{v:7.2f}" for v in q_deg))
        print("  Temp   (°C) :", " ".join(f"{v:7d}" for v in temps))
        if st["tcp"]:
            xyz = st["tcp"]["xyz_m"]
            rpy = st["tcp"]["rpy_deg"]
            print(
                f"  TCP XYZ (m) : ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}) | RPY (deg): ({rpy[0]:.1f}, {rpy[1]:.1f}, {rpy[2]:.1f})"
            )
        if st["gripper"]:
            g = st["gripper"]
            print(
                f"  Dex1 (ID7)  : detected={g['detected']} opening={g['opening'] * 100:.1f}% "
                f"q={g['q_rad']:.3f} rad temp={g['temp_c']}°C"
            )
    return 0


def _cmd_serve(args) -> int:
    cfg = load_config(args.config)
    start_mock = bool(args.mock or not is_native_available())
    if not args.mock and start_mock:
        print(
            "Native SDK not built on this host — starting in Simulation mode (switchable in UI on Linux)."
        )
    mgr = ArmManager(cfg, mock=start_mock)
    app = create_app(mgr, local_server_url=f"http://127.0.0.1:{args.port}")
    # Without a graceful-shutdown timeout uvicorn waits forever for open MJPEG/WebSocket
    # connections, so the lifespan shutdown (damped arm settle, serial port release) never
    # runs while a browser tab is open, and the next server cannot take the port lock.
    uvicorn.run(
        app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=3
    )
    return 0


def _cmd_build_native(args) -> int:
    script = repo_root() / "scripts" / "build_native.sh"
    cmd = [str(script)]
    if args.sdk_dir:
        cmd.append(args.sdk_dir)
    return subprocess.call(cmd)


def _cmd_mcp(args) -> int:
    from .mcp_server import create_mcp_server, export_tool_schemas

    if args.dump_schemas:
        bundle = export_tool_schemas(profile=args.profile, schema_format=args.schema_format)
        print(json.dumps(bundle, indent=2, ensure_ascii=False))
        return 0

    server = create_mcp_server(base_url=args.server_url, profile=args.profile)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=args.transport, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="r1", description="Unitree R1-7A + Dex1 control CLI")
    parser.add_argument("--config", type=str, default=None, help="Path to arms.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="Check configured serial ports, URDFs, and cameras")
    p_dev.set_defaults(func=_cmd_devices)

    p_st = sub.add_parser("status", help="Read live 7-axis + Dex1 status (mode=0 stop frames)")
    p_st.add_argument(
        "--arm", type=str, default=None, help="Specific arm name (default: all enabled)"
    )
    p_st.add_argument("--mock", action="store_true", help="Use in-memory mock bus")
    p_st.add_argument("--timeout", type=float, default=2.0, help="Feedback timeout seconds")
    p_st.add_argument("--json", action="store_true", help="Output raw JSON")
    p_st.set_defaults(func=_cmd_status)

    p_srv = sub.add_parser(
        "serve", help="Start local FastAPI + WebSocket keyboard/mouse control UI"
    )
    p_srv.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    p_srv.add_argument("--mock", action="store_true", help="Run with mock arms (no hardware)")
    p_srv.set_defaults(func=_cmd_serve)

    p_bld = sub.add_parser(
        "build-native", help="Compile pybind11 _native module against official SDK"
    )
    p_bld.add_argument("--sdk-dir", default=None, help="Override R1_SDK_DIR")
    p_bld.set_defaults(func=_cmd_build_native)

    p_mcp = sub.add_parser(
        "mcp", help="Run Model Context Protocol (MCP) server for VLM agents (bridged to r1 serve)"
    )
    p_mcp.add_argument(
        "--server-url",
        default="http://127.0.0.1:8090",
        help="Running r1 serve base URL (default: http://127.0.0.1:8090)",
    )
    p_mcp.add_argument(
        "--profile",
        choices=["route2", "route3"],
        default="route2",
        help="MCP tool profile: route2 (pure VLM, no VLA tools, default) or route3 (with System 1 VLA tools)",
    )
    p_mcp.add_argument(
        "--dump-schemas",
        action="store_true",
        help="Print exact JSON tool schemas and instructions for training/eval alignment, then exit",
    )
    p_mcp.add_argument(
        "--schema-format",
        choices=["mcp", "openai"],
        default="mcp",
        help="Output schema format for --dump-schemas (default: mcp)",
    )
    p_mcp.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    p_mcp.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP/SSE transport")
    p_mcp.add_argument("--port", type=int, default=8091, help="Bind port for HTTP/SSE transport")
    p_mcp.set_defaults(func=_cmd_mcp)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
