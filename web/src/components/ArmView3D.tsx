import { useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";
import type { TcpState } from "../api/types";

interface Props {
  tcp: TcpState | null;
}

const CHAIN = ["base_link", "Link1", "Link2", "Link3", "Link4", "Link5", "Link6", "Link7", "tcp"];

export function ArmView3D({ tcp }: Props) {
  const { t } = useTranslation();
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const orbitRef = useRef({ yaw: 0.85, pitch: 0.45, dragging: false, x: 0, y: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { yaw, pitch } = orbitRef.current;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    const project = (p: [number, number, number]): [number, number] => {
      const [x, y, z] = p;
      const rx = x * cy - y * sy;
      const ry = x * sy + y * cy;
      const rz = z - 0.16;
      const pz = ry * sp + rz * cp;
      const scale = 390;
      return [w * 0.5 + rx * scale, h * 0.65 - pz * scale];
    };

    // Subtle ground grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let g = -0.4; g <= 0.41; g += 0.1) {
      const a = project([g, -0.4, 0]);
      const b = project([g, 0.4, 0]);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();

      const c = project([-0.4, g, 0]);
      const d = project([0.4, g, 0]);
      ctx.beginPath();
      ctx.moveTo(c[0], c[1]);
      ctx.lineTo(d[0], d[1]);
      ctx.stroke();
    }

    // Base coordinate axes (R=X, G=Y, B=Z)
    const origin = project([0, 0, 0]);
    const axes: Array<[[number, number, number], string, string]> = [
      [[0.12, 0, 0], "#f87171", "X"],
      [[0, 0.12, 0], "#4ade80", "Y"],
      [[0, 0, 0.12], "#60a5fa", "Z"],
    ];
    axes.forEach(([vec, color, label]) => {
      const end = project(vec);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(end[0], end[1]);
      ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(label, end[0] + 4, end[1] + 4);
    });

    if (!tcp) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(t("arm.disconnected"), w / 2, h / 2);
      ctx.textAlign = "left";
      return;
    }

    const pts = CHAIN.filter((k) => tcp.links[k]).map((k) => project(tcp.links[k]));
    if (pts.length > 1) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 4.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.stroke();

      pts.forEach(([px, py], i) => {
        const isTip = i === pts.length - 1;
        ctx.fillStyle = isTip ? "#f59e0b" : "#e2e8f0";
        ctx.beginPath();
        ctx.arc(px, py, isTip ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    if (tcp.target_xyz_m) {
      const [tx, ty] = project(tcp.target_xyz_m);
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(tx, ty, 8, 0, Math.PI * 2);
      ctx.stroke();
    }
  });

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    orbitRef.current.dragging = true;
    orbitRef.current.x = e.clientX;
    orbitRef.current.y = e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!orbitRef.current.dragging) return;
    orbitRef.current.yaw += (e.clientX - orbitRef.current.x) * 0.01;
    orbitRef.current.pitch = Math.max(
      -1.2,
      Math.min(1.4, orbitRef.current.pitch + (e.clientY - orbitRef.current.y) * 0.01)
    );
    orbitRef.current.x = e.clientX;
    orbitRef.current.y = e.clientY;
  };

  const onPointerUp = () => {
    orbitRef.current.dragging = false;
  };

  return (
    <div className="relative rounded-xl border border-slate-800 bg-slate-950/90 overflow-hidden">
      <canvas
        ref={canvasRef}
        width={640}
        height={290}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        className="w-full h-[270px] block cursor-grab active:cursor-grabbing"
      />
      <div className="absolute top-2.5 left-3 text-[11px] text-slate-400 pointer-events-none">
        {t("view.kinematics3d")} · {t("view.orbitHint")}
      </div>
      {tcp && (
        <div className="absolute bottom-2 left-3 right-3 flex flex-wrap justify-between gap-2 text-[11px] font-mono bg-slate-900/80 backdrop-blur px-2.5 py-1 rounded-md border border-slate-800/80 text-slate-300">
          <span>
            XYZ: ({tcp.xyz_m[0].toFixed(3)}, {tcp.xyz_m[1].toFixed(3)}, {tcp.xyz_m[2].toFixed(3)}) m
          </span>
          <span>
            RPY: ({tcp.rpy_deg[0].toFixed(1)}°, {tcp.rpy_deg[1].toFixed(1)}°, {tcp.rpy_deg[2].toFixed(1)}°)
          </span>
        </div>
      )}
    </div>
  );
}
