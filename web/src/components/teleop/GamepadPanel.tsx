import { Link2, ShieldAlert, ShieldCheck, Unlink } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { postApi } from "../../api/client";
import type { ArmState, HostGamepadState } from "../../api/types";

interface Props {
  arm: ArmState;
  hostGamepad: HostGamepadState | null;
  send: (payload: Record<string, unknown>) => void;
  onEstop: () => void;
  onTuning: (body: {
    speed_scale?: number;
    gravity_comp?: boolean;
    gravity_scale?: number;
    base_yaw_deg?: number;
    operator_yaw_deg?: number;
  }) => void;
  onNotify: (msg: string) => void;
}

interface PadSnapshot {
  source: "host" | "browser";
  id: string;
  mapping: string;
  lx: number;
  ly: number;
  rx: number;
  ry: number;
  lt: number;
  rt: number;
  lb: boolean;
  rb: boolean;
  activeButtons: number[];
  rawAxes: number[];
  outputTwist: number[];
}

const DEADZONE = 0.12;

function applyDeadzone(val: number, dz = DEADZONE): number {
  const abs = Math.abs(val);
  if (abs < dz) return 0;
  const scaled = (abs - dz) / (1 - dz);
  return Math.sign(val) * scaled * scaled;
}

function StickViz({
  label,
  x,
  y,
  active,
  hint,
}: {
  label: string;
  x: number;
  y: number;
  active: boolean;
  hint: string;
}) {
  return (
    <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800/80 p-3 flex flex-col items-center gap-2">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
        {label}
      </div>
      <div
        className={`relative w-20 h-20 rounded-full border transition ${
          active
            ? "border-sky-500 bg-sky-500/10"
            : "border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900/80"
        }`}
      >
        <div className="absolute left-1/2 top-2 bottom-2 w-px bg-slate-200 dark:bg-slate-800 -translate-x-1/2" />
        <div className="absolute top-1/2 left-2 right-2 h-px bg-slate-200 dark:bg-slate-800 -translate-y-1/2" />
        <div
          className={`absolute w-3.5 h-3.5 rounded-full -translate-x-1/2 -translate-y-1/2 transition-transform duration-75 ${
            active ? "bg-sky-500 shadow-[0_0_12px_rgba(56,189,248,0.8)]" : "bg-slate-400"
          }`}
          style={{
            left: `${50 + x * 38}%`,
            top: `${50 + y * 38}%`,
          }}
        />
      </div>
      <div className="text-[11px] text-slate-500 dark:text-slate-400 text-center">{hint}</div>
    </div>
  );
}

export function GamepadPanel({ arm, hostGamepad, send, onEstop, onTuning, onNotify }: Props) {
  const { t } = useTranslation();
  const [browserPad, setBrowserPad] = useState<PadSnapshot | null>(null);
  const [requireDeadman, setRequireDeadman] = useState(true);
  const armRef = useRef(arm);
  const hostConnectedRef = useRef(Boolean(hostGamepad?.connected));
  const deadmanRef = useRef(requireDeadman);
  const wasMovingRef = useRef(false);
  const wasTriggeringRef = useRef(false);
  const prevBtnRef = useRef<Record<number, boolean>>({});

  armRef.current = arm;
  hostConnectedRef.current = Boolean(hostGamepad?.connected);
  deadmanRef.current = requireDeadman;

  useEffect(() => {
    if (arm.mode !== "cartesian") {
      wasMovingRef.current = false;
    }
  }, [arm.mode]);

  useEffect(() => {
    let rafId = 0;
    let lastSendMs = 0;

    const tick = (nowMs: number) => {
      if (hostConnectedRef.current) {
        setBrowserPad(null);
        rafId = window.requestAnimationFrame(tick);
        return;
      }

      const pads = navigator.getGamepads ? navigator.getGamepads() : [];
      const gp = Array.from(pads).find((p): p is Gamepad => Boolean(p && p.connected)) || null;

      if (!gp) {
        setBrowserPad(null);
        const cur = armRef.current;
        if (wasMovingRef.current && cur.connected && cur.mode === "cartesian") {
          send({ type: "twist", arm: cur.name, twist: [0, 0, 0, 0, 0, 0] });
          wasMovingRef.current = false;
        }
        rafId = window.requestAnimationFrame(tick);
        return;
      }

      const axes = gp.axes || [];
      const btns = gp.buttons || [];
      const isPressed = (idx: number) => Boolean(btns[idx]?.pressed || (btns[idx]?.value ?? 0) > 0.5);
      const btnVal = (idx: number) => Number(btns[idx]?.value ?? 0);

      const lxRaw = axes[0] ?? 0;
      const lyRaw = axes[1] ?? 0;
      const rxRaw = axes[2] ?? 0;
      const isRawDinput = gp.mapping !== "standard" && axes.length >= 6;
      const ryRaw = isRawDinput ? (axes[5] ?? 0) : (axes[3] ?? 0);

      const lx = applyDeadzone(lxRaw);
      const ly = applyDeadzone(lyRaw);
      const rx = applyDeadzone(rxRaw);
      const ry = applyDeadzone(ryRaw);

      const lb = isPressed(4);
      const rb = isPressed(5);
      const lt = btnVal(6);
      const rt = btnVal(7);
      const btnA = isPressed(0);
      const btnB = isPressed(1);
      const btnX = isPressed(2);
      const btnY = isPressed(3);
      const btnSelect = isPressed(8);
      const btnStart = isPressed(9);

      const rising = (idx: number, pressed: boolean) => {
        const prev = Boolean(prevBtnRef.current[idx]);
        prevBtnRef.current[idx] = pressed;
        return pressed && !prev;
      };

      const estopPressed = rising(1, btnB) || rising(9, btnStart);
      const openPressed = rising(0, btnA);
      const closePressed = rising(2, btnX);
      const recTogglePressed = rising(3, btnY);
      const recDiscardPressed = rising(8, btnSelect);

      const cur = armRef.current;
      if (estopPressed) {
        wasMovingRef.current = false;
        onEstop();
      } else if (recTogglePressed && cur.connected) {
        postApi("/api/recordings/toggle", { arm: cur.name, discard: false }).catch(() => {});
      } else if (recDiscardPressed && cur.connected) {
        postApi("/api/recordings/toggle", { arm: cur.name, discard: true }).catch(() => {});
      } else if (cur.connected && cur.gripper?.detected) {
        if (openPressed) {
          send({ type: "gripper", arm: cur.name, opening: 1.0 });
        } else if (closePressed) {
          send({ type: "gripper", arm: cur.name, opening: 0.0 });
        }
      }

      const enabled = !deadmanRef.current || lb;
      const vLin = 0.18;
      const vAng = 0.75;

      const twist = enabled
        ? [
            -ly * vLin,
            -lx * vLin,
            rb ? 0 : -ry * vLin,
            rb ? rx * vAng : 0,
            rb ? -ry * vAng : 0,
            rb ? 0 : -rx * vAng,
          ]
        : [0, 0, 0, 0, 0, 0];

      if (nowMs - lastSendMs >= 33) {
        lastSendMs = nowMs;

        if (cur.connected && cur.gripper?.detected && (lt > 0.15 || rt > 0.15)) {
          const delta = (lt - rt) * 0.015;
          if (Math.abs(delta) > 0.002) {
            const curOpen = cur.gripper.opening;
            const curGoal = cur.gripper.goal_opening ?? curOpen;
            const base = Math.max(curOpen - 0.06, Math.min(curOpen + 0.06, curGoal));
            const next = Math.max(0, Math.min(1, base + delta));
            send({ type: "gripper", arm: cur.name, opening: next });
            wasTriggeringRef.current = true;
          }
        } else if (wasTriggeringRef.current) {
          if (cur.connected && cur.gripper?.detected && !cur.gripper.grasping) {
            send({ type: "gripper", arm: cur.name, opening: cur.gripper.opening });
          }
          wasTriggeringRef.current = false;
        }

        if (cur.connected && cur.mode === "cartesian") {
          const moving = twist.some((v) => Math.abs(v) > 1e-4);
          if (moving) {
            send({ type: "twist", arm: cur.name, twist });
            wasMovingRef.current = true;
          } else if (wasMovingRef.current) {
            send({ type: "twist", arm: cur.name, twist: [0, 0, 0, 0, 0, 0] });
            wasMovingRef.current = false;
          }
        }
      }

      const activeButtons: number[] = [];
      btns.forEach((b, idx) => {
        if (b.pressed || b.value > 0.5) activeButtons.push(idx);
      });

      setBrowserPad({
        source: "browser",
        id: gp.id,
        mapping: gp.mapping || "raw",
        lx: lxRaw,
        ly: lyRaw,
        rx: rxRaw,
        ry: ryRaw,
        lt,
        rt,
        lb,
        rb,
        activeButtons,
        rawAxes: Array.from(axes).map((a) => Number(a.toFixed(2))),
        outputTwist: twist.map((v) => Number(v.toFixed(3))),
      });

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [onEstop, send]);

  const activePad: PadSnapshot | null = hostGamepad?.connected
    ? {
        source: "host",
        id: hostGamepad.id || hostGamepad.device,
        mapping: "linux-xpad",
        lx: hostGamepad.lx,
        ly: hostGamepad.ly,
        rx: hostGamepad.rx,
        ry: hostGamepad.ry,
        lt: hostGamepad.lt,
        rt: hostGamepad.rt,
        lb: hostGamepad.lb,
        rb: hostGamepad.rb,
        activeButtons: hostGamepad.active_buttons,
        rawAxes: hostGamepad.raw_axes,
        outputTwist: hostGamepad.output_twist,
      }
    : browserPad;

  const isHostBoundHere = Boolean(hostGamepad?.connected && hostGamepad.bound_arm === arm.name);
  const deadmanEnabled =
    activePad?.source === "host" ? Boolean(hostGamepad?.require_deadman) : requireDeadman;
  const motionArmed = Boolean(activePad && (!deadmanEnabled || activePad.lb));

  const toggleHostBind = async () => {
    try {
      await postApi("/api/gamepad/bind", isHostBoundHere ? { unbind: true } : { arm: arm.name });
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const toggleDeadman = async (checked: boolean) => {
    if (activePad?.source === "host") {
      try {
        await postApi("/api/gamepad/bind", { require_deadman: checked });
      } catch (err) {
        onNotify(err instanceof Error ? err.message : String(err));
      }
    } else {
      setRequireDeadman(checked);
    }
  };

  const speedPresets = [
    { label: t("teleop.speedSlow"), val: 0.25 },
    { label: t("teleop.speedNormal"), val: 0.5 },
    { label: t("teleop.speedFast"), val: 0.85 },
  ];
  const yawPresets = [0, 90, 180, -90];

  return (
    <div className="space-y-3.5">
      <div className="flex items-center justify-between gap-2 text-xs">
        {activePad ? (
          <span className="text-[11px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-700 dark:text-emerald-300 truncate max-w-[260px]">
            {activePad.id}
          </span>
        ) : (
          <span className="text-[11px] text-amber-600 dark:text-amber-300">
            {t("teleop.gamepadWaiting")}
          </span>
        )}
        {activePad && (
          <span className="text-[11px] px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-sky-600 dark:text-sky-300 border border-slate-200 dark:border-slate-700">
            {activePad.source === "host"
              ? t("teleop.gamepadHostSource")
              : t("teleop.gamepadBrowserSource")}
          </span>
        )}
      </div>

      {!activePad ? (
        <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950/60 p-4 text-xs text-slate-500 dark:text-slate-400 space-y-1.5">
          <p className="text-slate-800 dark:text-slate-200 font-medium">{t("teleop.gamepadWakeHint")}</p>
          <p>{t("teleop.gamepadMacHint")}</p>
        </div>
      ) : (
        <>
          {activePad.source === "host" && (
            <div className="flex justify-end">
              <button
                onClick={toggleHostBind}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold transition ${
                  isHostBoundHere
                    ? "bg-amber-50 dark:bg-amber-500/20 border border-amber-300 dark:border-amber-500/40 text-amber-700 dark:text-amber-200"
                    : "bg-sky-600 hover:bg-sky-500 text-white"
                }`}
              >
                {isHostBoundHere ? <Unlink className="w-3.5 h-3.5" /> : <Link2 className="w-3.5 h-3.5" />}
                <span>{isHostBoundHere ? t("teleop.hostBindDisable") : t("teleop.hostBindEnable")}</span>
              </button>
            </div>
          )}

          {arm.mode !== "cartesian" && (
            <div className="flex items-center gap-2 text-xs px-3 py-2 rounded-lg bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-200">
              <ShieldAlert className="w-4 h-4 shrink-0 text-amber-500" />
              <span>{t("teleop.needCartesianGamepad")}</span>
            </div>
          )}

          <div className="flex items-center justify-between gap-2 text-xs">
            <div
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border font-medium ${
                motionArmed
                  ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-700 dark:text-emerald-300"
                  : "bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400"
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>{motionArmed ? t("teleop.deadmanActive") : t("teleop.deadmanHoldLB")}</span>
            </div>

            <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-400 cursor-pointer">
              <input
                type="checkbox"
                checked={deadmanEnabled}
                onChange={(e) => toggleDeadman(e.target.checked)}
                className="accent-sky-500"
              />
              <span>{t("teleop.requireDeadman")}</span>
            </label>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <StickViz
              label={t("teleop.leftStick")}
              x={activePad.lx}
              y={activePad.ly}
              active={
                motionArmed &&
                (Math.abs(activePad.lx) > DEADZONE || Math.abs(activePad.ly) > DEADZONE)
              }
              hint="X / Y"
            />
            <StickViz
              label={t("teleop.rightStick")}
              x={activePad.rx}
              y={activePad.ry}
              active={
                motionArmed &&
                (Math.abs(activePad.rx) > DEADZONE || Math.abs(activePad.ry) > DEADZONE)
              }
              hint={activePad.rb ? "RB: Pitch / Roll" : "Z / Yaw"}
            />
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800/80 px-3 py-2 space-y-1">
              <div className="flex justify-between text-[11px] text-slate-500 dark:text-slate-400">
                <span>LT ({t("gripper.open")})</span>
                <span className="font-mono">{Math.round(activePad.lt * 100)}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div className="h-full bg-sky-500" style={{ width: `${activePad.lt * 100}%` }} />
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800/80 px-3 py-2 space-y-1">
              <div className="flex justify-between text-[11px] text-slate-500 dark:text-slate-400">
                <span>RT ({t("gripper.close")})</span>
                <span className="font-mono">{Math.round(activePad.rt * 100)}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div className="h-full bg-cyan-500" style={{ width: `${activePad.rt * 100}%` }} />
              </div>
            </div>
          </div>

          <div className="text-[11px] text-slate-500 dark:text-slate-400 flex flex-wrap gap-x-3 gap-y-1">
            <span><strong>LB</strong>: {t("teleop.deadmanShort")}</span>
            <span><strong>RB</strong>: {t("teleop.rotShift")}</span>
            <span><strong>A / X</strong>: {t("gripper.open")} / {t("gripper.close")}</span>
            <span><strong>Y</strong>: {t("teleop.recordToggle")}</span>
            <span><strong>Select</strong>: {t("teleop.recordDiscard")}</span>
            <span><strong>B / Start</strong>: E-STOP</span>
          </div>

          <div className="rounded-lg bg-slate-100 dark:bg-slate-950/90 border border-slate-200 dark:border-slate-800/80 px-3 py-2 font-mono text-[11px] text-slate-600 dark:text-slate-400 space-y-0.5">
            <div>
              mapping={activePad.mapping} | buttons=[{activePad.activeButtons.join(",")}]
            </div>
            <div className="text-sky-600 dark:text-sky-300">
              twist=[{activePad.outputTwist.join(", ")}]
            </div>
          </div>
        </>
      )}

      <div className="pt-2.5 border-t border-slate-100 dark:border-slate-800 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-slate-500 dark:text-slate-400">{t("teleop.speed")}</span>
          <div className="flex gap-1.5">
            {speedPresets.map((p) => {
              const active = Math.abs(arm.speed_scale - p.val) < 0.08;
              return (
                <button
                  key={p.val}
                  onClick={() => onTuning({ speed_scale: p.val })}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                    active
                      ? "bg-sky-600 text-white"
                      : "bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                  }`}
                >
                  {p.label} ({Math.round(p.val * 100)}%)
                </button>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-slate-500 dark:text-slate-400">{t("teleop.baseYaw")}</span>
          <div className="flex gap-1.5">
            {yawPresets.map((deg) => (
              <button
                key={deg}
                onClick={() => onTuning({ base_yaw_deg: deg })}
                className={`px-2 py-1 rounded-md text-xs font-mono transition ${
                  Math.abs((arm.base_yaw_deg ?? 90) - deg) < 1
                    ? "bg-sky-600 text-white"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                {deg}°
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-slate-500 dark:text-slate-400">{t("teleop.operatorYaw")}</span>
          <div className="flex gap-1.5">
            {yawPresets.map((deg) => (
              <button
                key={deg}
                onClick={() => onTuning({ operator_yaw_deg: deg })}
                className={`px-2 py-1 rounded-md text-xs font-mono transition ${
                  Math.abs(arm.operator_yaw_deg - deg) < 1
                    ? "bg-sky-600 text-white"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                {deg}°
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
