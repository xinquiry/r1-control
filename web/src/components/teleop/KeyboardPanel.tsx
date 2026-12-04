import { ShieldAlert } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ArmState } from "../../api/types";

interface Props {
  arm: ArmState;
  send: (payload: Record<string, unknown>) => void;
  onEstop: () => void;
  onTuning: (body: {
    speed_scale?: number;
    gravity_comp?: boolean;
    gravity_scale?: number;
    base_yaw_deg?: number;
    operator_yaw_deg?: number;
  }) => void;
}

const TRACKED_CODES = new Set([
  "KeyW",
  "KeyS",
  "KeyA",
  "KeyD",
  "KeyQ",
  "KeyE",
  "KeyI",
  "KeyK",
  "KeyJ",
  "KeyL",
  "KeyU",
  "KeyO",
  "ShiftLeft",
  "ShiftRight",
  "BracketLeft",
  "BracketRight",
]);

function KeyCap({ label, active }: { label: string; active: boolean }) {
  return (
    <kbd
      className={`inline-flex items-center justify-center min-w-[34px] h-8 px-2 rounded-lg text-xs font-mono font-semibold border transition ${
        active
          ? "bg-sky-500 border-sky-400 text-white dark:text-slate-950 shadow-[0_0_14px_rgba(56,189,248,0.55)] scale-95"
          : "bg-white dark:bg-slate-800/90 border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 shadow-xs"
      }`}
    >
      {label}
    </kbd>
  );
}

export function KeyboardPanel({ arm, send, onEstop, onTuning }: Props) {
  const { t } = useTranslation();
  const [pressed, setPressed] = useState<Set<string>>(new Set());
  const pressedRef = useRef<Set<string>>(new Set());
  const armRef = useRef<ArmState>(arm);
  const wasMovingRef = useRef(false);
  const wasGripSteppingRef = useRef(false);

  armRef.current = arm;

  useEffect(() => {
    if (arm.mode !== "cartesian") {
      pressedRef.current.clear();
      wasMovingRef.current = false;
      setPressed(new Set());
    }
  }, [arm.mode]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;

      if (e.code === "Space") {
        e.preventDefault();
        pressedRef.current.clear();
        wasMovingRef.current = false;
        setPressed(new Set());
        onEstop();
        return;
      }

      if (e.code === "KeyG" && !e.repeat) {
        const cur = armRef.current;
        if (cur.connected && cur.gripper?.detected) {
          e.preventDefault();
          const next = cur.gripper.opening > 0.5 ? 0.0 : 1.0;
          send({ type: "gripper", arm: cur.name, opening: next });
        }
        return;
      }

      if (TRACKED_CODES.has(e.code)) {
        e.preventDefault();
        if (!pressedRef.current.has(e.code)) {
          pressedRef.current.add(e.code);
          setPressed(new Set(pressedRef.current));
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (pressedRef.current.delete(e.code)) {
        setPressed(new Set(pressedRef.current));
      }
    };

    const clearAll = () => {
      if (pressedRef.current.size > 0) {
        pressedRef.current.clear();
        setPressed(new Set());
      }
      const cur = armRef.current;
      if (wasMovingRef.current && cur.connected && cur.mode === "cartesian") {
        send({ type: "twist", arm: cur.name, twist: [0, 0, 0, 0, 0, 0] });
        wasMovingRef.current = false;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", clearAll);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", clearAll);
    };
  }, [onEstop, send]);

  useEffect(() => {
    const id = window.setInterval(() => {
      const cur = armRef.current;
      const keys = pressedRef.current;
      if (!cur.connected) return;

      if (cur.gripper?.detected && (keys.has("BracketLeft") || keys.has("BracketRight"))) {
        const delta = keys.has("BracketRight") ? 0.015 : -0.015;
        const curOpen = cur.gripper.opening;
        const curGoal = cur.gripper.goal_opening ?? curOpen;
        const base = Math.max(curOpen - 0.06, Math.min(curOpen + 0.06, curGoal));
        const next = Math.max(0, Math.min(1, base + delta));
        send({ type: "gripper", arm: cur.name, opening: next });
        wasGripSteppingRef.current = true;
      } else if (wasGripSteppingRef.current) {
        if (cur.gripper?.detected && !cur.gripper.grasping) {
          send({ type: "gripper", arm: cur.name, opening: cur.gripper.opening });
        }
        wasGripSteppingRef.current = false;
      }

      if (cur.mode !== "cartesian") {
        wasMovingRef.current = false;
        return;
      }

      const precision = keys.has("ShiftLeft") || keys.has("ShiftRight") ? 0.35 : 1.0;
      const vLin = 0.16 * precision;
      const vAng = 0.65 * precision;

      const twist = [
        (keys.has("KeyW") ? vLin : 0) - (keys.has("KeyS") ? vLin : 0),
        (keys.has("KeyA") ? vLin : 0) - (keys.has("KeyD") ? vLin : 0),
        (keys.has("KeyQ") ? vLin : 0) - (keys.has("KeyE") ? vLin : 0),
        (keys.has("KeyO") ? vAng : 0) - (keys.has("KeyU") ? vAng : 0),
        (keys.has("KeyI") ? vAng : 0) - (keys.has("KeyK") ? vAng : 0),
        (keys.has("KeyJ") ? vAng : 0) - (keys.has("KeyL") ? vAng : 0),
      ];
      const moving = twist.some((v) => Math.abs(v) > 1e-4);

      if (moving) {
        send({ type: "twist", arm: cur.name, twist });
        wasMovingRef.current = true;
      } else if (wasMovingRef.current) {
        send({ type: "twist", arm: cur.name, twist: [0, 0, 0, 0, 0, 0] });
        wasMovingRef.current = false;
      }
    }, 33);

    return () => window.clearInterval(id);
  }, [send]);

  const speedPresets = [
    { label: t("teleop.speedSlow"), val: 0.25 },
    { label: t("teleop.speedNormal"), val: 0.5 },
    { label: t("teleop.speedFast"), val: 0.85 },
  ];
  const yawPresets = [0, 90, 180, -90];

  return (
    <div className="space-y-3.5">
      {arm.mode !== "cartesian" && (
        <div className="flex items-center gap-2 text-xs px-3 py-2 rounded-lg bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-200">
          <ShieldAlert className="w-4 h-4 shrink-0 text-amber-500" />
          <span>{t("teleop.needCartesian")}</span>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800/80 p-3 space-y-2.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {t("teleop.translation")}
          </div>
          <div className="flex flex-col items-center gap-1.5">
            <div className="flex gap-1.5">
              <KeyCap label="Q" active={pressed.has("KeyQ")} />
              <KeyCap label="W" active={pressed.has("KeyW")} />
              <KeyCap label="E" active={pressed.has("KeyE")} />
            </div>
            <div className="flex gap-1.5">
              <KeyCap label="A" active={pressed.has("KeyA")} />
              <KeyCap label="S" active={pressed.has("KeyS")} />
              <KeyCap label="D" active={pressed.has("KeyD")} />
            </div>
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 text-center space-x-1.5">
            <span>W/S {t("teleop.forwardBack")}</span>
            <span>·</span>
            <span>A/D {t("teleop.leftRight")}</span>
            <span>·</span>
            <span>Q/E {t("teleop.upDown")}</span>
          </div>
        </div>

        <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800/80 p-3 space-y-2.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500 dark:text-slate-400">
            {t("teleop.rotation")}
          </div>
          <div className="flex flex-col items-center gap-1.5">
            <div className="flex gap-1.5">
              <KeyCap label="U" active={pressed.has("KeyU")} />
              <KeyCap label="I" active={pressed.has("KeyI")} />
              <KeyCap label="O" active={pressed.has("KeyO")} />
            </div>
            <div className="flex gap-1.5">
              <KeyCap label="J" active={pressed.has("KeyJ")} />
              <KeyCap label="K" active={pressed.has("KeyK")} />
              <KeyCap label="L" active={pressed.has("KeyL")} />
            </div>
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 text-center space-x-1.5">
            <span>I/K {t("teleop.pitch")}</span>
            <span>·</span>
            <span>J/L {t("teleop.yaw")}</span>
            <span>·</span>
            <span>U/O {t("teleop.roll")}</span>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <KeyCap label="Shift" active={pressed.has("ShiftLeft") || pressed.has("ShiftRight")} />
          {t("teleop.precision")}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <KeyCap label="G" active={false} />
          {t("teleop.gripperToggle")}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <KeyCap label="[" active={pressed.has("BracketLeft")} />
          <KeyCap label="]" active={pressed.has("BracketRight")} />
          {t("teleop.gripperStep")}
        </span>
      </div>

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

        <div className="flex flex-wrap items-center justify-between gap-2">
          <label className="inline-flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={arm.gravity_comp}
              onChange={(e) => onTuning({ gravity_comp: e.target.checked })}
              className="accent-sky-500"
            />
            <span>{t("teleop.gravityComp")}</span>
          </label>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500 dark:text-slate-400">
            <span>{t("teleop.gravityScale")}</span>
            <input
              type="range"
              min={0}
              max={120}
              step={10}
              value={Math.round((arm.gravity_scale ?? 1) * 100)}
              onChange={(e) => onTuning({ gravity_scale: Number(e.target.value) / 100 })}
              className="w-24 accent-sky-500"
            />
            <span>{Math.round((arm.gravity_scale ?? 1) * 100)}%</span>
          </div>
        </div>
      </div>
    </div>
  );
}
