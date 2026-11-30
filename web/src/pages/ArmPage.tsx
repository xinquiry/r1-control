import { AlertTriangle, ArrowLeft, Plug, Power, ShieldOff } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import { postApi } from "../api/client";
import type { ArmState, CameraInfo, ControlMode } from "../api/types";
import { ArmView3D } from "../components/ArmView3D";
import { CameraView } from "../components/CameraView";
import { GripperCard } from "../components/GripperCard";
import { JointControlPanel } from "../components/JointControlPanel";
import { TelemetryBar } from "../components/TelemetryBar";
import { KeyboardPanel } from "../components/teleop/KeyboardPanel";

interface Props {
  arm: ArmState;
  camera: CameraInfo | undefined;
  send: (payload: Record<string, unknown>) => void;
  onBack: () => void;
  onEstop: () => void;
  onNotify: (msg: string) => void;
}

const MODES: Array<Exclude<ControlMode, "disconnected" | "fault">> = [
  "idle",
  "hold",
  "cartesian",
  "guide",
  "joint",
];

export function ArmPage({ arm, camera, send, onBack, onEstop, onNotify }: Props) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);

  const handleBack = async () => {
    if (arm.connected) {
      if (!window.confirm(t("arm.backConfirm", { name: arm.name.toUpperCase() }))) {
        return;
      }
      setBusy(true);
      try {
        await postApi(`/api/arms/${arm.name}/disconnect`);
      } catch (err) {
        onNotify(String(err));
      } finally {
        setBusy(false);
      }
    }
    onBack();
  };

  const toggleConnect = async () => {
    setBusy(true);
    try {
      if (arm.connected) {
        await postApi(`/api/arms/${arm.name}/disconnect`);
      } else {
        await postApi(`/api/arms/${arm.name}/connect`);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const switchMode = async (mode: Exclude<ControlMode, "disconnected" | "fault">) => {
    try {
      await postApi(`/api/arms/${arm.name}/mode`, { mode });
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const clearFaults = async () => {
    try {
      await postApi(`/api/arms/${arm.name}/clear-faults`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const updateTuning = async (body: {
    speed_scale?: number;
    gravity_comp?: boolean;
    gravity_scale?: number;
    operator_yaw_deg?: number;
  }) => {
    try {
      await postApi(`/api/arms/${arm.name}/tuning`, body);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const hintKey =
    arm.mode === "idle" ||
    arm.mode === "hold" ||
    arm.mode === "cartesian" ||
    arm.mode === "guide" ||
    arm.mode === "joint"
      ? `arm.modeHint.${arm.mode}`
      : null;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-5 space-y-5">
      {/* Workspace Action Bar */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={handleBack}
            disabled={busy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>{t("arm.back")}</span>
          </button>

          <div className="flex items-center gap-2">
            <h2 className="text-lg font-bold uppercase text-slate-100">{arm.name}</h2>
            <span
              className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${
                arm.side === "left"
                  ? "bg-indigo-500/15 border-indigo-500/30 text-indigo-300"
                  : "bg-cyan-500/15 border-cyan-500/30 text-cyan-300"
              }`}
            >
              {arm.side === "left" ? t("fleet.left") : t("fleet.right")}
            </span>
          </div>
        </div>

        {/* Mode Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {MODES.map((m) => {
            const active = arm.mode === m;
            return (
              <button
                key={m}
                disabled={!arm.connected}
                onClick={() => switchMode(m)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition disabled:opacity-35 ${
                  active
                    ? m === "idle"
                      ? "bg-slate-600 text-white"
                      : "bg-sky-500 text-slate-950 shadow-[0_0_12px_rgba(56,189,248,0.4)]"
                    : "bg-slate-800/90 text-slate-300 hover:bg-slate-700"
                }`}
              >
                {t(`arm.modes.${m}`)}
              </button>
            );
          })}
        </div>

        {/* Connect / Disconnect */}
        <button
          disabled={busy}
          onClick={toggleConnect}
          className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition ${
            arm.connected
              ? "bg-slate-800 hover:bg-slate-700 text-amber-300 border border-amber-500/30"
              : "bg-emerald-600 hover:bg-emerald-500 text-white"
          }`}
        >
          {arm.connected ? <Power className="w-3.5 h-3.5" /> : <Plug className="w-3.5 h-3.5" />}
          <span>{arm.connected ? t("arm.disconnect") : t("arm.connect")}</span>
        </button>
      </div>

      {/* Mode Hint or Fault Banner */}
      {arm.fault && (
        <div className="rounded-xl border border-red-500/50 bg-red-500/10 px-4 py-3 flex items-center justify-between gap-3 text-sm text-red-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-red-400 shrink-0" />
            <span>{arm.fault}</span>
          </div>
          {arm.connected && (
            <button
              onClick={clearFaults}
              className="inline-flex items-center gap-1 text-xs px-3 py-1 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-400/40 text-red-100"
            >
              <ShieldOff className="w-3.5 h-3.5" />
              {t("arm.clearFaults")}
            </button>
          )}
        </div>
      )}

      {arm.connected && hintKey && !arm.fault && (
        <div className="text-xs text-slate-400 px-1">{t(hintKey)}</div>
      )}

      {/* Main Two-Column Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 space-y-4">
          <CameraView armName={arm.name} camera={camera} />
          <ArmView3D tcp={arm.tcp} />
        </div>

        <div className="lg:col-span-6 space-y-4">
          <KeyboardPanel
            arm={arm}
            send={send}
            onEstop={onEstop}
            onTuning={updateTuning}
          />
          <GripperCard
            gripper={arm.gripper}
            connected={arm.connected}
            onSetOpening={(opening) => send({ type: "gripper", arm: arm.name, opening })}
            onStop={() => send({ type: "gripper", arm: arm.name, stop: true })}
          />
          {arm.mode === "joint" && <JointControlPanel arm={arm} send={send} />}
        </div>
      </div>

      <TelemetryBar arm={arm} />
    </div>
  );
}
