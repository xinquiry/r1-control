import { AlertTriangle, CheckCircle2, Shield } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { GripperState } from "../api/types";

interface Props {
  gripper: GripperState | null;
  connected: boolean;
  onSetOpening: (opening: number) => void;
  onSetForce: (forceScale: number) => void;
  onStop: () => void;
}

const FORCE_PRESETS = [
  { key: "gentle", val: 0.4 },
  { key: "standard", val: 0.7 },
  { key: "firm", val: 1.0 },
] as const;

export function GripperCard({ gripper, connected, onSetOpening, onSetForce, onStop }: Props) {
  const { t } = useTranslation();
  const detected = Boolean(gripper?.detected);
  const pct = Math.round((gripper?.opening ?? 0) * 100);
  const forceScale = gripper?.force_scale ?? 0.7;

  return (
    <div className="space-y-3">
      {/* Status row: opening %, grasp/limit badge, live torque & temp */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-500 dark:text-slate-400">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-slate-700 dark:text-slate-200">
            {detected ? `${pct}%` : t("gripper.notDetected")}
          </span>
          {detected && gripper?.grasping && (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/35 text-emerald-700 dark:text-emerald-300 text-[10px] font-sans font-semibold">
              <CheckCircle2 className="w-3 h-3" />
              {t("gripper.grasping")}
            </span>
          )}
          {detected && !gripper?.grasping && gripper?.torque_limited && (
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full bg-amber-500/15 border border-amber-500/35 text-amber-700 dark:text-amber-300 text-[10px] font-sans font-semibold">
              <Shield className="w-3 h-3" />
              {t("gripper.forceLimited")}
            </span>
          )}
        </div>
        {detected && (
          <span className={(gripper?.temp_c ?? 0) >= 50 ? "text-amber-500 font-semibold" : ""}>
            {gripper?.tau_nm.toFixed(2)} Nm · {gripper?.temp_c}°C
          </span>
        )}
      </div>

      {/* Independent Gripper Fault Banner (arm stays safely powered) */}
      {gripper?.fault && (
        <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-red-50 dark:bg-red-500/15 border border-red-300 dark:border-red-500/40 text-red-700 dark:text-red-200 text-[11px]">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-red-500" />
          <span>{gripper.fault}</span>
        </div>
      )}

      {/* Opening slider */}
      <div className="space-y-1.5">
        <div className="h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
          <div
            className={`h-full transition-all duration-100 ${
              gripper?.grasping
                ? "bg-gradient-to-r from-emerald-500 to-teal-400"
                : "bg-gradient-to-r from-sky-500 to-cyan-400"
            }`}
            style={{ width: `${pct}%` }}
          />
        </div>
        <input
          type="range"
          min={0}
          max={100}
          value={pct}
          disabled={!connected || !detected}
          onChange={(e) => onSetOpening(Number(e.target.value) / 100)}
          className="w-full accent-sky-500 disabled:opacity-40"
        />
      </div>

      {/* Quick Open / Half / Close / Brake */}
      <div className="grid grid-cols-4 gap-2">
        <button
          disabled={!connected || !detected}
          onClick={() => onSetOpening(1.0)}
          className="py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-40 text-xs font-medium text-white transition"
        >
          {t("gripper.open")}
        </button>
        <button
          disabled={!connected || !detected}
          onClick={() => onSetOpening(0.5)}
          className="py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-700 dark:text-slate-200 transition"
        >
          {t("gripper.half")}
        </button>
        <button
          disabled={!connected || !detected}
          onClick={() => onSetOpening(0.0)}
          className="py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-700 dark:text-slate-200 transition"
        >
          {t("gripper.close")}
        </button>
        <button
          disabled={!connected || !detected}
          onClick={onStop}
          className="py-1.5 rounded-lg bg-amber-50 hover:bg-amber-100 dark:bg-slate-800 dark:hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-amber-700 dark:text-amber-300 transition"
        >
          {t("gripper.brake")}
        </button>
      </div>

      {/* Grasp Force Limit Preset */}
      <div className="flex items-center justify-between gap-2 pt-1 border-t border-slate-100 dark:border-slate-800/80 text-[11px]">
        <span className="inline-flex items-center gap-1 text-slate-500 dark:text-slate-400">
          <Shield className="w-3 h-3 text-sky-500" />
          {t("gripper.forceLimit")}
        </span>
        <div className="inline-flex items-center gap-1">
          {FORCE_PRESETS.map((p) => {
            const active = Math.abs(forceScale - p.val) < 0.08;
            return (
              <button
                key={p.key}
                disabled={!connected || !detected}
                onClick={() => onSetForce(p.val)}
                className={`px-2 py-0.5 rounded-md font-medium transition disabled:opacity-35 ${
                  active
                    ? "bg-sky-500 text-white dark:text-slate-950"
                    : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                {t(`gripper.force.${p.key}`)}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}
