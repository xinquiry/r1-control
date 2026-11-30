import { Hand } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { GripperState } from "../api/types";

interface Props {
  gripper: GripperState | null;
  connected: boolean;
  onSetOpening: (opening: number) => void;
  onStop: () => void;
}

export function GripperCard({ gripper, connected, onSetOpening, onStop }: Props) {
  const { t } = useTranslation();
  const detected = Boolean(gripper?.detected);
  const pct = Math.round((gripper?.opening ?? 0) * 100);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
          <Hand className="w-4 h-4 text-sky-400" />
          <span>{t("gripper.title")}</span>
        </div>
        <span className="text-xs font-mono text-slate-400">
          {detected ? `${pct}% · ${gripper?.tau_nm.toFixed(2)} Nm · ${gripper?.temp_c}°C` : t("gripper.notDetected")}
        </span>
      </div>

      <div className="space-y-1.5">
        <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-sky-500 to-cyan-400 transition-all duration-100"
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
          className="py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-200 transition"
        >
          {t("gripper.half")}
        </button>
        <button
          disabled={!connected || !detected}
          onClick={() => onSetOpening(0.0)}
          className="py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-slate-200 transition"
        >
          {t("gripper.close")}
        </button>
        <button
          disabled={!connected || !detected}
          onClick={onStop}
          className="py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-xs font-medium text-amber-300 transition"
        >
          {t("gripper.brake")}
        </button>
      </div>
    </div>
  );
}
