import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import type { ArmState } from "../api/types";

interface Props {
  arm: ArmState;
  send: (payload: Record<string, unknown>) => void;
}

export function JointControlPanel({ arm, send }: Props) {
  const { t } = useTranslation();
  const [targets, setTargets] = useState<number[]>([0, 0, 0, 0, 0, 0, 0]);

  const syncFromArm = () => {
    if (arm.joints.length === 7) {
      setTargets(arm.joints.map((j) => Number(j.q_deg.toFixed(1))));
    }
  };

  useEffect(() => {
    if (arm.mode === "joint" && arm.joints.length === 7) {
      syncFromArm();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arm.mode, arm.name]);

  const onSlide = (idx: number, val: number) => {
    const next = [...targets];
    next[idx] = val;
    setTargets(next);
    if (arm.mode === "joint") {
      send({ type: "joint_target", arm: arm.name, q_deg: next });
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-2.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
          {t("view.jointControl")}
        </span>
        <button
          onClick={syncFromArm}
          className="text-[11px] px-2.5 py-1 rounded-md bg-white dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 transition"
        >
          {t("view.syncCurrent")}
        </button>
      </div>
      <div className="space-y-1.5">
        {Array.from({ length: 7 }, (_, i) => {
          const lo = arm.limits.lower_deg[i] ?? -180;
          const hi = arm.limits.upper_deg[i] ?? 180;
          return (
            <div key={i} className="grid grid-cols-[32px_1fr_54px] items-center gap-2.5 text-xs">
              <span className="font-mono text-slate-500 dark:text-slate-400">J{i + 1}</span>
              <input
                type="range"
                min={lo}
                max={hi}
                step={0.5}
                disabled={arm.mode !== "joint"}
                value={targets[i] ?? 0}
                onChange={(e) => onSlide(i, Number(e.target.value))}
                className="accent-sky-500 disabled:opacity-40"
              />
              <span className="font-mono text-right text-slate-800 dark:text-slate-200">
                {(targets[i] ?? 0).toFixed(1)}°
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
