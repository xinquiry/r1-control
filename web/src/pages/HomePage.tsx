import { ArrowRight, Camera, Cpu, Radio } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { ArmState } from "../api/types";

interface Props {
  arms: Record<string, ArmState>;
  onSelectArm: (name: string) => void;
}

export function HomePage({ arms, onSelectArm }: Props) {
  const { t } = useTranslation();
  const list = Object.values(arms);

  return (
    <div className="max-w-5xl mx-auto px-5 py-10 space-y-8">
      <div className="space-y-1.5">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-100">
          {t("fleet.heading")}
        </h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">{t("fleet.desc")}</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {list.map((arm) => {
          const disabled = !arm.enabled;
          return (
            <button
              key={arm.name}
              disabled={disabled}
              onClick={() => onSelectArm(arm.name)}
              className={`group text-left rounded-2xl border p-5 transition-all ${
                disabled
                  ? "border-slate-200 dark:border-slate-800/60 bg-slate-100/60 dark:bg-slate-900/30 opacity-50 cursor-not-allowed"
                  : "border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 hover:border-sky-500/60 hover:shadow-xl hover:shadow-sky-500/5 shadow-sm cursor-pointer"
              }`}
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div
                    className={`w-11 h-11 rounded-xl flex items-center justify-center border ${
                      arm.connected
                        ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-600 dark:text-emerald-400"
                        : "bg-sky-50 dark:bg-slate-800/80 border-sky-200 dark:border-slate-700 text-sky-600 dark:text-sky-400"
                    }`}
                  >
                    <Cpu className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-lg font-bold text-slate-900 dark:text-slate-100 uppercase">
                        {arm.name}
                      </span>
                      <span
                        className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${
                          arm.side === "left"
                            ? "bg-indigo-50 dark:bg-indigo-500/15 border-indigo-200 dark:border-indigo-500/30 text-indigo-700 dark:text-indigo-300"
                            : "bg-cyan-50 dark:bg-cyan-500/15 border-cyan-200 dark:border-cyan-500/30 text-cyan-700 dark:text-cyan-300"
                        }`}
                      >
                        {arm.side === "left" ? t("fleet.left") : t("fleet.right")}
                      </span>
                    </div>
                    <div className="text-xs font-mono text-slate-500 mt-0.5 truncate max-w-[260px]">
                      {arm.port.split("/").pop()}
                    </div>
                  </div>
                </div>

                {arm.connected && (
                  <span className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                    {t("fleet.activeNow")}
                  </span>
                )}
              </div>

              <div className="mt-5 pt-4 border-t border-slate-100 dark:border-slate-800/80 flex items-center justify-between text-xs">
                <div className="flex items-center gap-3 text-slate-500 dark:text-slate-400">
                  <span className="inline-flex items-center gap-1.5">
                    <Radio
                      className={`w-3.5 h-3.5 ${
                        arm.port_exists ? "text-emerald-500" : "text-slate-400 dark:text-slate-600"
                      }`}
                    />
                    {arm.port_exists ? t("fleet.portReady") : t("fleet.portMissing")}
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <Camera
                      className={`w-3.5 h-3.5 ${
                        arm.camera ? "text-sky-500" : "text-slate-400 dark:text-slate-600"
                      }`}
                    />
                    {arm.camera ? t("fleet.cameraReady") : t("fleet.noCamera")}
                  </span>
                </div>

                {!disabled ? (
                  <span className="inline-flex items-center gap-1 font-medium text-sky-600 dark:text-sky-400 group-hover:translate-x-0.5 transition-transform">
                    {t("fleet.enter")}
                    <ArrowRight className="w-3.5 h-3.5" />
                  </span>
                ) : (
                  <span className="text-slate-400">{t("fleet.disabled")}</span>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
