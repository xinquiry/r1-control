import { useTranslation } from "react-i18next";
import type { ArmState } from "../api/types";

interface Props {
  arm: ArmState;
}

export function TelemetryBar({ arm }: Props) {
  const { t } = useTranslation();

  if (!arm.joints.length) {
    return null;
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
        {t("view.telemetry")}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-slate-400 border-b border-slate-800">
              <th className="text-left py-1.5 font-medium">{t("view.colMotor")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colAngle")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colCmd")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colTorque")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colTemp")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colMode")}</th>
              <th className="text-right py-1.5 font-medium">{t("view.colErr")}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono">
            {arm.joints.map((j) => (
              <tr key={j.name} className="hover:bg-slate-800/30">
                <td className="py-1.5 text-slate-200 font-semibold">{j.name}</td>
                <td className="py-1.5 text-right text-slate-100">{j.q_deg.toFixed(1)}°</td>
                <td className="py-1.5 text-right text-slate-400">{j.q_cmd_deg.toFixed(1)}°</td>
                <td className="py-1.5 text-right text-slate-200">{j.tau_nm.toFixed(2)} Nm</td>
                <td className={`py-1.5 text-right ${j.temp_c > 55 ? "text-amber-400" : "text-slate-300"}`}>
                  {j.temp_c}°C
                </td>
                <td className="py-1.5 text-right">
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] ${
                      j.mode === 1
                        ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                        : "bg-slate-800 text-slate-400"
                    }`}
                  >
                    {j.mode === 1 ? "FOC" : "STOP"}
                  </span>
                </td>
                <td className={`py-1.5 text-right ${j.error_code ? "text-red-400 font-bold" : "text-slate-500"}`}>
                  {j.error_code ? `0x${j.error_code.toString(16)}` : "0"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
