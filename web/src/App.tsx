import { Globe, OctagonAlert, Wifi, WifiOff } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchCameras, postApi, useRobotSocket } from "./api/client";
import type { CameraInfo } from "./api/types";
import { ArmPage } from "./pages/ArmPage";
import { HomePage } from "./pages/HomePage";

export function App() {
  const { t, i18n } = useTranslation();
  const { arms, isMock, wsConnected, send } = useRobotSocket();
  const [selectedArm, setSelectedArm] = useState<string | null>(null);
  const [cameras, setCameras] = useState<Record<string, CameraInfo>>({});
  const [toast, setToast] = useState<string | null>(null);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 2800);
  }, []);

  useEffect(() => {
    fetchCameras().then(setCameras).catch(() => {});
  }, []);

  const triggerEstop = useCallback(async () => {
    send({ type: "estop" });
    try {
      await postApi("/api/estop");
    } catch {
      // ignore if already disconnecting
    }
    notify(t("app.estopTriggered"));
  }, [notify, send, t]);

  const toggleLanguage = () => {
    const next = i18n.language.startsWith("zh") ? "en" : "zh";
    i18n.changeLanguage(next);
    localStorage.setItem("r1_lang", next);
  };

  const handleSelectArm = async (name: string) => {
    // Enforce single-arm focus: disconnect any other connected arm before opening a new one.
    for (const other of Object.values(arms)) {
      if (other.connected && other.name !== name) {
        try {
          await postApi(`/api/arms/${other.name}/disconnect`);
        } catch {
          // continue
        }
      }
    }
    setSelectedArm(name);
  };

  const activeArm = selectedArm ? arms[selectedArm] : undefined;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Global Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="font-bold tracking-tight text-slate-100">{t("app.title")}</span>
            <span
              className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${
                isMock
                  ? "bg-amber-500/15 border-amber-500/40 text-amber-300"
                  : "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
              }`}
            >
              {isMock ? t("app.mock") : t("app.live")}
            </span>
            <span className="hidden sm:inline-flex items-center gap-1.5 text-xs text-slate-400">
              {wsConnected ? (
                <Wifi className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <WifiOff className="w-3.5 h-3.5 text-red-400" />
              )}
              {wsConnected ? t("app.wsConnected") : t("app.wsDisconnected")}
            </span>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              onClick={toggleLanguage}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 transition"
            >
              <Globe className="w-3.5 h-3.5 text-sky-400" />
              <span>{i18n.language.startsWith("zh") ? "EN" : "中文"}</span>
            </button>

            <button
              onClick={triggerEstop}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 active:scale-95 text-xs font-bold tracking-wide text-white shadow-lg shadow-red-900/40 transition"
            >
              <OctagonAlert className="w-4 h-4" />
              <span>{t("app.estop")}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1">
        {activeArm ? (
          <ArmPage
            arm={activeArm}
            camera={cameras[activeArm.name]}
            send={send}
            onBack={() => setSelectedArm(null)}
            onEstop={triggerEstop}
            onNotify={notify}
          />
        ) : (
          <HomePage arms={arms} onSelectArm={handleSelectArm} />
        )}
      </main>

      {toast && (
        <div className="fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl bg-slate-900 border border-slate-700 text-xs font-medium text-slate-100 shadow-2xl">
          {toast}
        </div>
      )}
    </div>
  );
}
