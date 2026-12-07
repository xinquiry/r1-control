import { Cpu, Globe, MonitorPlay, Moon, OctagonAlert, Sun, Wifi, WifiOff } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { fetchCameras, postApi, useRobotSocket } from "./api/client";
import type { CameraInfo } from "./api/types";
import { ArmPage } from "./pages/ArmPage";
import { HomePage } from "./pages/HomePage";

export function App() {
  const { t, i18n } = useTranslation();
  const { arms, hostGamepad, recording, playback, policy, vlm, isMock, nativeAvailable, wsConnected, send } =
    useRobotSocket();
  const [selectedArm, setSelectedArm] = useState<string | null>(null);
  const [cameras, setCameras] = useState<Record<string, CameraInfo>>({});
  const [switchingBackend, setSwitchingBackend] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem("r1_theme");
    return saved ? saved === "dark" : true;
  });

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("dark", dark);
    localStorage.setItem("r1_theme", dark ? "dark" : "light");
  }, [dark]);

  const notify = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3000);
  }, []);

  useEffect(() => {
    fetchCameras().then(setCameras).catch(() => {});
  }, [isMock]);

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

  const switchBackend = async (target: "sim" | "hardware") => {
    if ((target === "sim") === isMock) return;
    if (target === "hardware" && !nativeAvailable) {
      notify(t("app.hardwareUnavailable"));
      return;
    }
    const confirmMsg =
      target === "hardware" ? t("app.switchToHardwareConfirm") : t("app.switchToSimConfirm");
    if (!window.confirm(confirmMsg)) return;

    setSwitchingBackend(true);
    try {
      const res = await postApi<{ cameras?: Record<string, CameraInfo> }>("/api/system/backend", {
        mode: target,
      });
      if (res.cameras) setCameras(res.cameras);
      notify(target === "hardware" ? t("app.hardware") : t("app.sim"));
    } catch (err) {
      notify(err instanceof Error ? err.message : String(err));
    } finally {
      setSwitchingBackend(false);
    }
  };

  const handleSelectArm = async (name: string) => {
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
  const sceneCamera =
    cameras.scene ?? Object.values(cameras).find((cam) => cam.role === "scene");

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 flex flex-col transition-colors">
      {/* Global Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200 dark:border-slate-800/90 bg-white/90 dark:bg-slate-950/90 backdrop-blur">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="font-bold tracking-tight text-slate-900 dark:text-slate-100">
              {t("app.title")}
            </span>

            {/* Runtime Simulation / Real Hardware Switcher */}
            <div className="inline-flex items-center p-0.5 rounded-lg bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
              <button
                disabled={switchingBackend}
                onClick={() => switchBackend("sim")}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-semibold transition ${
                  isMock
                    ? "bg-amber-500 text-slate-950 shadow-sm"
                    : "text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
              >
                <MonitorPlay className="w-3.5 h-3.5" />
                <span>{t("app.sim")}</span>
              </button>
              <button
                disabled={switchingBackend}
                title={!nativeAvailable ? t("app.hardwareUnavailable") : undefined}
                onClick={() => switchBackend("hardware")}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-semibold transition ${
                  !isMock
                    ? "bg-emerald-600 text-white shadow-sm"
                    : nativeAvailable
                      ? "text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200"
                      : "text-slate-400 dark:text-slate-600 cursor-not-allowed"
                }`}
              >
                <Cpu className="w-3.5 h-3.5" />
                <span>{t("app.hardware")}</span>
              </button>
            </div>

            <span className="hidden md:inline-flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400">
              {wsConnected ? (
                <Wifi className="w-3.5 h-3.5 text-emerald-500" />
              ) : (
                <WifiOff className="w-3.5 h-3.5 text-red-500" />
              )}
              {wsConnected ? t("app.wsConnected") : t("app.wsDisconnected")}
            </span>
          </div>

          <div className="flex items-center gap-2">
            {/* Light / Dark Theme Toggle */}
            <button
              onClick={() => setDark((d) => !d)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-900 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 transition"
              title={dark ? t("app.themeLight") : t("app.themeDark")}
            >
              {dark ? (
                <Sun className="w-3.5 h-3.5 text-amber-400" />
              ) : (
                <Moon className="w-3.5 h-3.5 text-indigo-500" />
              )}
              <span className="hidden sm:inline">{dark ? t("app.themeLight") : t("app.themeDark")}</span>
            </button>

            <button
              onClick={toggleLanguage}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-900 dark:hover:bg-slate-800 border border-slate-200 dark:border-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 transition"
            >
              <Globe className="w-3.5 h-3.5 text-sky-500 dark:text-sky-400" />
              <span>{i18n.language.startsWith("zh") ? "EN" : "中文"}</span>
            </button>

            <button
              onClick={triggerEstop}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 active:scale-95 text-xs font-bold tracking-wide text-white shadow-md shadow-red-600/25 transition"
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
            isMock={isMock}
            dark={dark}
            camera={cameras[activeArm.name]}
            sceneCamera={sceneCamera}
            hostGamepad={hostGamepad}
            recording={recording}
            playback={playback}
            policy={policy}
            vlm={vlm}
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
        <div className="fixed bottom-5 right-5 z-50 px-4 py-2.5 rounded-xl bg-slate-900 dark:bg-slate-800 border border-slate-700 text-xs font-medium text-white shadow-2xl">
          {toast}
        </div>
      )}
    </div>
  );
}
