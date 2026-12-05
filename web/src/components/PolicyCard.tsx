import { Activity, AlertTriangle, CheckCircle2, Play, Square } from "lucide-react";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { postApi } from "../api/client";
import type { ArmState, PolicyState } from "../api/types";

interface Props {
  arm: ArmState;
  policy: PolicyState | null;
  onNotify: (msg: string) => void;
}

export function PolicyCard({ arm, policy, onNotify }: Props) {
  const { t } = useTranslation();
  const [policyUrl, setPolicyUrl] = useState(
    policy?.policy_url || "https://pbe8koaqohedchbphcecoopggcqkhgok.openapi-qb-nat2.sii.edu.cn"
  );
  const [prompt, setPrompt] = useState(
    policy?.prompt || "Pick up the striped cup and place it on the white pad."
  );
  const [execSteps, setExecSteps] = useState(28);
  const [speedScale, setSpeedScale] = useState(1.0);
  const [maxDuration, setMaxDuration] = useState(65);
  const [resetHome, setResetHome] = useState(true);
  const [recordVideo, setRecordVideo] = useState(true);
  const [initialized, setInitialized] = useState(false);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [healthText, setHealthText] = useState<string | null>(null);

  useEffect(() => {
    if (!initialized && policy) {
      if (policy.policy_url) setPolicyUrl(policy.policy_url);
      if (policy.prompt) setPrompt(policy.prompt);
      setExecSteps(policy.exec_steps || 28);
      setSpeedScale(policy.speed_scale || 1.0);
      setMaxDuration(Math.round(policy.max_duration_s || 65));
      setResetHome(policy.reset_home);
      setRecordVideo(policy.record_video);
      setInitialized(true);
    }
  }, [initialized, policy]);

  const active = Boolean(policy?.active);
  const phase = policy?.phase ?? "idle";
  const keyReady = Boolean(policy?.api_key_configured);

  const checkHealth = async () => {
    setChecking(true);
    setHealthText(null);
    try {
      const res = await postApi<{
        ok: boolean;
        rtt_ms: number;
        health?: { ckpt_name?: string; fps?: number };
      }>("/api/policy/health", { policy_url: policyUrl });
      const ckpt = res.health?.ckpt_name || "ready";
      const msg = `${ckpt} · ${Math.round(res.rtt_ms)} ms`;
      setHealthText(msg);
      onNotify(`Pi0.5 OK (${msg})`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setHealthText(`ERR: ${msg}`);
      onNotify(msg);
    } finally {
      setChecking(false);
    }
  };

  const handleStart = async () => {
    setBusy(true);
    try {
      await postApi("/api/policy/start", {
        arm: arm.name,
        prompt: prompt.trim(),
        policy_url: policyUrl.trim(),
        exec_steps: execSteps,
        speed_scale: speedScale,
        max_duration_s: maxDuration,
        reset_home: resetHome,
        record_video: recordVideo,
      });
      onNotify(t("policy.started"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await postApi("/api/policy/stop");
      onNotify(t("policy.stopped"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const phaseLabel =
    phase === "running"
      ? t("policy.phaseRunning")
      : phase === "homing"
        ? t("policy.phaseHoming")
        : phase === "stopping"
          ? t("policy.phaseStopping")
          : t("policy.phaseIdle");

  const canStart =
    !active &&
    !busy &&
    arm.connected &&
    arm.mode !== "settling" &&
    arm.mode !== "fault" &&
    keyReady;

  return (
    <div className="space-y-3 text-xs">
      {/* Status & Health Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold border ${
              active
                ? "bg-emerald-50 dark:bg-emerald-500/15 border-emerald-300 dark:border-emerald-500/40 text-emerald-700 dark:text-emerald-300"
                : "bg-slate-100 dark:bg-slate-800 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                active ? "bg-emerald-500 animate-pulse" : "bg-slate-400"
              }`}
            />
            {phaseLabel}
          </span>

          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-medium border ${
              keyReady
                ? "bg-sky-50 dark:bg-sky-500/10 border-sky-200 dark:border-sky-500/30 text-sky-700 dark:text-sky-300"
                : "bg-amber-50 dark:bg-amber-500/10 border-amber-300 dark:border-amber-500/40 text-amber-700 dark:text-amber-300"
            }`}
          >
            {keyReady ? (
              <CheckCircle2 className="w-3 h-3" />
            ) : (
              <AlertTriangle className="w-3 h-3" />
            )}
            {keyReady ? t("policy.keyReady") : t("policy.keyMissing")}
          </span>

          {(policy?.ckpt_name || healthText) && (
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {healthText || policy?.ckpt_name}
            </span>
          )}
        </div>

        <button
          disabled={checking || !keyReady}
          onClick={checkHealth}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 font-medium transition disabled:opacity-40"
        >
          <Activity className="w-3 h-3 text-sky-500" />
          <span>{checking ? t("policy.checking") : t("policy.checkHealth")}</span>
        </button>
      </div>

      {/* Prompt & Endpoint */}
      <div className="space-y-2">
        <div>
          <label className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("policy.prompt")}
          </label>
          <input
            type="text"
            value={prompt}
            disabled={active}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full px-2.5 py-1.5 rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-100 text-xs focus:outline-none focus:ring-1 focus:ring-sky-500 disabled:opacity-60"
          />
        </div>

        <div>
          <label className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("policy.endpoint")}
          </label>
          <input
            type="text"
            value={policyUrl}
            disabled={active}
            onChange={(e) => setPolicyUrl(e.target.value)}
            className="w-full px-2.5 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 font-mono text-[11px] focus:outline-none focus:ring-1 focus:ring-sky-500 disabled:opacity-60"
          />
        </div>
      </div>

      {/* Compact Control Parameters */}
      <div className="grid grid-cols-3 gap-2">
        <label className="block">
          <span className="block text-[11px] text-slate-500 dark:text-slate-400 mb-0.5">
            {t("policy.execSteps")}
          </span>
          <input
            type="number"
            min={5}
            max={50}
            step={1}
            disabled={active}
            value={execSteps}
            onChange={(e) => setExecSteps(Math.max(1, Math.min(50, Number(e.target.value) || 28)))}
            className="w-full px-2 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-700 font-mono text-xs disabled:opacity-60"
          />
        </label>

        <label className="block">
          <span className="block text-[11px] text-slate-500 dark:text-slate-400 mb-0.5">
            {t("policy.speed")}
          </span>
          <input
            type="number"
            min={0.2}
            max={1.0}
            step={0.05}
            disabled={active}
            value={speedScale}
            onChange={(e) =>
              setSpeedScale(Math.max(0.1, Math.min(1.0, Number(e.target.value) || 1.0)))
            }
            className="w-full px-2 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-700 font-mono text-xs disabled:opacity-60"
          />
        </label>

        <label className="block">
          <span className="block text-[11px] text-slate-500 dark:text-slate-400 mb-0.5">
            {t("policy.maxDuration")}
          </span>
          <input
            type="number"
            min={10}
            max={300}
            step={5}
            disabled={active}
            value={maxDuration}
            onChange={(e) =>
              setMaxDuration(Math.max(5, Math.min(300, Number(e.target.value) || 65)))
            }
            className="w-full px-2 py-1 rounded-lg bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-700 font-mono text-xs disabled:opacity-60"
          />
        </label>
      </div>

      {/* Options + Primary Start/Stop Button */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600 dark:text-slate-300">
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={active}
              checked={resetHome}
              onChange={(e) => setResetHome(e.target.checked)}
              className="rounded border-slate-300 dark:border-slate-600"
            />
            <span>{t("policy.resetHome")}</span>
          </label>
          <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={active}
              checked={recordVideo}
              onChange={(e) => setRecordVideo(e.target.checked)}
              className="rounded border-slate-300 dark:border-slate-600"
            />
            <span>{t("policy.recordVideo")}</span>
          </label>
        </div>

        {active ? (
          <button
            disabled={busy}
            onClick={handleStop}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold shadow-sm transition disabled:opacity-50"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            <span>{t("policy.stop")}</span>
          </button>
        ) : (
          <button
            disabled={!canStart}
            onClick={handleStart}
            title={!keyReady ? t("policy.needKey") : !arm.connected ? t("policy.needConnect") : undefined}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold shadow-sm shadow-indigo-600/25 transition disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{t("policy.start")}</span>
          </button>
        )}
      </div>

      {/* Live Telemetry Strip */}
      {policy && (active || policy.chunk > 0) && (
        <div className="rounded-lg bg-slate-100/90 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 px-2.5 py-1.5 font-mono text-[11px] flex flex-wrap items-center justify-between gap-2 text-slate-700 dark:text-slate-300">
          <span>
            Chunk #{policy.chunk} · {policy.elapsed_s.toFixed(1)}s / {Math.round(policy.max_duration_s)}s
          </span>
          <span>
            RTT {policy.last_rtt_ms !== null ? `${Math.round(policy.last_rtt_ms)}ms` : "--"} · Δq0{" "}
            {policy.last_dq0_rad !== null ? `${policy.last_dq0_rad.toFixed(3)}` : "--"} · Grip{" "}
            {policy.last_grip !== null ? policy.last_grip.toFixed(2) : "--"}
          </span>
        </div>
      )}

      {/* Error Banner */}
      {policy?.error && (
        <div className="rounded-lg border border-red-300 dark:border-red-500/40 bg-red-50 dark:bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-700 dark:text-red-300 flex items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span className="break-all">{policy.error}</span>
        </div>
      )}
    </div>
  );
}
