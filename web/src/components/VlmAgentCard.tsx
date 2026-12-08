import { Activity, AlertTriangle, Bot, CheckCircle2, Play, Square, Terminal } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { postApi } from "../api/client";
import type { ArmState, PolicyState, VlmState } from "../api/types";

interface Props {
  arm: ArmState;
  vlm: VlmState | null;
  policy: PolicyState | null;
  onNotify: (msg: string) => void;
}

const DEFAULT_BASE_URL = "https://9gpab9mp99djccqqjb89kqgcb8m5bgkh.openapi-qb-nat2.sii.edu.cn/v1";
const DEFAULT_MODEL = "qwen4-35b-a3b";

const URL_KEY = "r1_vlm_base_url_v1";
const MODEL_KEY = "r1_vlm_model_v1";

const EFFORT_OPTIONS: Array<"low" | "high" | "xhigh" | "none"> = ["low", "high", "xhigh", "none"];

const PROMPT_PRESETS: Array<{ labelZh: string; labelEn: string; text: string }> = [
  {
    labelZh: "抓胶头滴管",
    labelEn: "Pick dropper",
    text: "请观察当前视野，小步对准并轻柔抓取前方的胶头滴管，确认抓稳后安全抬起 10 cm。",
  },
  {
    labelZh: "抓杯放纸垫",
    labelEn: "Cup to pad",
    text: "请观察视野，抓起条纹纸杯并平稳放到白色纸垫上，松开夹爪后安全抬起离开。",
  },
  {
    labelZh: "回 Home",
    labelEn: "Go Home",
    text: "请确认周围无障碍后，张开夹爪并平滑回到 home 位姿。",
  },
];

function loadStorage(key: string, fallback: string): string {
  try {
    const val = localStorage.getItem(key);
    if (val && val.trim()) return val.trim();
  } catch {
    // ignore
  }
  return fallback;
}

export function VlmAgentCard({ arm, vlm, policy, onNotify }: Props) {
  const { t, i18n } = useTranslation();
  const isZh = i18n.language.startsWith("zh");

  const [baseUrl, setBaseUrl] = useState(() => loadStorage(URL_KEY, DEFAULT_BASE_URL));
  const [model, setModel] = useState(() => loadStorage(MODEL_KEY, DEFAULT_MODEL));
  const [prompt, setPrompt] = useState(vlm?.prompt || PROMPT_PRESETS[0].text);
  const [effort, setEffort] = useState<"low" | "high" | "xhigh" | "none">("low");
  const [maxSteps, setMaxSteps] = useState(25);
  const [initialView, setInitialView] = useState<"wrist" | "multi_view">("wrist");
  const [maxImages, setMaxImages] = useState(0);
  const [recordVideo, setRecordVideo] = useState(true);
  const [healthText, setHealthText] = useState<string | null>(null);
  const [initialized, setInitialized] = useState(false);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!initialized && vlm) {
      if (vlm.base_url && !localStorage.getItem(URL_KEY)) setBaseUrl(vlm.base_url);
      if (vlm.model && !localStorage.getItem(MODEL_KEY)) setModel(vlm.model);
      if (vlm.prompt) setPrompt(vlm.prompt);
      setEffort(vlm.reasoning_effort || "low");
      setMaxSteps(vlm.max_steps || 25);
      setInitialView(vlm.initial_view || "wrist");
      setMaxImages(vlm.max_images_in_context ?? 0);
      setRecordVideo(vlm.record_video);
      setInitialized(true);
    }
  }, [initialized, vlm]);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [vlm?.events?.length]);

  const active = Boolean(vlm?.active);
  const phase = vlm?.phase ?? "idle";
  const keyReady = Boolean(vlm?.api_key_configured);
  const vlaBusy = Boolean(policy?.active);

  const updateUrl = (val: string) => {
    setBaseUrl(val);
    try {
      localStorage.setItem(URL_KEY, val);
    } catch {
      // ignore
    }
  };

  const updateModel = (val: string) => {
    setModel(val);
    try {
      localStorage.setItem(MODEL_KEY, val);
    } catch {
      // ignore
    }
  };

  const checkHealth = async () => {
    if (!baseUrl.trim()) {
      onNotify(t("vlm.needUrl"));
      return;
    }
    setChecking(true);
    try {
      const res = await postApi<{ ok: boolean; rtt_ms: number; models: string[] }>("/api/vlm/health", {
        base_url: baseUrl.trim(),
        model: model.trim(),
      });
      const mLabel = res.models[0] || model.trim();
      const summary = `${mLabel} · ${Math.round(res.rtt_ms)} ms`;
      setHealthText(summary);
      onNotify(`[VLM] OK (${summary})`);
    } catch (err) {
      setHealthText("ERR");
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  };

  const handleStart = async () => {
    if (!baseUrl.trim()) {
      onNotify(t("vlm.needUrl"));
      return;
    }
    setBusy(true);
    try {
      await postApi("/api/vlm/start", {
        arm: arm.name,
        prompt: prompt.trim(),
        base_url: baseUrl.trim(),
        model: model.trim(),
        reasoning_effort: effort,
        max_steps: maxSteps,
        max_images_in_context: maxImages,
        initial_view: initialView,
        record_video: recordVideo,
      });
      onNotify(`${t("vlm.started")} [${model.trim()}]`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    try {
      await postApi("/api/vlm/stop");
      onNotify(t("vlm.stopped"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const phaseLabel =
    phase === "running"
      ? t("vlm.phaseRunning")
      : phase === "stopping"
        ? t("vlm.phaseStopping")
        : t("vlm.phaseIdle");

  const canStart =
    !active &&
    !vlaBusy &&
    !busy &&
    arm.connected &&
    arm.mode !== "settling" &&
    arm.mode !== "fault" &&
    keyReady &&
    Boolean(baseUrl.trim()) &&
    Boolean(model.trim());

  const events = vlm?.events ?? [];

  return (
    <div className="space-y-2.5 text-xs">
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
            {keyReady ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
            {keyReady ? t("vlm.keyReady") : t("vlm.keyMissing")}
          </span>

          <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-violet-50 dark:bg-violet-500/15 text-violet-700 dark:text-violet-300">
            {vlm?.protocol_version || "r1-mcp-route2-v1"}
          </span>

          {healthText && (
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {healthText}
            </span>
          )}
        </div>

        <button
          disabled={checking || !keyReady || !baseUrl.trim()}
          onClick={checkHealth}
          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-700 dark:text-slate-200 font-medium transition disabled:opacity-40"
        >
          <Activity className="w-3 h-3 text-violet-500" />
          <span>{checking ? t("vlm.checking") : t("vlm.checkHealth")}</span>
        </button>
      </div>

      {/* Base URL + Model ID */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
        <label className="sm:col-span-2 block">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.endpoint")}
          </span>
          <input
            type="text"
            disabled={active}
            value={baseUrl}
            onChange={(e) => updateUrl(e.target.value)}
            placeholder="https://.../v1"
            className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 font-mono text-[11px] text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-violet-500/40 disabled:opacity-60"
          />
        </label>

        <label className="block">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.model")}
          </span>
          <input
            type="text"
            disabled={active}
            value={model}
            onChange={(e) => updateModel(e.target.value)}
            placeholder="qwen4-35b-a3b"
            className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 font-mono text-[11px] text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-violet-500/40 disabled:opacity-60"
          />
        </label>
      </div>

      {/* Task Prompt + Quick Presets */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-1.5 mb-1">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            {t("vlm.prompt")}
          </span>
          <div className="flex flex-wrap gap-1">
            {PROMPT_PRESETS.map((p) => (
              <button
                key={p.labelEn}
                type="button"
                disabled={active}
                onClick={() => setPrompt(p.text)}
                className="px-2 py-0.5 rounded-md text-[10px] font-medium bg-slate-100 hover:bg-violet-100 dark:bg-slate-800 dark:hover:bg-violet-500/20 text-slate-600 dark:text-slate-300 transition disabled:opacity-40"
              >
                {isZh ? p.labelZh : p.labelEn}
              </button>
            ))}
          </div>
        </div>
        <textarea
          rows={2}
          disabled={active}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs text-slate-800 dark:text-slate-200 focus:outline-none focus:ring-2 focus:ring-violet-500/40 disabled:opacity-60 resize-none"
        />
      </div>

      {/* Reasoning Effort + Compact Params */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-end">
        <div className="col-span-2 sm:col-span-1">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.effort")}
          </span>
          <div className="grid grid-cols-4 gap-1">
            {EFFORT_OPTIONS.map((opt) => (
              <button
                key={opt}
                type="button"
                disabled={active}
                onClick={() => setEffort(opt)}
                className={`py-1 rounded-md text-[10px] font-semibold transition border ${
                  effort === opt
                    ? "bg-violet-600 text-white border-violet-600"
                    : "bg-slate-50 dark:bg-slate-900 border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300"
                } disabled:opacity-50`}
              >
                {opt}
              </button>
            ))}
          </div>
        </div>

        <label className="block">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.maxSteps")}
          </span>
          <input
            type="number"
            min={1}
            max={80}
            disabled={active}
            value={maxSteps}
            onChange={(e) => setMaxSteps(Math.max(1, Math.min(80, Number(e.target.value) || 25)))}
            className="w-full px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 font-mono text-xs text-slate-800 dark:text-slate-200"
          />
        </label>

        <label className="block">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.initView")}
          </span>
          <select
            disabled={active}
            value={initialView}
            onChange={(e) => setInitialView(e.target.value as "wrist" | "multi_view")}
            className="w-full px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs text-slate-800 dark:text-slate-200"
          >
            <option value="wrist">{t("vlm.viewWrist")}</option>
            <option value="multi_view">{t("vlm.viewMulti")}</option>
          </select>
        </label>

        <label className="block">
          <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
            {t("vlm.imgWindow")}
          </span>
          <select
            disabled={active}
            value={maxImages}
            onChange={(e) => setMaxImages(Number(e.target.value))}
            className="w-full px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-xs text-slate-800 dark:text-slate-200"
          >
            <option value={0}>{t("vlm.imgAuto")}</option>
            <option value={3}>3 frames</option>
            <option value={6}>6 frames</option>
          </select>
        </label>
      </div>

      {/* Record Toggle + Start/Stop */}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
        <label className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-300 select-none cursor-pointer">
          <input
            type="checkbox"
            disabled={active}
            checked={recordVideo}
            onChange={(e) => setRecordVideo(e.target.checked)}
            className="rounded border-slate-300 dark:border-slate-600 text-violet-600 focus:ring-violet-500"
          />
          <span>{t("vlm.recordVideo")}</span>
        </label>

        {!active ? (
          <button
            disabled={!canStart}
            onClick={handleStart}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white font-semibold shadow-sm shadow-violet-600/25 transition disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>{t("vlm.start")}</span>
          </button>
        ) : (
          <button
            disabled={busy}
            onClick={handleStop}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-semibold shadow-sm transition disabled:opacity-40"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            <span>{t("vlm.stop")}</span>
          </button>
        )}
      </div>

      {/* Live Metrics Strip */}
      {(active || (vlm && (vlm.step > 0 || vlm.final_message || vlm.error))) && (
        <div className="grid grid-cols-4 gap-1.5 p-2 rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 font-mono text-[11px]">
          <div>
            <div className="text-[10px] text-slate-400">STEP / CALLS</div>
            <div className="font-semibold text-slate-800 dark:text-slate-100">
              {vlm?.step ?? 0}/{vlm?.max_steps ?? maxSteps} · {vlm?.tool_calls_count ?? 0}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-400">LAST LLM</div>
            <div className="font-semibold text-violet-600 dark:text-violet-300">
              {vlm?.last_llm_ms != null ? `${(vlm.last_llm_ms / 1000).toFixed(2)}s` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-400">TOKENS IN/OUT</div>
            <div className="font-semibold text-slate-800 dark:text-slate-100">
              {vlm?.total_prompt_tokens ?? 0}/{vlm?.total_completion_tokens ?? 0}
            </div>
          </div>
          <div>
            <div className="text-[10px] text-slate-400">ELAPSED</div>
            <div className="font-semibold text-slate-800 dark:text-slate-100">
              {vlm?.elapsed_s?.toFixed(1) ?? "0.0"}s
            </div>
          </div>
        </div>
      )}

      {/* Error / Final Message Banners */}
      {vlm?.error && (
        <div className="p-2 rounded-lg bg-red-50 dark:bg-red-500/10 border border-red-200 dark:border-red-500/30 text-red-700 dark:text-red-300 text-[11px]">
          {vlm.error}
        </div>
      )}
      {vlm?.final_message && !active && (
        <div className="p-2 rounded-lg bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-emerald-800 dark:text-emerald-200 text-[11px] flex items-start gap-1.5">
          <Bot className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          <span className="whitespace-pre-wrap">{vlm.final_message}</span>
        </div>
      )}

      {/* Live Step & Tool-Call Trace Console */}
      {events.length > 0 && (
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950 text-slate-200 p-2 font-mono text-[11px] max-h-40 overflow-y-auto space-y-1.5">
          <div className="flex items-center gap-1 text-[10px] text-slate-400 uppercase tracking-wider">
            <Terminal className="w-3 h-3 text-violet-400" />
            <span>Route 2 Live Trace</span>
          </div>
          {events.map((ev, idx) => (
            <div key={`${ev.step}-${ev.kind}-${idx}`} className="border-t border-slate-800/80 pt-1">
              {ev.kind === "init" && (
                <div className="text-sky-300">
                  [init {ev.elapsed_s}s] {ev.summary}
                </div>
              )}
              {ev.kind === "tool" && (
                <div className="space-y-0.5">
                  <div className="text-violet-300">
                    [step {ev.step} · {ev.llm_ms ? `${(ev.llm_ms / 1000).toFixed(2)}s` : ""}{" "}
                    · {ev.prompt_tokens}/{ev.completion_tokens} tok]
                  </div>
                  {ev.reasoning && (
                    <div className="text-slate-400 italic truncate" title={ev.reasoning}>
                      think: {ev.reasoning}
                    </div>
                  )}
                  {(ev.tools ?? []).map((line, i) => (
                    <div key={i} className="text-emerald-300 break-all">
                      → {line}
                    </div>
                  ))}
                  {ev.warning && (
                    <div className="text-amber-300 break-all">⚠ {ev.warning}</div>
                  )}
                </div>
              )}
              {ev.kind === "warn" && (
                <div className="text-amber-300">
                  [warn step {ev.step} · {ev.llm_ms ? `${(ev.llm_ms / 1000).toFixed(2)}s` : ""}]{" "}
                  {ev.summary}
                </div>
              )}
              {ev.kind === "final" && (
                <div className="text-emerald-400">
                  [done step {ev.step} · {ev.elapsed_s}s] {ev.content}
                </div>
              )}
            </div>
          ))}
          <div ref={logEndRef} />
        </div>
      )}

      {/* Guard hints when not ready */}
      {!arm.connected && (
        <div className="text-[11px] text-amber-600 dark:text-amber-400">{t("vlm.needConnect")}</div>
      )}
      {!keyReady && (
        <div className="text-[11px] text-amber-600 dark:text-amber-400">{t("vlm.needKey")}</div>
      )}
    </div>
  );
}
