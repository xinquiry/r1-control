import {
  Circle,
  Film,
  Pause,
  Play,
  Repeat,
  Square,
  Trash2,
  Video,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { deleteApi, fetchRecordings, postApi } from "../api/client";
import type {
  ArmState,
  CameraInfo,
  EpisodeMeta,
  PlaybackState,
  RecordingState,
} from "../api/types";

interface Props {
  arm: ArmState;
  isMock: boolean;
  camera: CameraInfo | undefined;
  sceneCamera?: CameraInfo | undefined;
  recording: RecordingState | null;
  playback: PlaybackState | null;
  onNotify: (msg: string) => void;
}

const SPEED_PRESETS = [0.3, 0.5, 1.0, 1.5];

export function TrajectoryCard({
  arm,
  isMock,
  camera,
  sceneCamera,
  recording,
  playback,
  onNotify,
}: Props) {
  const { t } = useTranslation();
  const [episodes, setEpisodes] = useState<EpisodeMeta[]>([]);
  const [taskInput, setTaskInput] = useState("");
  const [recordVideo, setRecordVideo] = useState(true);
  const [speed, setSpeed] = useState(1.0);
  const [loop, setLoop] = useState(false);
  const [busy, setBusy] = useState(false);
  const [previewEp, setPreviewEp] = useState<EpisodeMeta | null>(null);
  const [previewCam, setPreviewCam] = useState<"wrist" | "scene">("wrist");
  const lastEventSeqRef = useRef<number>(recording?.event_seq ?? 0);

  const reload = useCallback(async () => {
    try {
      const res = await fetchRecordings(arm.name);
      setEpisodes(res.episodes);
    } catch {
      // ignore transient network errors
    }
  }, [arm.name]);

  useEffect(() => {
    void reload();
  }, [reload]);

  // Sync task name & camera toggle to backend so Gamepad Y button reuses them automatically.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      postApi("/api/recordings/config", {
        task: taskInput.trim(),
        record_video: recordVideo,
      }).catch(() => {});
    }, 250);
    return () => window.clearTimeout(timer);
  }, [taskInput, recordVideo]);

  // Auto-refresh list & toast when gamepad Y / Select starts, saves, or discards an episode.
  useEffect(() => {
    const seq = recording?.event_seq ?? 0;
    if (seq === 0 || seq === lastEventSeqRef.current) return;
    lastEventSeqRef.current = seq;
    const ev = recording?.last_event;
    if (ev === "started") {
      onNotify(t("recorder.started"));
    } else if (ev === "saved") {
      const ep = recording?.last_saved_episode;
      if (ep) {
        onNotify(
          t("recorder.savedOk", {
            idx: String(ep.episode_index).padStart(3, "0"),
            frames: ep.length,
          })
        );
      }
      void reload();
    } else if (ev === "discarded") {
      onNotify(t("recorder.discarded"));
    } else if (ev === "error" && recording?.error) {
      onNotify(recording.error);
    }
  }, [
    onNotify,
    recording?.error,
    recording?.event_seq,
    recording?.last_event,
    recording?.last_saved_episode,
    reload,
    t,
  ]);

  const isRecThisArm = Boolean(recording?.recording && recording.arm === arm.name);
  const isRecAny = Boolean(recording?.recording);
  const isPlayThisArm = Boolean(playback?.active && playback.arm === arm.name);
  const isPlayAny = Boolean(playback?.active);
  const hasWristCam = Boolean(camera && camera.exists);
  const hasSceneCam = Boolean(sceneCamera && sceneCamera.exists);
  const hasCamera = hasWristCam || hasSceneCam;

  const handleStartRec = async () => {
    setBusy(true);
    try {
      await postApi("/api/recordings/start", {
        arm: arm.name,
        task: taskInput.trim(),
        record_video: recordVideo && hasCamera,
      });
      onNotify(t("recorder.started"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStopRec = async (discard = false) => {
    setBusy(true);
    try {
      const res = await postApi<{ episode: EpisodeMeta | null }>("/api/recordings/stop", {
        discard,
      });
      if (discard) {
        onNotify(t("recorder.discarded"));
      } else if (res.episode) {
        onNotify(
          t("recorder.savedOk", {
            idx: String(res.episode.episode_index).padStart(3, "0"),
            frames: res.episode.length,
          })
        );
      }
      await reload();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePlay = async (ep: EpisodeMeta) => {
    if (!isMock) {
      const ok = window.confirm(
        t("recorder.realPlayConfirm", { task: ep.task, speed: `${speed}x` })
      );
      if (!ok) return;
    }
    setBusy(true);
    try {
      await postApi(`/api/recordings/${ep.episode_index}/play`, {
        arm: arm.name,
        speed,
        loop,
      });
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePlaybackControl = async (
    action: "pause" | "resume" | "stop" | "options",
    opts?: { speed?: number; loop?: boolean }
  ) => {
    try {
      await postApi("/api/recordings/playback/control", { action, ...opts });
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSpeedChange = (nextSpeed: number) => {
    setSpeed(nextSpeed);
    if (isPlayThisArm) {
      void handlePlaybackControl("options", { speed: nextSpeed });
    }
  };

  const handleLoopToggle = () => {
    const next = !loop;
    setLoop(next);
    if (isPlayThisArm) {
      void handlePlaybackControl("options", { loop: next });
    }
  };

  const handleDelete = async (ep: EpisodeMeta) => {
    setBusy(true);
    try {
      await deleteApi(`/api/recordings/${ep.episode_index}`);
      if (previewEp?.episode_index === ep.episode_index) setPreviewEp(null);
      await reload();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-3 text-xs">
      {/* Record Bar */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-2.5 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            disabled={isRecAny}
            value={taskInput}
            onChange={(e) => setTaskInput(e.target.value)}
            placeholder={t("recorder.taskPlaceholder")}
            className="flex-1 min-w-[150px] px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-800 dark:text-slate-100 placeholder:text-slate-400 text-xs focus:outline-none focus:ring-1 focus:ring-sky-500 disabled:opacity-50"
          />

          <label
            className={`inline-flex items-center gap-1.5 text-[11px] select-none px-2 py-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 ${
              hasCamera ? "text-slate-600 dark:text-slate-300 cursor-pointer" : "text-slate-400 opacity-50"
            }`}
          >
            <input
              type="checkbox"
              disabled={!hasCamera || isRecAny}
              checked={recordVideo && hasCamera}
              onChange={(e) => setRecordVideo(e.target.checked)}
              className="accent-sky-500"
            />
            <Video className="w-3.5 h-3.5 text-sky-500" />
            <span>{t("recorder.recordVideo")}</span>
          </label>

          {!isRecThisArm ? (
            <button
              disabled={!arm.connected || isRecAny || isPlayAny || busy || arm.mode === "settling"}
              onClick={handleStartRec}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-semibold transition disabled:opacity-35"
            >
              <Circle className="w-3 h-3 fill-current" />
              <span>{t("recorder.start")}</span>
            </button>
          ) : (
            <div className="flex items-center gap-1.5">
              <button
                disabled={busy}
                onClick={() => handleStopRec(false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold transition"
              >
                <Square className="w-3 h-3 fill-current" />
                <span>{t("recorder.stopSave")}</span>
              </button>
              <button
                disabled={busy}
                onClick={() => handleStopRec(true)}
                title={t("recorder.discard")}
                className="px-2 py-1.5 rounded-lg bg-slate-200 hover:bg-slate-300 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 transition"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>

        {/* Live Preparing / Saving / Recording Status */}
        {recording?.preparing && (
          <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-700 dark:text-amber-300">
            <span className="font-medium">{t("recorder.preparingHome")}</span>
          </div>
        )}
        {recording?.saving && (
          <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-700 dark:text-emerald-300">
            <span className="font-medium">{t("recorder.savingAndHoming")}</span>
          </div>
        )}
        {isRecThisArm && recording && (
          <div className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-red-500/10 border border-red-500/30 text-red-600 dark:text-red-300">
            <div className="flex items-center gap-2 font-medium">
              <span className="w-2 h-2 rounded-full bg-red-500 animate-ping" />
              <span>{t("recorder.recordingLive")}</span>
              {recording.record_video && (
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-red-500/20 font-mono">
                  {recording.record_wrist_video && recording.record_scene_video ? "MP4 ×2" : "MP4"}
                </span>
              )}
            </div>
            <div className="font-mono text-[11px]">
              {recording.duration_s.toFixed(1)}s · {recording.frames} frames ({recording.fps} Hz)
            </div>
          </div>
        )}
      </div>

      {/* Playback Controls & Live Progress */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <span className="text-[11px] text-slate-500 dark:text-slate-400 mr-1">
            {t("recorder.speed")}:
          </span>
          {SPEED_PRESETS.map((s) => (
            <button
              key={s}
              onClick={() => handleSpeedChange(s)}
              className={`px-2 py-1 rounded-md text-[11px] font-mono font-semibold transition ${
                Math.abs(speed - s) < 0.01
                  ? "bg-sky-500 text-white dark:text-slate-950"
                  : "bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
              }`}
            >
              {s}×
            </button>
          ))}
        </div>

        <button
          onClick={handleLoopToggle}
          className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition ${
            loop
              ? "bg-sky-500/15 border-sky-500/40 text-sky-700 dark:text-sky-300"
              : "bg-slate-100 dark:bg-slate-800/80 border-slate-200 dark:border-slate-700 text-slate-500 dark:text-slate-400"
          }`}
        >
          <Repeat className="w-3 h-3" />
          <span>{t("recorder.loop")}</span>
        </button>
      </div>

      {isPlayThisArm && playback && (
        <div className="rounded-xl border border-sky-300 dark:border-sky-500/40 bg-sky-50 dark:bg-sky-500/10 p-2.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <div className="font-semibold text-sky-800 dark:text-sky-200 truncate">
              {playback.phase === "approaching"
                ? t("recorder.approaching")
                : playback.phase === "paused"
                  ? t("recorder.paused")
                  : t("recorder.playing", { task: playback.task })}
            </div>
            <div className="flex items-center gap-1 shrink-0">
              {playback.phase === "playing" && (
                <button
                  onClick={() => handlePlaybackControl("pause")}
                  className="p-1 rounded-md bg-white/80 dark:bg-slate-900/70 text-sky-700 dark:text-sky-300 hover:bg-white transition"
                  title={t("recorder.pause")}
                >
                  <Pause className="w-3.5 h-3.5" />
                </button>
              )}
              {playback.phase === "paused" && (
                <button
                  onClick={() => handlePlaybackControl("resume")}
                  className="p-1 rounded-md bg-white/80 dark:bg-slate-900/70 text-emerald-600 dark:text-emerald-300 hover:bg-white transition"
                  title={t("recorder.resume")}
                >
                  <Play className="w-3.5 h-3.5" />
                </button>
              )}
              <button
                onClick={() => handlePlaybackControl("stop")}
                className="p-1 rounded-md bg-red-500/15 text-red-600 dark:text-red-300 hover:bg-red-500/25 transition"
                title={t("recorder.stop")}
              >
                <Square className="w-3.5 h-3.5 fill-current" />
              </button>
            </div>
          </div>
          <div className="h-1.5 w-full rounded-full bg-sky-200 dark:bg-slate-800 overflow-hidden">
            <div
              className="h-full bg-sky-500 transition-all duration-100"
              style={{ width: `${Math.min(100, Math.round(playback.progress * 100))}%` }}
            />
          </div>
          <div className="flex justify-between text-[10px] font-mono text-sky-700/80 dark:text-sky-300/80">
            <span>
              {playback.current_s.toFixed(1)}s / {playback.duration_s.toFixed(1)}s
            </span>
            <span>
              {playback.speed}× {playback.loop ? `· Loop #${playback.loop_count + 1}` : ""}
            </span>
          </div>
        </div>
      )}

      {/* Video Preview Inline Panel */}
      {previewEp && (
        <div className="rounded-xl border border-slate-300 dark:border-slate-700 bg-black overflow-hidden">
          <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 bg-slate-900 text-slate-200 text-[11px]">
            <span className="truncate font-medium">
              #{String(previewEp.episode_index).padStart(3, "0")} · {previewEp.task}
            </span>
            <div className="flex items-center gap-1.5 shrink-0">
              {previewEp.has_wrist_video && previewEp.has_scene_video && (
                <div className="inline-flex rounded bg-slate-800 p-0.5 text-[10px]">
                  <button
                    onClick={() => setPreviewCam("wrist")}
                    className={`px-1.5 py-0.5 rounded transition ${
                      previewCam === "wrist"
                        ? "bg-sky-500 text-slate-950 font-semibold"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    {t("view.tabWrist")}
                  </button>
                  <button
                    onClick={() => setPreviewCam("scene")}
                    className={`px-1.5 py-0.5 rounded transition ${
                      previewCam === "scene"
                        ? "bg-sky-500 text-slate-950 font-semibold"
                        : "text-slate-300 hover:text-white"
                    }`}
                  >
                    {t("view.tabScene")}
                  </button>
                </div>
              )}
              <button
                onClick={() => setPreviewEp(null)}
                className="text-slate-400 hover:text-white transition"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <video
            key={`${previewEp.episode_index}-${previewCam}`}
            src={`/api/recordings/${previewEp.episode_index}/video?camera=${previewCam}`}
            controls
            autoPlay
            className="w-full max-h-52 object-contain bg-black"
          />
        </div>
      )}

      {/* Saved LeRobot Episodes List */}
      {episodes.length > 0 ? (
        <div className="space-y-1.5">
          {episodes.map((ep) => (
            <div
              key={ep.episode_index}
              className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900/60"
            >
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400">
                    #{String(ep.episode_index).padStart(3, "0")}
                  </span>
                  <span className="font-semibold text-slate-800 dark:text-slate-100 truncate">
                    {ep.task}
                  </span>
                  <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-indigo-500/10 text-indigo-600 dark:text-indigo-300 font-mono">
                    {ep.source_mode}
                  </span>
                  {ep.has_video && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-600 dark:text-emerald-300 font-mono">
                      {ep.has_wrist_video && ep.has_scene_video ? "MP4 ×2" : "MP4"}
                    </span>
                  )}
                </div>
                <div className="text-[10px] font-mono text-slate-400 mt-0.5">
                  {ep.duration_s.toFixed(1)}s · {ep.length} frames · Parquet
                </div>
              </div>

              <div className="flex items-center gap-1 shrink-0">
                {ep.has_video && (
                  <button
                    onClick={() => {
                      setPreviewCam(ep.has_wrist_video ? "wrist" : "scene");
                      setPreviewEp(ep);
                    }}
                    title={t("recorder.previewVideo")}
                    className="p-1.5 rounded-md bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-slate-600 dark:text-slate-300 transition"
                  >
                    <Film className="w-3.5 h-3.5" />
                  </button>
                )}
                <button
                  disabled={!arm.connected || isRecAny || isPlayAny || busy || arm.mode === "settling"}
                  onClick={() => handlePlay(ep)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-sky-50 hover:bg-sky-100 dark:bg-sky-500/15 dark:hover:bg-sky-500/25 text-sky-700 dark:text-sky-300 font-semibold transition disabled:opacity-35"
                >
                  <Play className="w-3 h-3" />
                  <span>{t("recorder.replay")}</span>
                </button>
                <button
                  disabled={busy}
                  onClick={() => handleDelete(ep)}
                  title={t("recorder.delete")}
                  className="p-1 rounded-md text-slate-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10 transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-[11px] text-slate-400 dark:text-slate-500 text-center py-2">
          {t("recorder.emptyHint")}
        </div>
      )}
    </div>
  );
}
