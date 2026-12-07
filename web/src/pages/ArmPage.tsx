import {
  AlertTriangle,
  ArrowDownToLine,
  ArrowLeft,
  Bookmark,
  Bot,
  Box,
  Camera,
  Film,
  Gamepad2,
  GripHorizontal,
  Hand,
  Home,
  Keyboard,
  Plug,
  Power,
  RotateCcw,
  ShieldOff,
  Sliders,
  Sparkles,
} from "lucide-react";
import { useState } from "react";
import { GridLayout, type Layout, useContainerWidth } from "react-grid-layout";
import { useTranslation } from "react-i18next";
import { postApi } from "../api/client";
import type {
  ArmState,
  CameraInfo,
  ControlMode,
  HostGamepadState,
  PlaybackState,
  PolicyState,
  RecordingState,
  VlmState,
} from "../api/types";
import { ArmView3D } from "../components/ArmView3D";
import { CameraView, type CameraViewMode } from "../components/CameraView";
import { GripperCard } from "../components/GripperCard";
import { JointControlPanel } from "../components/JointControlPanel";
import { PolicyCard } from "../components/PolicyCard";
import { PoseCard } from "../components/PoseCard";
import { TelemetryBar } from "../components/TelemetryBar";
import { TrajectoryCard } from "../components/TrajectoryCard";
import { VlmAgentCard } from "../components/VlmAgentCard";
import { GamepadPanel } from "../components/teleop/GamepadPanel";
import { KeyboardPanel } from "../components/teleop/KeyboardPanel";

interface Props {
  arm: ArmState;
  isMock: boolean;
  dark: boolean;
  camera: CameraInfo | undefined;
  sceneCamera?: CameraInfo | undefined;
  hostGamepad: HostGamepadState | null;
  recording: RecordingState | null;
  playback: PlaybackState | null;
  policy: PolicyState | null;
  vlm: VlmState | null;
  send: (payload: Record<string, unknown>) => void;
  onBack: () => void;
  onEstop: () => void;
  onNotify: (msg: string) => void;
}

const MODES: Array<Exclude<ControlMode, "disconnected" | "fault" | "settling">> = [
  "idle",
  "hold",
  "cartesian",
  "guide",
  "joint",
];

const LAYOUT_STORAGE_KEY = "r1_workspace_layout_v5";

const DEFAULT_LAYOUT: Layout = [
  { i: "urdf3d", x: 0, y: 0, w: 6, h: 9, minW: 4, minH: 6 },
  { i: "camera", x: 0, y: 9, w: 6, h: 6, minW: 3, minH: 4 },
  { i: "teleop", x: 6, y: 0, w: 6, h: 10, minW: 4, minH: 7 },
  { i: "gripper", x: 6, y: 10, w: 6, h: 5, minW: 4, minH: 4 },
  { i: "policy", x: 0, y: 15, w: 6, h: 8, minW: 4, minH: 7 },
  { i: "trajectory", x: 6, y: 15, w: 6, h: 8, minW: 4, minH: 5 },
  { i: "poses", x: 0, y: 23, w: 5, h: 6, minW: 4, minH: 5 },
  { i: "telemetry", x: 5, y: 23, w: 7, h: 6, minW: 5, minH: 4 },
];

function loadSavedLayout(): Layout {
  try {
    const raw = localStorage.getItem(LAYOUT_STORAGE_KEY);
    if (!raw) return DEFAULT_LAYOUT;
    const parsed = JSON.parse(raw) as Layout;
    if (Array.isArray(parsed) && parsed.length === DEFAULT_LAYOUT.length) {
      return parsed;
    }
  } catch {
    // ignore malformed storage
  }
  return DEFAULT_LAYOUT;
}

function CardShell({
  title,
  icon,
  right,
  bodyClass = "p-3.5 overflow-auto",
  children,
}: {
  title: string;
  icon: React.ReactNode;
  right?: React.ReactNode;
  bodyClass?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="h-full w-full flex flex-col rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 shadow-sm dark:shadow-lg dark:shadow-black/20 overflow-hidden">
      <div className="drag-handle cursor-grab active:cursor-grabbing select-none px-3.5 py-2 border-b border-slate-100 dark:border-slate-800/90 bg-slate-50/80 dark:bg-slate-900 flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-200">
          <GripHorizontal className="w-3.5 h-3.5 text-slate-400" />
          {icon}
          <span>{title}</span>
        </div>
        {right && <div onMouseDown={(e) => e.stopPropagation()}>{right}</div>}
      </div>
      <div className={`flex-1 min-h-0 ${bodyClass}`}>{children}</div>
    </div>
  );
}

export function ArmPage({
  arm,
  isMock,
  dark,
  camera,
  sceneCamera,
  hostGamepad,
  recording,
  playback,
  policy,
  vlm,
  send,
  onBack,
  onEstop,
  onNotify,
}: Props) {
  const { t } = useTranslation();
  const [busy, setBusy] = useState(false);
  const [teleopSource, setTeleopSource] = useState<"keyboard" | "gamepad">("keyboard");
  const [autoMode, setAutoMode] = useState<"vlm" | "vla">("vlm");
  const [camViewMode, setCamViewMode] = useState<CameraViewMode>("wrist");
  const [layout, setLayout] = useState<Layout>(() => loadSavedLayout());
  const { width, containerRef, mounted } = useContainerWidth({ initialWidth: 1200 });

  const handleLayoutChange = (next: Layout) => {
    setLayout(next);
    try {
      localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // ignore storage quota errors
    }
  };

  const resetLayout = () => {
    setLayout(DEFAULT_LAYOUT);
    localStorage.removeItem(LAYOUT_STORAGE_KEY);
    onNotify(t("arm.resetLayout"));
  };

  const handleBack = async () => {
    if (arm.connected) {
      if (!window.confirm(t("arm.backConfirm", { name: arm.name.toUpperCase() }))) {
        return;
      }
      setBusy(true);
      try {
        await postApi(`/api/arms/${arm.name}/disconnect`);
      } catch (err) {
        onNotify(String(err));
      } finally {
        setBusy(false);
      }
    }
    onBack();
  };

  const toggleConnect = async () => {
    setBusy(true);
    try {
      if (arm.connected) {
        await postApi(`/api/arms/${arm.name}/disconnect`);
      } else {
        await postApi(`/api/arms/${arm.name}/connect`);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const switchMode = async (
    mode: Exclude<ControlMode, "disconnected" | "fault" | "settling">
  ) => {
    try {
      await postApi(`/api/arms/${arm.name}/mode`, { mode });
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const goHome = async () => {
    if (!isMock && (arm.mode === "idle" || arm.mode === "fault")) {
      if (!window.confirm(t("poses.realRestoreConfirm", { name: t("arm.home") }))) {
        return;
      }
    }
    try {
      await postApi(`/api/arms/${arm.name}/home`);
      onNotify(t("arm.homing"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const clearFaults = async () => {
    try {
      await postApi(`/api/arms/${arm.name}/clear-faults`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const updateTuning = async (body: {
    speed_scale?: number;
    gravity_comp?: boolean;
    gravity_scale?: number;
    base_yaw_deg?: number;
    operator_yaw_deg?: number;
  }) => {
    try {
      await postApi(`/api/arms/${arm.name}/tuning`, body);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    }
  };

  const hintKey =
    arm.mode === "idle" ||
    arm.mode === "hold" ||
    arm.mode === "cartesian" ||
    arm.mode === "guide" ||
    arm.mode === "joint"
      ? `arm.modeHint.${arm.mode}`
      : null;

  return (
    <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-4 space-y-4">
      {/* Workspace Action Bar */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 shadow-sm p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={handleBack}
            disabled={busy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-xs font-medium text-slate-700 dark:text-slate-200 transition"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>{t("arm.back")}</span>
          </button>

          <div className="flex items-center gap-2">
            <h2 className="text-lg font-bold uppercase text-slate-900 dark:text-slate-100">
              {arm.name}
            </h2>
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
        </div>

        {/* Control Mode Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {MODES.map((m) => {
            const active = arm.mode === m;
            return (
              <button
                key={m}
                disabled={!arm.connected || arm.mode === "settling"}
                onClick={() => switchMode(m)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition disabled:opacity-35 ${
                  active
                    ? m === "idle"
                      ? "bg-slate-700 text-white"
                      : "bg-sky-500 text-white dark:text-slate-950 shadow-sm shadow-sky-500/30"
                    : "bg-slate-100 dark:bg-slate-800/90 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700"
                }`}
              >
                {t(`arm.modes.${m}`)}
              </button>
            );
          })}
        </div>

        {/* Right Controls: Home + Reset Layout + Connect */}
        <div className="flex items-center gap-2">
          <button
            disabled={!arm.connected || busy || arm.mode === "settling"}
            onClick={goHome}
            title={t("arm.homeHint")}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-sky-50 hover:bg-sky-100 dark:bg-sky-500/15 dark:hover:bg-sky-500/25 border border-sky-200 dark:border-sky-500/30 text-xs font-semibold text-sky-700 dark:text-sky-300 transition disabled:opacity-35"
          >
            <Home className="w-3.5 h-3.5" />
            <span>{t("arm.home")}</span>
          </button>

          <button
            onClick={resetLayout}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-100 hover:bg-slate-200 dark:bg-slate-800 dark:hover:bg-slate-700 text-xs font-medium text-slate-600 dark:text-slate-300 transition"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{t("arm.resetLayout")}</span>
          </button>

          <button
            disabled={busy || arm.mode === "settling"}
            onClick={toggleConnect}
            className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition disabled:opacity-60 ${
              arm.connected
                ? "bg-amber-50 dark:bg-slate-800 hover:bg-amber-100 dark:hover:bg-slate-700 text-amber-700 dark:text-amber-300 border border-amber-300 dark:border-amber-500/30"
                : "bg-emerald-600 hover:bg-emerald-500 text-white shadow-sm"
            }`}
          >
            {arm.connected ? <Power className="w-3.5 h-3.5" /> : <Plug className="w-3.5 h-3.5" />}
            <span>
              {arm.mode === "settling"
                ? t("arm.modes.settling")
                : arm.connected
                  ? t("arm.disconnect")
                  : t("arm.connect")}
            </span>
          </button>
        </div>
      </div>

      {/* Settling (Viscous-Damped Soft-Landing) Banner */}
      {arm.mode === "settling" && (
        <div className="rounded-xl border border-amber-300 dark:border-amber-500/50 bg-amber-50 dark:bg-amber-500/10 px-4 py-3 space-y-2 text-sm text-amber-800 dark:text-amber-200">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 font-medium">
              <ArrowDownToLine className="w-4 h-4 text-amber-500 animate-bounce shrink-0" />
              <span>{t("arm.modeHint.settling")}</span>
            </div>
            <span className="font-mono text-xs font-semibold">
              {Math.round((arm.settling_progress ?? 0) * 100)}%
            </span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-amber-200/80 dark:bg-amber-950 overflow-hidden">
            <div
              className="h-full bg-amber-500 transition-all duration-150"
              style={{ width: `${Math.min(100, Math.round((arm.settling_progress ?? 0) * 100))}%` }}
            />
          </div>
        </div>
      )}

      {/* Fault Banner or Active Mode Hint */}
      {arm.fault && (
        <div className="rounded-xl border border-red-300 dark:border-red-500/50 bg-red-50 dark:bg-red-500/10 px-4 py-3 flex items-center justify-between gap-3 text-sm text-red-700 dark:text-red-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-red-500 shrink-0" />
            <span>{arm.fault}</span>
          </div>
          {arm.connected && (
            <button
              onClick={clearFaults}
              className="inline-flex items-center gap-1 text-xs px-3 py-1 rounded-lg bg-red-100 dark:bg-red-500/20 hover:bg-red-200 dark:hover:bg-red-500/30 border border-red-300 dark:border-red-400/40 text-red-800 dark:text-red-100"
            >
              <ShieldOff className="w-3.5 h-3.5" />
              {t("arm.clearFaults")}
            </button>
          )}
        </div>
      )}

      {arm.connected && hintKey && !arm.fault && (
        <div className="text-xs text-slate-500 dark:text-slate-400 px-1">{t(hintKey)}</div>
      )}

      {/* Draggable & Resizable Card Workspace */}
      <div ref={containerRef} className="w-full">
        {mounted && (
          <GridLayout
            width={width}
            layout={layout}
            onLayoutChange={handleLayoutChange}
            gridConfig={{
              cols: 12,
              rowHeight: 40,
              margin: [14, 14],
              containerPadding: [0, 0],
            }}
            dragConfig={{ enabled: true, handle: ".drag-handle" }}
            resizeConfig={{ enabled: true, handles: ["se", "e", "s"] }}
          >
            <div key="urdf3d">
              <CardShell
                title={t("view.urdf3d")}
                icon={<Box className="w-3.5 h-3.5 text-sky-500" />}
                bodyClass="p-0 overflow-hidden"
              >
                <ArmView3D
                  side={arm.side}
                  connected={arm.connected}
                  tcp={arm.tcp}
                  safety={arm.safety}
                  hasGripper={Boolean(arm.gripper?.enabled ?? true)}
                  gripperOpening={arm.gripper?.opening ?? 1.0}
                  dark={dark}
                />
              </CardShell>
            </div>

            <div key="camera">
              <CardShell
                title={
                  camViewMode === "wrist" && isMock ? t("view.virtualWristCam") : t("view.camera")
                }
                icon={<Camera className="w-3.5 h-3.5 text-sky-500" />}
                right={
                  sceneCamera ? (
                    <div className="inline-flex p-0.5 rounded-lg bg-slate-200/70 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                      {(
                        [
                          ["wrist", t("view.tabWrist")],
                          ["scene", t("view.tabScene")],
                          ...(sceneCamera.depth_supported
                            ? ([["depth", t("view.tabDepth")]] as const)
                            : []),
                          ["dual", t("view.tabDual")],
                        ] as const
                      ).map(([mode, label]) => (
                        <button
                          key={mode}
                          onClick={() => setCamViewMode(mode)}
                          className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition ${
                            camViewMode === mode
                              ? "bg-white dark:bg-sky-500 text-slate-900 dark:text-slate-950 shadow-sm"
                              : "text-slate-500 dark:text-slate-400 hover:text-slate-700 dark:hover:text-slate-200"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  ) : undefined
                }
                bodyClass="p-0 overflow-hidden"
              >
                <CameraView
                  armName={arm.name}
                  isMock={isMock}
                  camera={camera}
                  sceneCamera={sceneCamera}
                  viewMode={sceneCamera ? camViewMode : "wrist"}
                  tcp={arm.tcp}
                  gripperOpening={arm.gripper?.opening ?? 1.0}
                  dark={dark}
                />
              </CardShell>
            </div>

            <div key="teleop">
              <CardShell
                title={t("teleop.title")}
                icon={
                  teleopSource === "keyboard" ? (
                    <Keyboard className="w-3.5 h-3.5 text-sky-500" />
                  ) : (
                    <Gamepad2 className="w-3.5 h-3.5 text-sky-500" />
                  )
                }
                right={
                  <div className="inline-flex p-0.5 rounded-lg bg-slate-200/70 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                    <button
                      onClick={() => setTeleopSource("keyboard")}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold transition ${
                        teleopSource === "keyboard"
                          ? "bg-white dark:bg-sky-500 text-slate-900 dark:text-slate-950 shadow-sm"
                          : "text-slate-500 dark:text-slate-400"
                      }`}
                    >
                      <Keyboard className="w-3 h-3" />
                      <span>{t("teleop.keyboard")}</span>
                    </button>
                    <button
                      onClick={() => setTeleopSource("gamepad")}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold transition ${
                        teleopSource === "gamepad"
                          ? "bg-white dark:bg-sky-500 text-slate-900 dark:text-slate-950 shadow-sm"
                          : "text-slate-500 dark:text-slate-400"
                      }`}
                    >
                      <Gamepad2 className="w-3 h-3" />
                      <span>{t("teleop.gamepad")}</span>
                    </button>
                  </div>
                }
              >
                {teleopSource === "keyboard" ? (
                  <KeyboardPanel
                    arm={arm}
                    send={send}
                    onEstop={onEstop}
                    onTuning={updateTuning}
                  />
                ) : (
                  <GamepadPanel
                    arm={arm}
                    hostGamepad={hostGamepad}
                    send={send}
                    onEstop={onEstop}
                    onTuning={updateTuning}
                    onNotify={onNotify}
                  />
                )}
              </CardShell>
            </div>

            <div key="gripper">
              <CardShell
                title={t("gripper.title")}
                icon={<Hand className="w-3.5 h-3.5 text-sky-500" />}
              >
                <GripperCard
                  gripper={arm.gripper}
                  connected={arm.connected}
                  onSetOpening={(opening) => send({ type: "gripper", arm: arm.name, opening })}
                  onSetForce={(force_scale) => send({ type: "gripper", arm: arm.name, force_scale })}
                  onStop={() => send({ type: "gripper", arm: arm.name, stop: true })}
                />
              </CardShell>
            </div>

            <div key="policy">
              <CardShell
                title={autoMode === "vlm" ? t("vlm.title") : t("policy.title")}
                icon={
                  autoMode === "vlm" ? (
                    <Bot className="w-3.5 h-3.5 text-violet-500" />
                  ) : (
                    <Sparkles className="w-3.5 h-3.5 text-indigo-500" />
                  )
                }
                right={
                  <div className="inline-flex p-0.5 rounded-lg bg-slate-200/70 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
                    <button
                      onClick={() => setAutoMode("vlm")}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold transition ${
                        autoMode === "vlm"
                          ? "bg-white dark:bg-violet-500 text-slate-900 dark:text-white shadow-sm"
                          : "text-slate-500 dark:text-slate-400"
                      }`}
                    >
                      <Bot className="w-3 h-3" />
                      <span>VLM · Route 2</span>
                    </button>
                    <button
                      onClick={() => setAutoMode("vla")}
                      className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold transition ${
                        autoMode === "vla"
                          ? "bg-white dark:bg-indigo-500 text-slate-900 dark:text-white shadow-sm"
                          : "text-slate-500 dark:text-slate-400"
                      }`}
                    >
                      <Sparkles className="w-3 h-3" />
                      <span>Pi0.5 VLA</span>
                    </button>
                  </div>
                }
              >
                {autoMode === "vlm" ? (
                  <VlmAgentCard arm={arm} vlm={vlm} policy={policy} onNotify={onNotify} />
                ) : (
                  <PolicyCard arm={arm} policy={policy} onNotify={onNotify} />
                )}
              </CardShell>
            </div>

            <div key="poses">
              <CardShell
                title={t("poses.title")}
                icon={<Bookmark className="w-3.5 h-3.5 text-sky-500" />}
              >
                <PoseCard arm={arm} isMock={isMock} onNotify={onNotify} />
              </CardShell>
            </div>

            <div key="trajectory">
              <CardShell
                title={t("recorder.title")}
                icon={<Film className="w-3.5 h-3.5 text-sky-500" />}
                right={
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-200/80 dark:bg-slate-800 text-slate-500 dark:text-slate-400">
                    LeRobot Parquet
                  </span>
                }
              >
                <TrajectoryCard
                  arm={arm}
                  isMock={isMock}
                  camera={camera}
                  sceneCamera={sceneCamera}
                  recording={recording}
                  playback={playback}
                  onNotify={onNotify}
                />
              </CardShell>
            </div>

            <div key="telemetry">
              <CardShell
                title={t("view.telemetry")}
                icon={<Sliders className="w-3.5 h-3.5 text-sky-500" />}
              >
                <div className="space-y-4">
                  {arm.mode === "joint" && <JointControlPanel arm={arm} send={send} />}
                  <TelemetryBar arm={arm} />
                </div>
              </CardShell>
            </div>
          </GridLayout>
        )}
      </div>
    </div>
  );
}
