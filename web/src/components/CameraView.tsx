import { Camera, CameraOff, Pause, Play } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { CameraInfo } from "../api/types";

interface Props {
  armName: string;
  camera: CameraInfo | undefined;
}

export function CameraView({ armName, camera }: Props) {
  const { t } = useTranslation();
  const [streaming, setStreaming] = useState(true);
  const [streamKey, setStreamKey] = useState(() => Date.now());

  if (!camera) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 flex items-center justify-center gap-2 text-slate-500 text-sm">
        <CameraOff className="w-4 h-4" />
        <span>{t("view.noCamera")}</span>
      </div>
    );
  }

  const toggle = () => {
    setStreaming((prev) => {
      if (!prev) setStreamKey(Date.now());
      return !prev;
    });
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-950 overflow-hidden">
      <div className="flex items-center justify-between px-3 py-2 bg-slate-900/80 border-b border-slate-800">
        <div className="flex items-center gap-2 text-xs text-slate-300">
          <Camera className="w-3.5 h-3.5 text-sky-400" />
          <span className="font-medium">{t("view.camera")}</span>
          <span className="font-mono text-[11px] text-slate-500">
            {camera.label.replace(/^usb-/, "").replace(/-video-index0$/, "")}
          </span>
        </div>
        <button
          onClick={toggle}
          className="inline-flex items-center gap-1 text-xs px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 transition"
        >
          {streaming ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
          <span>{streaming ? t("view.pause") : t("view.resume")}</span>
        </button>
      </div>

      {streaming && camera.exists ? (
        <img
          src={`/api/cameras/${armName}/stream?t=${streamKey}`}
          alt={`${armName} camera`}
          className="w-full h-[240px] object-cover block bg-black"
        />
      ) : (
        <div className="h-[240px] flex items-center justify-center text-slate-500 text-xs">
          {!camera.exists ? t("fleet.portMissing") : t("view.pause")}
        </div>
      )}
    </div>
  );
}
