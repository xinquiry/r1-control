import { BookmarkPlus, History, MapPin, Play, PowerOff, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { deleteApi, fetchPoses, postApi } from "../api/client";
import type { ArmPoseBook, ArmState, SavedPose } from "../api/types";

interface Props {
  arm: ArmState;
  isMock: boolean;
  onNotify: (msg: string) => void;
}

function formatTcp(pose: SavedPose | null): string {
  if (!pose?.tcp_xyz_m) return "--";
  const [x, y, z] = pose.tcp_xyz_m;
  return `(${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}) m`;
}

function formatTime(ts: number): string {
  if (!ts) return "";
  try {
    return new Date(ts * 1000).toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return "";
  }
}

export function PoseCard({ arm, isMock, onNotify }: Props) {
  const { t } = useTranslation();
  const [book, setBook] = useState<ArmPoseBook>({ last: null, park: null, saved: [] });
  const [newName, setNewName] = useState("");
  const [busy, setBusy] = useState(false);

  const reload = useCallback(async () => {
    try {
      const data = await fetchPoses(arm.name);
      setBook(data);
    } catch {
      // ignore transient network errors
    }
  }, [arm.name]);

  // Refresh pose book on arm switch or after disconnect (when last pose is auto-saved).
  useEffect(() => {
    void reload();
  }, [reload, arm.connected]);

  const confirmRealRestore = (label: string): boolean => {
    if (isMock) return true;
    if (arm.mode === "idle" || arm.mode === "fault") {
      return window.confirm(t("poses.realRestoreConfirm", { name: label }));
    }
    return true;
  };

  const handleRestore = async (
    target: string,
    label: string,
    settleAndDisconnect = false
  ) => {
    if (!confirmRealRestore(label)) return;
    setBusy(true);
    try {
      await postApi(`/api/arms/${arm.name}/poses/restore`, {
        target,
        restore_gripper: true,
        settle_and_disconnect: settleAndDisconnect,
      });
      onNotify(
        settleAndDisconnect
          ? t("poses.parkingAndDisconnecting")
          : t("poses.restoring", { name: label })
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveCustom = async () => {
    const trimmed = newName.trim();
    if (!trimmed) return;
    setBusy(true);
    try {
      const updated = await postApi<ArmPoseBook>(`/api/arms/${arm.name}/poses`, {
        kind: "custom",
        name: trimmed,
      });
      setBook(updated);
      setNewName("");
      onNotify(t("poses.savedOk", { name: trimmed }));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleSavePark = async () => {
    setBusy(true);
    try {
      const updated = await postApi<ArmPoseBook>(`/api/arms/${arm.name}/poses`, {
        kind: "park",
      });
      setBook(updated);
      onNotify(t("poses.parkSaved"));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (target: string) => {
    setBusy(true);
    try {
      const updated = await deleteApi<ArmPoseBook>(
        `/api/arms/${arm.name}/poses/${encodeURIComponent(target)}`
      );
      setBook(updated);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const canAct = arm.connected && !busy && arm.mode !== "settling";

  return (
    <div className="space-y-3 text-xs">
      {/* Quick Built-in Slots: Last Pose & Park Pose */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {/* Auto-saved Last Pose */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-2.5 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-1">
            <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
              <History className="w-3.5 h-3.5 text-sky-500" />
              {t("poses.lastPose")}
            </span>
            {book.last && (
              <span className="text-[10px] font-mono text-slate-400">
                {formatTime(book.last.updated_at)}
              </span>
            )}
          </div>
          <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate">
            {book.last ? formatTcp(book.last) : t("poses.noLastPose")}
          </div>
          <button
            disabled={!canAct || !book.last}
            onClick={() => handleRestore("last", t("poses.lastPose"))}
            className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white dark:text-slate-950 font-semibold transition disabled:opacity-35"
          >
            <Play className="w-3 h-3" />
            <span>{t("poses.restoreLast")}</span>
          </button>
        </div>

        {/* Park Pose + Park & Soft-Land Disconnect */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-2.5 flex flex-col justify-between gap-2">
          <div className="flex items-center justify-between gap-1">
            <span className="inline-flex items-center gap-1.5 font-semibold text-slate-700 dark:text-slate-200">
              <MapPin className="w-3.5 h-3.5 text-amber-500" />
              {t("poses.parkPose")}
            </span>
            <button
              disabled={!canAct}
              onClick={handleSavePark}
              className="text-[11px] font-medium text-sky-600 dark:text-sky-400 hover:underline disabled:opacity-35"
            >
              {t("poses.setCurrentAsPark")}
            </button>
          </div>
          <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate">
            {book.park ? formatTcp(book.park) : t("poses.noParkPose")}
          </div>
          <button
            disabled={!canAct || !book.park}
            onClick={() => handleRestore("park", t("poses.parkPose"), true)}
            className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-700 dark:text-amber-300 font-semibold transition disabled:opacity-35"
          >
            <PowerOff className="w-3 h-3" />
            <span>{t("poses.parkAndDisconnect")}</span>
          </button>
        </div>
      </div>

      {/* Save Custom Named Pose */}
      <div className="flex items-center gap-2">
        <input
          type="text"
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && canAct && newName.trim()) {
              void handleSaveCustom();
            }
          }}
          placeholder={t("poses.namePlaceholder")}
          className="flex-1 min-w-0 px-2.5 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 text-slate-800 dark:text-slate-100 placeholder:text-slate-400 text-xs focus:outline-none focus:ring-1 focus:ring-sky-500"
        />
        <button
          disabled={!canAct || !newName.trim()}
          onClick={handleSaveCustom}
          className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 dark:bg-slate-100 dark:hover:bg-white text-white dark:text-slate-950 font-semibold transition disabled:opacity-35 shrink-0"
        >
          <BookmarkPlus className="w-3.5 h-3.5" />
          <span>{t("poses.saveCurrent")}</span>
        </button>
      </div>

      {/* Custom Saved Bookmarks List */}
      {book.saved.length > 0 ? (
        <div className="space-y-1.5">
          {book.saved.map((p) => (
            <div
              key={p.name}
              className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900/60"
            >
              <div className="min-w-0">
                <div className="font-semibold text-slate-800 dark:text-slate-100 truncate">
                  {p.name}
                </div>
                <div className="text-[10px] font-mono text-slate-400 truncate">
                  {formatTcp(p)}
                </div>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                <button
                  disabled={!canAct}
                  onClick={() => handleRestore(p.name, p.name)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-sky-50 hover:bg-sky-100 dark:bg-sky-500/15 dark:hover:bg-sky-500/25 text-sky-700 dark:text-sky-300 font-semibold transition disabled:opacity-35"
                >
                  <Play className="w-3 h-3" />
                  <span>{t("poses.go")}</span>
                </button>
                <button
                  disabled={busy}
                  onClick={() => handleDelete(p.name)}
                  title={t("poses.delete")}
                  className="p-1 rounded-md text-slate-400 hover:text-red-500 hover:bg-red-50 dark:hover:bg-red-500/10 transition"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <div className="text-[11px] text-slate-400 dark:text-slate-500 text-center py-1">
          {t("poses.emptyHint")}
        </div>
      )}
    </div>
  );
}
