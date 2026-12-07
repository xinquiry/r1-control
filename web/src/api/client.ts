import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ArmPoseBook,
  ArmState,
  CameraInfo,
  EpisodeMeta,
  HostGamepadState,
  PlaybackState,
  PolicyState,
  RecordingState,
  VlmState,
} from "./types";

export async function postApi<T = unknown>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || res.statusText);
  }
  return data as T;
}

export async function deleteApi<T = unknown>(path: string): Promise<T> {
  const res = await fetch(path, { method: "DELETE" });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || res.statusText);
  }
  return data as T;
}

export async function fetchPoses(armName: string): Promise<ArmPoseBook> {
  const res = await fetch(`/api/arms/${armName}/poses`);
  if (!res.ok) return { last: null, saved: [] };
  return (await res.json()) as ArmPoseBook;
}

export async function fetchRecordings(armName?: string): Promise<{
  root: string;
  episodes: EpisodeMeta[];
  recording: RecordingState;
  playback: PlaybackState;
}> {
  const qs = armName ? `?arm=${encodeURIComponent(armName)}` : "";
  const res = await fetch(`/api/recordings${qs}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch recordings (${res.status})`);
  }
  return await res.json();
}

export async function fetchCameras(): Promise<Record<string, CameraInfo>> {
  const res = await fetch("/api/cameras");
  if (!res.ok) return {};
  const data = await res.json();
  return (data.cameras || {}) as Record<string, CameraInfo>;
}

export function useRobotSocket() {
  const [arms, setArms] = useState<Record<string, ArmState>>({});
  const [hostGamepad, setHostGamepad] = useState<HostGamepadState | null>(null);
  const [recording, setRecording] = useState<RecordingState | null>(null);
  const [playback, setPlayback] = useState<PlaybackState | null>(null);
  const [policy, setPolicy] = useState<PolicyState | null>(null);
  const [vlm, setVlm] = useState<VlmState | null>(null);
  const [isMock, setIsMock] = useState<boolean>(true);
  const [nativeAvailable, setNativeAvailable] = useState<boolean>(false);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;

    const connect = () => {
      if (!alive) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${window.location.host}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        if (alive) setWsConnected(true);
      };
      ws.onclose = () => {
        if (!alive) return;
        setWsConnected(false);
        timer = window.setTimeout(connect, 1000);
      };
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state") {
            setIsMock(Boolean(msg.mock));
            if (typeof msg.native_available === "boolean") {
              setNativeAvailable(msg.native_available);
            }
            setArms(msg.arms || {});
            if (msg.host_gamepad) setHostGamepad(msg.host_gamepad as HostGamepadState);
            if (msg.recording) setRecording(msg.recording as RecordingState);
            if (msg.playback) setPlayback(msg.playback as PlaybackState);
            if (msg.policy) setPolicy(msg.policy as PolicyState);
            if (msg.vlm) setVlm(msg.vlm as VlmState);
          }
        } catch {
          // ignore malformed frames
        }
      };
    };

    connect();
    return () => {
      alive = false;
      if (timer !== undefined) window.clearTimeout(timer);
      wsRef.current?.close();
    };
  }, []);

  const send = useCallback((payload: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  return { arms, hostGamepad, recording, playback, policy, vlm, isMock, nativeAvailable, wsConnected, send };
}
