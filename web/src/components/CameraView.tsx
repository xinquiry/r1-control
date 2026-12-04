import { CameraOff, Pause, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import * as THREE from "three";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import type { CameraInfo, TcpState } from "../api/types";

export type CameraViewMode = "wrist" | "scene" | "depth" | "dual";

interface Props {
  armName: string;
  isMock: boolean;
  camera: CameraInfo | undefined;
  sceneCamera?: CameraInfo | undefined;
  viewMode?: CameraViewMode;
  tcp: TcpState | null;
  gripperOpening: number;
  dark: boolean;
}

/**
 * In Simulation mode, renders a realistic Eye-in-Hand wrist camera view mounted on
 * the Dex1-1 gripper looking forward between the two animated fingers onto the table.
 */
function VirtualWristCamera({
  tcp,
  gripperOpening,
  dark,
}: {
  tcp: TcpState | null;
  gripperOpening: number;
  dark: boolean;
}) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const tcpRef = useRef(tcp);
  const openingRef = useRef(gripperOpening);
  const sceneRef = useRef<THREE.Scene | null>(null);

  tcpRef.current = tcp;
  openingRef.current = gripperOpening;

  useEffect(() => {
    if (sceneRef.current) {
      sceneRef.current.background = new THREE.Color(dark ? "#0b1120" : "#e2e8f0");
    }
  }, [dark]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(dark ? "#0b1120" : "#e2e8f0");
    sceneRef.current = scene;

    const w = container.clientWidth || 480;
    const h = container.clientHeight || 220;
    const cam = new THREE.PerspectiveCamera(68, w / h, 0.01, 10);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    scene.add(new THREE.HemisphereLight(0xf0f9ff, 0x334155, 1.1));
    const light = new THREE.DirectionalLight(0xffffff, 1.2);
    light.position.set(1.2, -1.2, 2.0);
    scene.add(light);

    // Table surface & grid + sample target cubes so the wrist POV gives clear depth cues
    const grid = new THREE.GridHelper(1.6, 16, 0x64748b, 0x334155);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    scene.add(new THREE.AxesHelper(0.15));

    const propGeo = new THREE.BoxGeometry(0.05, 0.05, 0.05);
    const propMat = new THREE.MeshStandardMaterial({ color: 0x0ea5e9, roughness: 0.4 });
    const prop = new THREE.Mesh(propGeo, propMat);
    prop.position.set(0.5, 0.0, 0.025);
    scene.add(prop);

    // Wrist-mounted Dex1 fingers + eye-in-hand camera rig
    const link7Rig = new THREE.Group();
    scene.add(link7Rig);

    const dex1Mount = new THREE.Group();
    dex1Mount.position.set(0, -0.0477, 0);
    dex1Mount.rotation.set(0, 0, Math.PI);
    link7Rig.add(dex1Mount);

    // Camera sits on the side/top of the Dex1 body looking forward along +Y (between fingers)
    cam.position.set(0, 0.015, 0.075);
    cam.up.set(0, 0, 1);
    cam.lookAt(0, 0.28, -0.01);
    dex1Mount.add(cam);

    const f1 = new THREE.Group();
    f1.position.set(0.04055, 0.0593, 0.0152);
    dex1Mount.add(f1);

    const f2 = new THREE.Group();
    f2.position.set(-0.04055, 0.0593, -0.0152);
    dex1Mount.add(f2);

    const loader = new STLLoader();
    const disposables: Array<{ dispose: () => void }> = [propGeo, propMat];
    let cancelled = false;
    const parts: Array<{ part: string; parent: THREE.Group; pos: [number, number, number]; color: number }> = [
      { part: "Link1_2", parent: f1, pos: [-0.013, 0.013, 0], color: 0xe2e8f0 },
      { part: "Link1_3", parent: f1, pos: [-0.0155165, 0.038043, -0.001], color: 0x1e293b },
      { part: "Link2_2", parent: f2, pos: [0.013, 0.013, 0], color: 0xe2e8f0 },
      { part: "Link2_3", parent: f2, pos: [0.0155165, 0.038043, 0.001], color: 0x1e293b },
    ];
    parts.forEach(({ part, parent, pos, color }) => {
      loader.load(`/api/meshes/dex1/${part}.stl`, (geo) => {
        if (cancelled) {
          geo.dispose();
          return;
        }
        geo.computeVertexNormals();
        const mat = new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.45 });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.position.set(pos[0], pos[1], pos[2]);
        parent.add(mesh);
        disposables.push(geo, mat);
      });
    });

    const ro = new ResizeObserver(() => {
      const nw = container.clientWidth || 480;
      const nh = container.clientHeight || 220;
      cam.aspect = nw / nh;
      cam.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    ro.observe(container);

    let rafId = 0;
    const render = () => {
      rafId = window.requestAnimationFrame(render);
      const p7 = tcpRef.current?.link_poses?.["Link7"];
      if (p7 && p7.length === 7) {
        link7Rig.position.set(p7[0], p7[1], p7[2]);
        link7Rig.quaternion.set(p7[3], p7[4], p7[5], p7[6]);
      }
      const open = Math.max(0, Math.min(1, openingRef.current));
      const qPrism = 0.0245 - open * 0.0445;
      f1.position.x = 0.04055 - qPrism;
      f2.position.x = -0.04055 + qPrism;
      renderer.render(scene, cam);
    };
    render();

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
      sceneRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return <div ref={mountRef} className="w-full h-full min-h-[160px]" />;
}

function MjpegPane({
  src,
  alt,
  badge,
  available,
  missingText,
  streaming,
  onToggle,
}: {
  src: string;
  alt: string;
  badge: string;
  available: boolean;
  missingText: string;
  streaming: boolean;
  onToggle?: () => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="relative w-full h-full min-h-[160px] bg-black overflow-hidden">
      {streaming && available ? (
        <img src={src} alt={alt} className="w-full h-full object-cover block" />
      ) : (
        <div className="w-full h-full flex items-center justify-center text-slate-400 text-xs px-3 text-center">
          {!available ? missingText : t("view.pause")}
        </div>
      )}

      <div className="absolute top-2 left-2.5 right-2.5 flex items-center justify-between gap-2">
        <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-black/60 text-slate-200 backdrop-blur truncate max-w-[70%]">
          {badge}
        </span>
        {onToggle && (
          <button
            onClick={onToggle}
            className="inline-flex items-center gap-1 text-[11px] px-2.5 py-1 rounded-md bg-black/65 hover:bg-black/80 text-white backdrop-blur transition shrink-0"
          >
            {streaming ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            <span>{streaming ? t("view.pause") : t("view.resume")}</span>
          </button>
        )}
      </div>
    </div>
  );
}

export function CameraView({
  armName,
  isMock,
  camera,
  sceneCamera,
  viewMode = "wrist",
  tcp,
  gripperOpening,
  dark,
}: Props) {
  const { t } = useTranslation();
  const [streaming, setStreaming] = useState(true);
  const [streamKey, setStreamKey] = useState(() => Date.now());

  const toggle = () => {
    setStreaming((prev) => {
      if (!prev) setStreamKey(Date.now());
      return !prev;
    });
  };

  const renderWrist = (compact = false) => {
    if (isMock) {
      return (
        <div className="relative w-full h-full min-h-[160px] overflow-hidden">
          <VirtualWristCamera tcp={tcp} gripperOpening={gripperOpening} dark={dark} />
          <span className="absolute top-2 left-2.5 text-[11px] px-2 py-0.5 rounded-md bg-white/80 dark:bg-slate-900/80 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 backdrop-blur pointer-events-none">
            {t("view.virtualWristCam")}
          </span>
        </div>
      );
    }
    if (!camera) {
      return (
        <div className="w-full h-full min-h-[160px] flex items-center justify-center gap-2 text-slate-500 text-xs">
          <CameraOff className="w-4 h-4" />
          <span>{t("view.noCamera")}</span>
        </div>
      );
    }
    return (
      <MjpegPane
        src={`/api/cameras/${armName}/stream?t=${streamKey}`}
        alt={`${armName} wrist camera`}
        badge={camera.label.replace(/^usb-/, "").replace(/-video-index0$/, "")}
        available={camera.exists}
        missingText={t("fleet.portMissing")}
        streaming={streaming}
        onToggle={compact ? undefined : toggle}
      />
    );
  };

  if (viewMode === "scene") {
    if (!sceneCamera) {
      return (
        <div className="w-full h-full min-h-[180px] flex items-center justify-center gap-2 text-slate-500 text-xs">
          <CameraOff className="w-4 h-4" />
          <span>{t("view.noSceneCamera")}</span>
        </div>
      );
    }
    return (
      <MjpegPane
        src={`/api/cameras/${sceneCamera.name}/stream?t=${streamKey}`}
        alt={`${sceneCamera.label} scene RGB`}
        badge={`${sceneCamera.label} · RGB`}
        available={sceneCamera.exists}
        missingText={sceneCamera.error || t("view.noSceneCamera")}
        streaming={streaming}
        onToggle={toggle}
      />
    );
  }

  if (viewMode === "depth") {
    if (!sceneCamera || !sceneCamera.depth_supported) {
      return (
        <div className="w-full h-full min-h-[180px] flex items-center justify-center gap-2 text-slate-500 text-xs">
          <CameraOff className="w-4 h-4" />
          <span>{sceneCamera?.depth_error || t("view.depthUnavailable")}</span>
        </div>
      );
    }
    return (
      <MjpegPane
        src={`/api/cameras/${sceneCamera.name}/depth/stream?t=${streamKey}`}
        alt={`${sceneCamera.label} depth`}
        badge={`${sceneCamera.label} · Depth (Z16)`}
        available={Boolean(sceneCamera.depth_exists)}
        missingText={sceneCamera.depth_error || t("view.depthUnavailable")}
        streaming={streaming}
        onToggle={toggle}
      />
    );
  }

  if (viewMode === "dual" && sceneCamera) {
    const showSceneRgb = sceneCamera.exists;
    return (
      <div className="w-full h-full min-h-[180px] grid grid-cols-2 divide-x divide-slate-200 dark:divide-slate-800 bg-black">
        <div className="min-w-0 h-full">{renderWrist(true)}</div>
        <div className="min-w-0 h-full">
          <MjpegPane
            src={
              showSceneRgb
                ? `/api/cameras/${sceneCamera.name}/stream?t=${streamKey}`
                : `/api/cameras/${sceneCamera.name}/depth/stream?t=${streamKey}`
            }
            alt={`${sceneCamera.label} scene`}
            badge={showSceneRgb ? `${sceneCamera.label} · RGB` : `${sceneCamera.label} · Depth`}
            available={showSceneRgb ? sceneCamera.exists : Boolean(sceneCamera.depth_exists)}
            missingText={t("view.noSceneCamera")}
            streaming={streaming}
            onToggle={toggle}
          />
        </div>
      </div>
    );
  }

  return renderWrist(false);
}
