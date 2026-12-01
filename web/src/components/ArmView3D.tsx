import { AlertTriangle, ShieldCheck } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import type { SafetyState, TcpState } from "../api/types";

interface Props {
  side: "left" | "right";
  connected: boolean;
  tcp: TcpState | null;
  safety?: SafetyState;
  hasGripper?: boolean;
  gripperOpening?: number;
  dark: boolean;
}

const MESH_LINKS = [
  "base_link",
  "Link1",
  "Link2",
  "Link3",
  "Link4",
  "Link5",
  "Link6",
  "Link7",
] as const;

function makeAxisLabel(text: string, color: string): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.font = "bold 40px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(text, 32, 34);
  const texture = new THREE.CanvasTexture(canvas);
  const mat = new THREE.SpriteMaterial({ map: texture, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(0.055, 0.055, 1);
  return sprite;
}

function createLabeledAxes(length = 0.24): { group: THREE.Group; disposables: Array<{ dispose: () => void }> } {
  const group = new THREE.Group();
  const disposables: Array<{ dispose: () => void }> = [];

  const specs: Array<{ dir: THREE.Vector3; hex: number; css: string; label: string }> = [
    { dir: new THREE.Vector3(1, 0, 0), hex: 0xef4444, css: "#ef4444", label: "X" },
    { dir: new THREE.Vector3(0, 1, 0), hex: 0x22c55e, css: "#22c55e", label: "Y" },
    { dir: new THREE.Vector3(0, 0, 1), hex: 0x3b82f6, css: "#3b82f6", label: "Z" },
  ];

  for (const s of specs) {
    const arrow = new THREE.ArrowHelper(s.dir, new THREE.Vector3(0, 0, 0), length, s.hex, 0.036, 0.018);
    group.add(arrow);
    const label = makeAxisLabel(s.label, s.css);
    label.position.copy(s.dir).multiplyScalar(length + 0.035);
    group.add(label);
    if (label.material.map) disposables.push(label.material.map);
    disposables.push(label.material);
  }
  return { group, disposables };
}

export function ArmView3D({
  side,
  connected,
  tcp,
  safety,
  hasGripper = true,
  gripperOpening = 1.0,
  dark,
}: Props) {
  const { t } = useTranslation();
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const tcpRef = useRef<TcpState | null>(tcp);
  const connectedRef = useRef(connected);
  const openingRef = useRef(gripperOpening);
  const [loadedCount, setLoadedCount] = useState(0);
  const totalMeshes = MESH_LINKS.length + (hasGripper ? 7 : 0);

  tcpRef.current = tcp;
  connectedRef.current = connected;
  openingRef.current = gripperOpening;

  // React to light/dark theme dynamically without reloading STL meshes
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;
    scene.background = new THREE.Color(dark ? "#070b13" : "#f1f5f9");
    if (gridRef.current) {
      scene.remove(gridRef.current);
      gridRef.current.geometry.dispose();
      const mat = gridRef.current.material;
      if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
      else mat.dispose();
      const nextGrid = new THREE.GridHelper(
        1.2,
        12,
        dark ? 0x334155 : 0x94a3b8,
        dark ? 0x1e293b : 0xcbd5e1
      );
      nextGrid.rotation.x = Math.PI / 2;
      scene.add(nextGrid);
      gridRef.current = nextGrid;
    }
  }, [dark]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(dark ? "#070b13" : "#f1f5f9");
    sceneRef.current = scene;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 340;

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, 20);
    camera.up.set(0, 0, 1);
    camera.position.set(0.62, -0.62, 0.5);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 0.22);
    controls.minDistance = 0.2;
    controls.maxDistance = 3.0;
    controls.update();

    // Studio lighting
    scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x334155, 1.05));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(1.6, -1.3, 2.2);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65);
    rimLight.position.set(-1.5, 1.5, 1.0);
    scene.add(rimLight);

    // Floor grid (Z-up) + labeled RGB XYZ coordinate axes at base_link
    const grid = new THREE.GridHelper(
      1.2,
      12,
      dark ? 0x334155 : 0x94a3b8,
      dark ? 0x1e293b : 0xcbd5e1
    );
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    gridRef.current = grid;

    const { group: labeledAxes, disposables: axisDisposables } = createLabeledAxes(0.24);
    scene.add(labeledAxes);

    // TCP orientation triad + amber sphere + green target sphere
    const tcpTriad = new THREE.AxesHelper(0.065);
    scene.add(tcpTriad);

    const tcpMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.009, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0x92400e, roughness: 0.3 })
    );
    scene.add(tcpMarker);

    const targetMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.014, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x22c55e, wireframe: true })
    );
    targetMarker.visible = false;
    scene.add(targetMarker);

    // Load the 8 official arm URDF STL meshes
    const loader = new STLLoader();
    const linkMeshes: Record<string, THREE.Mesh> = {};
    const disposables: Array<{ dispose: () => void }> = [...axisDisposables];
    let cancelled = false;
    setLoadedCount(0);

    const materialFor = (name: string) => {
      if (name === "base_link") {
        return new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.55, roughness: 0.45 });
      }
      if (name === "Link7") {
        return new THREE.MeshStandardMaterial({ color: 0x0ea5e9, metalness: 0.45, roughness: 0.35 });
      }
      const idx = Number(name.replace("Link", "")) || 0;
      const shade = idx % 2 === 0 ? 0xdbe4f0 : 0x94a3b8;
      return new THREE.MeshStandardMaterial({ color: shade, metalness: 0.4, roughness: 0.38 });
    };

    MESH_LINKS.forEach((linkName) => {
      loader.load(
        `/api/meshes/${side}/${linkName}.stl`,
        (geometry) => {
          if (cancelled) {
            geometry.dispose();
            return;
          }
          geometry.computeVertexNormals();
          const mat = materialFor(linkName);
          const mesh = new THREE.Mesh(geometry, mat);
          scene.add(mesh);
          linkMeshes[linkName] = mesh;
          disposables.push(geometry, mat);
          setLoadedCount((c) => c + 1);
        },
        undefined,
        () => setLoadedCount((c) => c + 1)
      );
    });

    // Animated Dex1-1 gripper assembly mounted flush on Link7's -Y flange
    const dex1Root = new THREE.Group();
    const dex1Mount = new THREE.Group();
    dex1Mount.position.set(0, -0.0477, 0);
    dex1Mount.rotation.set(0, 0, Math.PI);
    dex1Root.add(dex1Mount);

    const finger1Group = new THREE.Group();
    finger1Group.position.set(0.04055, 0.0593, 0.0152);
    dex1Mount.add(finger1Group);

    const finger2Group = new THREE.Group();
    finger2Group.position.set(-0.04055, 0.0593, -0.0152);
    dex1Mount.add(finger2Group);

    if (hasGripper) {
      scene.add(dex1Root);
      const dex1Parts: Array<{
        part: string;
        parent: THREE.Group;
        pos: [number, number, number];
        color: number;
      }> = [
        { part: "base_link", parent: dex1Mount, pos: [0, 0, 0], color: 0x334155 },
        { part: "Link1_1", parent: finger1Group, pos: [0, 0, 0], color: 0x94a3b8 },
        { part: "Link1_2", parent: finger1Group, pos: [-0.013, 0.013, 0], color: 0xe2e8f0 },
        { part: "Link1_3", parent: finger1Group, pos: [-0.0155165, 0.038043, -0.001], color: 0x1e293b },
        { part: "Link2_1", parent: finger2Group, pos: [0, 0, 0], color: 0x94a3b8 },
        { part: "Link2_2", parent: finger2Group, pos: [0.013, 0.013, 0], color: 0xe2e8f0 },
        { part: "Link2_3", parent: finger2Group, pos: [0.0155165, 0.038043, 0.001], color: 0x1e293b },
      ];

      dex1Parts.forEach(({ part, parent, pos, color }) => {
        loader.load(
          `/api/meshes/dex1/${part}.stl`,
          (geometry) => {
            if (cancelled) {
              geometry.dispose();
              return;
            }
            geometry.computeVertexNormals();
            const mat = new THREE.MeshStandardMaterial({
              color,
              metalness: 0.4,
              roughness: 0.42,
            });
            const mesh = new THREE.Mesh(geometry, mat);
            mesh.position.set(pos[0], pos[1], pos[2]);
            parent.add(mesh);
            disposables.push(geometry, mat);
            setLoadedCount((c) => c + 1);
          },
          undefined,
          () => setLoadedCount((c) => c + 1)
        );
      });
    }

    const onResize = () => {
      const nw = container.clientWidth || 640;
      const nh = container.clientHeight || 340;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    };
    const ro = new ResizeObserver(onResize);
    ro.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      const curTcp = tcpRef.current;
      const poses = curTcp?.link_poses;
      if (poses) {
        for (const linkName of MESH_LINKS) {
          const mesh = linkMeshes[linkName];
          const p = poses[linkName];
          if (mesh && p && p.length === 7) {
            mesh.position.set(p[0], p[1], p[2]);
            mesh.quaternion.set(p[3], p[4], p[5], p[6]);
          }
        }
        const p7 = poses["Link7"];
        if (hasGripper && p7 && p7.length === 7) {
          dex1Root.position.set(p7[0], p7[1], p7[2]);
          dex1Root.quaternion.set(p7[3], p7[4], p7[5], p7[6]);
          const open = Math.max(0, Math.min(1, openingRef.current));
          const qPrism = 0.0245 - open * 0.0445;
          finger1Group.position.x = 0.04055 - qPrism;
          finger2Group.position.x = -0.04055 + qPrism;
        }
        const ptcp = poses["tcp"];
        if (ptcp && ptcp.length === 7) {
          tcpTriad.visible = true;
          tcpTriad.position.set(ptcp[0], ptcp[1], ptcp[2]);
          tcpTriad.quaternion.set(ptcp[3], ptcp[4], ptcp[5], ptcp[6]);
        } else {
          tcpTriad.visible = false;
        }
      }
      if (curTcp?.xyz_m) {
        tcpMarker.visible = true;
        tcpMarker.position.set(curTcp.xyz_m[0], curTcp.xyz_m[1], curTcp.xyz_m[2]);
      } else {
        tcpMarker.visible = false;
      }
      if (curTcp?.target_xyz_m && connectedRef.current) {
        targetMarker.visible = true;
        targetMarker.position.set(
          curTcp.target_xyz_m[0],
          curTcp.target_xyz_m[1],
          curTcp.target_xyz_m[2]
        );
      } else {
        targetMarker.visible = false;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      controls.dispose();
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
      sceneRef.current = null;
      gridRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [side, hasGripper]);

  const safetyWarnings: string[] = [];
  if (safety?.near_singularity) safetyWarnings.push(t("safety.nearSingularity"));
  if (safety?.floor_clamped) safetyWarnings.push(t("safety.floorGuard"));
  if (safety?.workspace_clamped) safetyWarnings.push(t("safety.workspaceEdge"));
  if (safety?.near_limits?.length) {
    const joints = safety.near_limits.map((l) => `${l.joint}(${l.margin_deg}°)`).join(", ");
    safetyWarnings.push(`${t("safety.nearLimit")}: ${joints}`);
  }

  return (
    <div className="relative w-full h-full min-h-[220px] overflow-hidden">
      <div ref={mountRef} className="w-full h-full" />

      {loadedCount < totalMeshes && (
        <div className="absolute inset-0 flex items-center justify-center bg-slate-950/50 backdrop-blur-[1px] pointer-events-none text-xs text-slate-200">
          {t("view.loadingMesh")} ({loadedCount}/{totalMeshes})
        </div>
      )}

      {/* Top Overlay: Orbit hint + live safety status */}
      <div className="absolute top-2 left-2.5 right-2.5 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <span className="text-[11px] px-2 py-0.5 rounded-md bg-white/85 dark:bg-slate-900/80 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 backdrop-blur">
          {t("view.orbitHint")} · <span className="text-red-500 font-semibold">X</span>{" "}
          <span className="text-emerald-500 font-semibold">Y</span>{" "}
          <span className="text-blue-500 font-semibold">Z</span>
        </span>

        {connected && (
          safetyWarnings.length > 0 ? (
            <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-md bg-amber-500/90 text-slate-950 shadow">
              <AlertTriangle className="w-3 h-3 shrink-0" />
              <span className="truncate max-w-[260px]">{safetyWarnings[0]}</span>
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-[11px] font-medium px-2 py-0.5 rounded-md bg-emerald-500/15 border border-emerald-500/35 text-emerald-700 dark:text-emerald-300 backdrop-blur">
              <ShieldCheck className="w-3 h-3" />
              <span>{t("safety.nominal")}</span>
            </span>
          )
        )}
      </div>

      {/* Bottom Overlay: Live TCP Pose */}
      {tcp && (
        <div className="absolute bottom-2 left-2.5 right-2.5 flex flex-wrap justify-between gap-2 text-[11px] font-mono bg-white/85 dark:bg-slate-900/80 backdrop-blur px-2.5 py-1 rounded-md border border-slate-200 dark:border-slate-800 text-slate-700 dark:text-slate-300 pointer-events-none">
          <span>
            XYZ: ({tcp.xyz_m[0].toFixed(3)}, {tcp.xyz_m[1].toFixed(3)}, {tcp.xyz_m[2].toFixed(3)}) m
          </span>
          <span>
            RPY: ({tcp.rpy_deg[0].toFixed(1)}°, {tcp.rpy_deg[1].toFixed(1)}°, {tcp.rpy_deg[2].toFixed(1)}°)
          </span>
        </div>
      )}
    </div>
  );
}
