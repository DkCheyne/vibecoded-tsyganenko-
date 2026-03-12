/**
 * main.ts — App bootstrap for the Tsyganenko Magnetosphere Visualizer
 *
 * Initialises Three.js scene, camera, controls, Earth, lighting, axes,
 * overlay layers, and wires up the control panel to the FastAPI backend.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { createFieldLineManager, FieldLineManager } from './fieldlines';
import {
  createMagnetopause,
  createBowShock,
  createCurrentSheet,
  createSolarWind,
  createEquatorialPlane,
  createPolarCaps,
  createConvection,
  createPlasmasphere,
  createDstTimeline,
  type MagnetopauseOverlay,
  type BowShockOverlay,
  type CurrentSheetOverlay,
  type SolarWindOverlay,
  type EquatorialPlaneOverlay,
  type PolarCapOverlay,
  type ConvectionOverlay,
  type PlasmasphereOverlay,
  type DstTimelineOverlay,
} from './overlays';
import { initControls } from './controls';

// ── Constants ────────────────────────────────────────────────────────────────
const BACKEND_URL = 'http://localhost:8000';

// ── DOM refs ─────────────────────────────────────────────────────────────────
const canvas = document.getElementById('three-canvas') as HTMLCanvasElement;
const fpsCounter = document.getElementById('fps-counter') as HTMLElement;
const loadingOverlay = document.getElementById('loading-overlay') as HTMLElement;

// ── Renderer ─────────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: false,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x0a0a0f, 1);
renderer.shadowMap.enabled = false;

// ── Scene ────────────────────────────────────────────────────────────────────
const scene = new THREE.Scene();

// Subtle star-field background
(function addStarField() {
  const count = 3000;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count * 3; i++) {
    positions[i] = (Math.random() - 0.5) * 200;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.PointsMaterial({
    color: 0xffffff,
    size: 0.12,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.6,
  });
  scene.add(new THREE.Points(geo, mat));
})();

// ── Camera ───────────────────────────────────────────────────────────────────
const camera = new THREE.PerspectiveCamera(
  45,
  canvas.clientWidth / canvas.clientHeight,
  0.01,
  1000,
);
camera.position.set(18, 8, 12);
camera.lookAt(0, 0, 0);

// ── OrbitControls ─────────────────────────────────────────────────────────────
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 1.5;
controls.maxDistance = 300;
controls.target.set(0, 0, 0);

// ── Lighting ─────────────────────────────────────────────────────────────────
const ambientLight = new THREE.AmbientLight(0x223355, 1.2);
scene.add(ambientLight);

const sunLight = new THREE.DirectionalLight(0xfff5e0, 2.0);
sunLight.position.set(20, 5, 3);
scene.add(sunLight);

const backLight = new THREE.DirectionalLight(0x112244, 0.4);
backLight.position.set(-10, -5, -5);
scene.add(backLight);

// ── Earth ─────────────────────────────────────────────────────────────────────
function buildEarth(): THREE.Group {
  const group = new THREE.Group();

  const sphereGeo = new THREE.SphereGeometry(1, 64, 64);
  const sphereMat = new THREE.MeshPhongMaterial({
    color: 0x1a4a8a,
    emissive: 0x061428,
    shininess: 60,
    specular: 0x224488,
  });
  group.add(new THREE.Mesh(sphereGeo, sphereMat));

  const wireGeo = new THREE.SphereGeometry(1.002, 24, 16);
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x2a8a3a,
    wireframe: true,
    transparent: true,
    opacity: 0.18,
  });
  group.add(new THREE.Mesh(wireGeo, wireMat));

  const atmGeo = new THREE.SphereGeometry(1.06, 32, 32);
  const atmMat = new THREE.MeshPhongMaterial({
    color: 0x3399ff,
    transparent: true,
    opacity: 0.07,
    side: THREE.BackSide,
  });
  group.add(new THREE.Mesh(atmGeo, atmMat));

  return group;
}

scene.add(buildEarth());

// ── Axis helpers ──────────────────────────────────────────────────────────────
function buildAxes(length = 5): THREE.Group {
  const group = new THREE.Group();

  const axes: Array<{ dir: THREE.Vector3; color: number; label: string }> = [
    { dir: new THREE.Vector3(1, 0, 0), color: 0xff3333, label: '+X (Sun)' },
    { dir: new THREE.Vector3(0, 1, 0), color: 0x33ff33, label: '+Y (Dusk)' },
    { dir: new THREE.Vector3(0, 0, 1), color: 0x3366ff, label: '+Z (North)' },
  ];

  for (const ax of axes) {
    const points = [new THREE.Vector3(0, 0, 0), ax.dir.clone().multiplyScalar(length)];
    const geo = new THREE.BufferGeometry().setFromPoints(points);
    const mat = new THREE.LineBasicMaterial({ color: ax.color, linewidth: 2 });
    group.add(new THREE.Line(geo, mat));

    const coneGeo = new THREE.ConeGeometry(0.08, 0.3, 8);
    const coneMat = new THREE.MeshBasicMaterial({ color: ax.color });
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.position.copy(ax.dir.clone().multiplyScalar(length));
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax.dir);
    group.add(cone);
  }

  return group;
}

scene.add(buildAxes(6));

// ── Overlay layers ───────────────────────────────────────────────────────────
const magnetopause: MagnetopauseOverlay = createMagnetopause();
scene.add(magnetopause.group);

const bowShock: BowShockOverlay = createBowShock();
scene.add(bowShock.group);

const currentSheet: CurrentSheetOverlay = createCurrentSheet();
scene.add(currentSheet.group);
currentSheet.setVisible(false); // off by default

const solarWind: SolarWindOverlay = createSolarWind();
scene.add(solarWind.group);
solarWind.setVisible(false); // off by default

const equatorialPlane: EquatorialPlaneOverlay = createEquatorialPlane();
scene.add(equatorialPlane.group);
equatorialPlane.setVisible(false); // off by default

const polarCaps: PolarCapOverlay = createPolarCaps();
scene.add(polarCaps.group);
polarCaps.setVisible(false);

const convection: ConvectionOverlay = createConvection();
scene.add(convection.group);
convection.setVisible(false);

const plasmasphere: PlasmasphereOverlay = createPlasmasphere();
scene.add(plasmasphere.group);
plasmasphere.setVisible(false);

const dstTimeline: DstTimelineOverlay = createDstTimeline();
document.getElementById('canvas-container')!.appendChild(dstTimeline.canvas);

// ── Field line manager ────────────────────────────────────────────────────────
const fieldLineManager: FieldLineManager = createFieldLineManager(scene);

// ── Resize handler ────────────────────────────────────────────────────────────
function onResize() {
  const container = canvas.parentElement!;
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w === 0 || h === 0) return;
  renderer.setSize(w, h, false);
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  camera.aspect = w / h;
  camera.updateProjectionMatrix();

  // Resize Dst timeline canvas to match container width
  dstTimeline.canvas.width = Math.min(w - 40, 700);
}

window.addEventListener('resize', onResize);
new ResizeObserver(onResize).observe(canvas.parentElement!);
onResize();

// ── FPS tracking ──────────────────────────────────────────────────────────────
let frameCount = 0;
let lastFpsTime = performance.now();

function updateFps() {
  frameCount++;
  const now = performance.now();
  const elapsed = now - lastFpsTime;
  if (elapsed >= 500) {
    const fps = (frameCount / elapsed) * 1000;
    fpsCounter.textContent = `${fps.toFixed(0)} FPS`;
    frameCount = 0;
    lastFpsTime = now;
  }
}

// ── Clock for animation ──────────────────────────────────────────────────────
const clock = new THREE.Clock();

// ── Render loop ───────────────────────────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  controls.update();
  solarWind.animate(dt);
  convection.animate(dt);
  renderer.render(scene, camera);
  updateFps();
}

animate();

// ── Loading helpers ───────────────────────────────────────────────────────────
export function showLoading() {
  loadingOverlay.classList.add('visible');
}

export function hideLoading() {
  loadingOverlay.classList.remove('visible');
}

// ── API types and fetch ───────────────────────────────────────────────────────
export interface TraceParams {
  pdyn: number;
  dst: number;
  imf_bz: number;
  imf_by: number;
  datetime: string;
  n_lines?: number;
}

export interface TraceResult {
  field_lines: Array<{
    points: Array<[number, number, number]>;
    closed: boolean;
  }>;
  tilt_deg: number;
  n_closed: number;
  n_open: number;
}

export async function fetchTrace(params: TraceParams & { seed_preset?: string }): Promise<TraceResult | null> {
  const url = new URL(`${BACKEND_URL}/api/trace`);
  Object.entries(params).forEach(([k, v]) => { if (v !== undefined) url.searchParams.set(k, String(v)); });

  try {
    const resp = await fetch(url.toString(), {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}: ${resp.statusText}`);
    }
    return (await resp.json()) as TraceResult;
  } catch (err) {
    console.error('[fetchTrace] error:', err);
    return null;
  }
}

export async function fetchRealtimeParams(): Promise<Partial<TraceParams> | null> {
  try {
    const resp = await fetch(`${BACKEND_URL}/api/params`, {
      headers: { Accept: 'application/json' },
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return (await resp.json()) as Partial<TraceParams>;
  } catch (err) {
    console.error('[fetchRealtimeParams] error:', err);
    return null;
  }
}

// ── Overlay accessors for controls ───────────────────────────────────────────
export const overlays = {
  magnetopause,
  bowShock,
  currentSheet,
  solarWind,
  equatorialPlane,
  polarCaps,
  convection,
  plasmasphere,
  dstTimeline,
};

// ── Imperative render (for MP4 export) ────────────────────────────────────────
export function forceRender() {
  controls.update();
  solarWind.animate(0);
  convection.animate(0);
  renderer.render(scene, camera);
}

export function getCanvas(): HTMLCanvasElement {
  return canvas;
}

// ── Camera control for presets ────────────────────────────────────────────────
const cameraControl = {
  setView(position: [number, number, number], target?: [number, number, number]) {
    camera.position.set(...position);
    const t = target ?? [0, 0, 0];
    controls.target.set(...(t as [number, number, number]));
    controls.update();
  },
};

// ── Wire up controls ──────────────────────────────────────────────────────────
initControls({
  fetchTrace,
  fetchRealtimeParams,
  fieldLineManager,
  showLoading,
  hideLoading,
  overlays,
  getCanvas: () => canvas,
  forceRender,
  camera: cameraControl,
});
