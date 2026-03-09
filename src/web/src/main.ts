/**
 * main.ts — App bootstrap for the Tsyganenko Magnetosphere Visualizer
 *
 * Initialises Three.js scene, camera, controls, Earth, lighting, axes,
 * and wires up the control panel to the FastAPI backend.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { createFieldLineManager, FieldLineManager } from './fieldlines';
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
renderer.setSize(canvas.clientWidth, canvas.clientHeight);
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
  500,
);
camera.position.set(18, 8, 12);
camera.lookAt(0, 0, 0);

// ── OrbitControls ─────────────────────────────────────────────────────────────
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 2;
controls.maxDistance = 80;
controls.target.set(0, 0, 0);

// ── Lighting ─────────────────────────────────────────────────────────────────
// Ambient — dim fill
const ambientLight = new THREE.AmbientLight(0x223355, 1.2);
scene.add(ambientLight);

// Directional — from Sun direction (+X in GSM)
const sunLight = new THREE.DirectionalLight(0xfff5e0, 2.0);
sunLight.position.set(20, 5, 3);   // roughly +X (sunward)
scene.add(sunLight);

// Soft back-fill
const backLight = new THREE.DirectionalLight(0x112244, 0.4);
backLight.position.set(-10, -5, -5);
scene.add(backLight);

// ── Earth ─────────────────────────────────────────────────────────────────────
function buildEarth(): THREE.Group {
  const group = new THREE.Group();

  // Solid sphere — ocean blue
  const sphereGeo = new THREE.SphereGeometry(1, 64, 64);
  const sphereMat = new THREE.MeshPhongMaterial({
    color: 0x1a4a8a,
    emissive: 0x061428,
    shininess: 60,
    specular: 0x224488,
  });
  const sphere = new THREE.Mesh(sphereGeo, sphereMat);
  group.add(sphere);

  // Wireframe overlay — simulates continent outlines
  const wireGeo = new THREE.SphereGeometry(1.002, 24, 16);
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x2a8a3a,
    wireframe: true,
    transparent: true,
    opacity: 0.18,
  });
  group.add(new THREE.Mesh(wireGeo, wireMat));

  // Thin atmosphere glow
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

const earth = buildEarth();
scene.add(earth);

// ── Axis helpers ──────────────────────────────────────────────────────────────
// Custom labelled axes (X=red sunward, Y=green duskward, Z=blue northward)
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

    // Cone arrowhead
    const coneGeo = new THREE.ConeGeometry(0.08, 0.3, 8);
    const coneMat = new THREE.MeshBasicMaterial({ color: ax.color });
    const cone = new THREE.Mesh(coneGeo, coneMat);
    cone.position.copy(ax.dir.clone().multiplyScalar(length));
    // Rotate cone to point along axis direction
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ax.dir);
    group.add(cone);
  }

  return group;
}

scene.add(buildAxes(6));

// ── Magnetopause surface (Shue et al. 1998 approximation) ────────────────────
function buildMagnetopause(r0 = 10.5, alpha = 0.58): THREE.Mesh {
  // Parametric surface: R(θ) = r0 * (2/(1+cos θ))^alpha
  // θ ∈ [0, π], φ ∈ [0, 2π]
  const thetaSegs = 40;
  const phiSegs = 40;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let it = 0; it <= thetaSegs; it++) {
    const theta = (it / thetaSegs) * Math.PI;
    const R = r0 * Math.pow(2 / (1 + Math.cos(theta)), alpha);
    for (let ip = 0; ip <= phiSegs; ip++) {
      const phi = (ip / phiSegs) * 2 * Math.PI;
      // GSM: x = R cos θ, y = R sin θ cos φ, z = R sin θ sin φ
      positions.push(
        R * Math.cos(theta),
        R * Math.sin(theta) * Math.cos(phi),
        R * Math.sin(theta) * Math.sin(phi),
      );
    }
  }

  for (let it = 0; it < thetaSegs; it++) {
    for (let ip = 0; ip < phiSegs; ip++) {
      const a = it * (phiSegs + 1) + ip;
      const b = a + phiSegs + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const mat = new THREE.MeshBasicMaterial({
    color: 0x4488cc,
    transparent: true,
    opacity: 0.06,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  return new THREE.Mesh(geo, mat);
}

const magnetopause = buildMagnetopause();
scene.add(magnetopause);

// Magnetopause wireframe
const mpWireMat = new THREE.MeshBasicMaterial({
  color: 0x336699,
  wireframe: true,
  transparent: true,
  opacity: 0.08,
});
scene.add(new THREE.Mesh(magnetopause.geometry, mpWireMat));

// ── Bow shock surface ─────────────────────────────────────────────────────────
function buildBowShock(r0 = 14.0, alpha = 0.81): THREE.Mesh {
  const thetaSegs = 36;
  const phiSegs = 36;
  const positions: number[] = [];
  const indices: number[] = [];

  for (let it = 0; it <= thetaSegs; it++) {
    const theta = (it / thetaSegs) * Math.PI;
    const R = r0 * Math.pow(2 / (1 + Math.cos(theta)), alpha);
    for (let ip = 0; ip <= phiSegs; ip++) {
      const phi = (ip / phiSegs) * 2 * Math.PI;
      positions.push(
        R * Math.cos(theta),
        R * Math.sin(theta) * Math.cos(phi),
        R * Math.sin(theta) * Math.sin(phi),
      );
    }
  }

  for (let it = 0; it < thetaSegs; it++) {
    for (let ip = 0; ip < phiSegs; ip++) {
      const a = it * (phiSegs + 1) + ip;
      const b = a + phiSegs + 1;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const mat = new THREE.MeshBasicMaterial({
    color: 0xffaa33,
    transparent: true,
    opacity: 0.04,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  return new THREE.Mesh(geo, mat);
}

const bowShock = buildBowShock();
scene.add(bowShock);

// ── Field line manager ────────────────────────────────────────────────────────
const fieldLineManager: FieldLineManager = createFieldLineManager(scene);

// ── Resize handler ────────────────────────────────────────────────────────────
function onResize() {
  const container = canvas.parentElement!;
  const w = container.clientWidth;
  const h = container.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

window.addEventListener('resize', onResize);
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

// ── Render loop ───────────────────────────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);
  controls.update();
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

// ── API fetch ─────────────────────────────────────────────────────────────────
export interface TraceParams {
  pdyn: number;
  dst: number;
  imf_bz: number;
  imf_by: number;
  datetime: string;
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

export async function fetchTrace(params: TraceParams): Promise<TraceResult | null> {
  const url = new URL(`${BACKEND_URL}/api/trace`);
  Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, String(v)));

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

// ── Update magnetopause size based on Pdyn ────────────────────────────────────
export function updateMagnetopauseSize(pdyn: number) {
  // Shue et al. 1998: r0 = (11.4 + 0.013*Bz) * Pdyn^(-1/6.6)
  // Simplified: r0 ≈ 11.4 * Pdyn^(-1/6.6)
  const r0 = 11.4 * Math.pow(pdyn, -1 / 6.6);
  const alpha = 0.58;

  // Rebuild magnetopause geometry
  const newMp = buildMagnetopause(r0, alpha);
  magnetopause.geometry.dispose();
  magnetopause.geometry = newMp.geometry;
}

// ── Wire up controls ──────────────────────────────────────────────────────────
initControls({
  fetchTrace,
  fetchRealtimeParams,
  fieldLineManager,
  showLoading,
  hideLoading,
  updateMagnetopauseSize,
});
