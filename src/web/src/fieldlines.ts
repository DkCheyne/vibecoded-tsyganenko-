/**
 * fieldlines.ts — Field line rendering for the magnetosphere visualizer.
 *
 * Accepts an array of field line descriptors and renders them as THREE.Line
 * objects.  Supports two colour modes:
 *   - Topology: closed = blue, open = red
 *   - L-shell:  gradient from inner (blue) through green/yellow to outer (red)
 *
 * Uses BufferGeometry for efficient GPU upload.  All old lines are disposed
 * before drawing new ones to avoid memory leaks.
 */

import * as THREE from 'three';

// ── Types ─────────────────────────────────────────────────────────────────────

export interface FieldLine {
  points: Array<[number, number, number]>;
  closed: boolean;
}

export type ColorMode = 'topology' | 'lshell' | 'fieldstrength';

export interface FieldLineManager {
  update(lines: FieldLine[]): void;
  clear(): void;
  setColorMode(mode: ColorMode): void;
  getColorMode(): ColorMode;
  group: THREE.Group;
}

// ── L-shell colour ramp ──────────────────────────────────────────────────────

function lshellColor(L: number): THREE.Color {
  // L ranges from ~1 (surface) to ~20+ (outer magnetosphere)
  // Map to [0,1] using a log-like scale
  const t = Math.min(1, Math.max(0, (L - 1) / 18));

  // 5-stop gradient: deep blue -> cyan -> green -> yellow -> red
  if (t < 0.2) {
    return new THREE.Color().setHSL(0.65, 1.0, 0.3 + t * 2);
  } else if (t < 0.4) {
    return new THREE.Color().setHSL(0.55 - (t - 0.2) * 1.5, 1.0, 0.5);
  } else if (t < 0.6) {
    return new THREE.Color().setHSL(0.35 - (t - 0.4) * 1.0, 1.0, 0.45);
  } else if (t < 0.8) {
    return new THREE.Color().setHSL(0.15 - (t - 0.6) * 0.5, 1.0, 0.5);
  } else {
    return new THREE.Color().setHSL(0.0, 1.0, 0.4 + (t - 0.8) * 0.5);
  }
}

function computeL(points: Array<[number, number, number]>): number {
  // L-shell ≈ equatorial crossing distance.
  //
  // Two accumulators kept separate to avoid a logic bug where the fallback
  // (any near-equatorial high-r point) would override the min-|z| result:
  //   equatorialR — max r among all points that share the minimum |z|
  //                 (handles multiple equatorial points and dipole crossings)
  //   fallbackR   — max r with |z| < 2 Re, used only for open/high-lat lines
  //
  // Returns equatorialR when a z~0 crossing exists (minAbsZ < 0.5 Re),
  // otherwise returns fallbackR so open lines still get a meaningful L.
  let equatorialR = 0;
  let fallbackR = 0;
  let minAbsZ = Infinity;

  for (const p of points) {
    const absZ = Math.abs(p[2]);
    const r = Math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);

    if (absZ <= minAbsZ) {
      if (absZ < minAbsZ) minAbsZ = absZ;
      if (r > equatorialR) equatorialR = r;
    }

    if (absZ < 2.0 && r > fallbackR) fallbackR = r;
  }

  return Math.max(1.0, minAbsZ < 0.5 ? equatorialR : fallbackR);
}

// ── Field-strength colour ramp ────────────────────────────────────────────────
// Maps distance r (Re) to a "hot" palette: white/yellow near Earth → red →
// purple → blue far out, mimicking the classic Tsyganenko diagram colour scale.
function fieldStrengthColor(r: number): THREE.Color {
  const t = Math.min(1, Math.max(0, (r - 1) / 30)); // 0 = near Earth, 1 = far
  if (t < 0.12) {
    // white → bright yellow
    const s = t / 0.12;
    return new THREE.Color(1, 1, 1 - s);
  } else if (t < 0.30) {
    // yellow → orange
    const s = (t - 0.12) / 0.18;
    return new THREE.Color(1, 1 - s * 0.55, 0);
  } else if (t < 0.52) {
    // orange → red
    const s = (t - 0.30) / 0.22;
    return new THREE.Color(1 - s * 0.25, 0.45 - s * 0.45, 0);
  } else if (t < 0.72) {
    // red → deep purple
    const s = (t - 0.52) / 0.20;
    return new THREE.Color(0.75 - s * 0.55, 0, s * 0.7);
  } else {
    // purple → blue → light cyan
    const s = (t - 0.72) / 0.28;
    return new THREE.Color(0.20 - s * 0.10, s * 0.6, 0.7 + s * 0.3);
  }
}

// ── Colour palette ────────────────────────────────────────────────────────────
const COLOR_CLOSED = new THREE.Color(0x4488ff);
const COLOR_OPEN   = new THREE.Color(0xff4444);

// ── Internal helpers ──────────────────────────────────────────────────────────

function buildLine(fl: FieldLine, mode: ColorMode): THREE.Line {
  const { points, closed } = fl;

  if (points.length < 2) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
    return new THREE.Line(geo, new THREE.LineBasicMaterial());
  }

  const positions = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    positions[i * 3]     = points[i][0];
    positions[i * 3 + 1] = points[i][1];
    positions[i * 3 + 2] = points[i][2];
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

  if (mode === 'fieldstrength') {
    // Per-vertex colour by distance (proxy for 1/B)
    const colorArr = new Float32Array(points.length * 3);
    for (let i = 0; i < points.length; i++) {
      const [x, y, z] = points[i];
      const r = Math.sqrt(x * x + y * y + z * z);
      const c = fieldStrengthColor(r);
      colorArr[i * 3]     = c.r;
      colorArr[i * 3 + 1] = c.g;
      colorArr[i * 3 + 2] = c.b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colorArr, 3));
    const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.92 });
    return new THREE.Line(geo, mat);
  }

  let color: THREE.Color;
  let opacity: number;

  if (mode === 'lshell') {
    const L = computeL(points);
    color = lshellColor(L);
    opacity = 0.7;
  } else {
    color = closed ? COLOR_CLOSED : COLOR_OPEN;
    opacity = closed ? 0.65 : 0.55;
  }

  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity,
    linewidth: 1,
  });

  return new THREE.Line(geo, mat);
}

function disposeLine(line: THREE.Line): void {
  line.geometry.dispose();
  if (Array.isArray(line.material)) {
    line.material.forEach((m) => m.dispose());
  } else {
    (line.material as THREE.Material).dispose();
  }
}

// ── Public factory ────────────────────────────────────────────────────────────

export function createFieldLineManager(scene: THREE.Scene): FieldLineManager {
  const group = new THREE.Group();
  group.name = 'FieldLines';
  scene.add(group);

  const currentLines: THREE.Line[] = [];
  let cachedData: FieldLine[] = [];
  let colorMode: ColorMode = 'topology';

  function clear(): void {
    for (const line of currentLines) {
      group.remove(line);
      disposeLine(line);
    }
    currentLines.length = 0;
  }

  function rebuild() {
    clear();
    for (const fl of cachedData) {
      if (fl.points.length < 2) continue;
      const line = buildLine(fl, colorMode);
      group.add(line);
      currentLines.push(line);
    }
  }

  function update(lines: FieldLine[]): void {
    cachedData = lines;
    rebuild();
  }

  function setColorMode(mode: ColorMode): void {
    if (mode === colorMode) return;
    colorMode = mode;
    rebuild();
  }

  function getColorMode(): ColorMode {
    return colorMode;
  }

  return { update, clear, setColorMode, getColorMode, group };
}

// ── Statistics helper ─────────────────────────────────────────────────────────

export interface FieldLineStats {
  total: number;
  closed: number;
  open: number;
}

export function computeStats(lines: FieldLine[]): FieldLineStats {
  let closed = 0;
  for (const fl of lines) {
    if (fl.closed) closed++;
  }
  return { total: lines.length, closed, open: lines.length - closed };
}
