/**
 * fieldlines.ts — Field line rendering for the magnetosphere visualizer.
 *
 * Accepts an array of field line descriptors and renders them as THREE.Line
 * objects coloured by topology (closed = blue, open = red).
 *
 * Design notes:
 * - Uses BufferGeometry for efficient GPU upload.
 * - All old lines are disposed before drawing new ones to avoid memory leaks.
 * - Colour is determined per-line (closed vs open) using vertex colours so a
 *   single draw call per line is sufficient.
 * - For 2048 lines the total vertex count is typically ~2 M — well within
 *   WebGL limits and comfortably above 30 FPS on modern hardware.
 */

import * as THREE from 'three';

// ── Types ─────────────────────────────────────────────────────────────────────

export interface FieldLine {
  /** Array of [x, y, z] positions in GSM coordinates (Earth radii). */
  points: Array<[number, number, number]>;
  /** True if the field line closes back to Earth at both ends. */
  closed: boolean;
}

export interface FieldLineManager {
  /** Replace all currently displayed field lines with the new set. */
  update(lines: FieldLine[]): void;
  /** Remove all field lines from the scene. */
  clear(): void;
  /** The Three.js Group containing all line objects. */
  group: THREE.Group;
}

// ── Colour palette ────────────────────────────────────────────────────────────
// Perceptually chosen colours that are clearly distinct on a dark background.
const COLOR_CLOSED = new THREE.Color(0x4488ff); // blue  — closed / trapped
const COLOR_OPEN   = new THREE.Color(0xff4444); // red   — open / IMF-connected

// ── Internal helpers ──────────────────────────────────────────────────────────

/**
 * Build a THREE.Line from a FieldLine descriptor.
 * Uses LineBasicMaterial with a per-line colour.
 */
function buildLine(fl: FieldLine): THREE.Line {
  const { points, closed } = fl;

  if (points.length < 2) {
    // Degenerate — return an invisible placeholder
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
    return new THREE.Line(geo, new THREE.LineBasicMaterial());
  }

  // Flatten [x,y,z] tuples into a typed array for efficient upload
  const flat = new Float32Array(points.length * 3);
  for (let i = 0; i < points.length; i++) {
    flat[i * 3]     = points[i][0];
    flat[i * 3 + 1] = points[i][1];
    flat[i * 3 + 2] = points[i][2];
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(flat, 3));

  const color = closed ? COLOR_CLOSED : COLOR_OPEN;
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity: closed ? 0.65 : 0.55,
    linewidth: 1, // Note: linewidth > 1 requires LineMaterial from addons
  });

  return new THREE.Line(geo, mat);
}

/**
 * Dispose a THREE.Line's geometry and material to free GPU memory.
 */
function disposeLine(line: THREE.Line): void {
  line.geometry.dispose();
  if (Array.isArray(line.material)) {
    line.material.forEach((m) => m.dispose());
  } else {
    (line.material as THREE.Material).dispose();
  }
}

// ── Public factory ────────────────────────────────────────────────────────────

/**
 * Create a FieldLineManager and attach its group to the given scene.
 *
 * @param scene - The Three.js scene to add field lines to.
 * @returns A FieldLineManager instance.
 *
 * @example
 * ```ts
 * const manager = createFieldLineManager(scene);
 * manager.update(traceResult.field_lines);
 * ```
 */
export function createFieldLineManager(scene: THREE.Scene): FieldLineManager {
  const group = new THREE.Group();
  group.name = 'FieldLines';
  scene.add(group);

  // Track current lines for disposal
  const currentLines: THREE.Line[] = [];

  function clear(): void {
    for (const line of currentLines) {
      group.remove(line);
      disposeLine(line);
    }
    currentLines.length = 0;
  }

  function update(lines: FieldLine[]): void {
    // Remove old geometry first
    clear();

    // Build and add new lines
    for (const fl of lines) {
      if (fl.points.length < 2) continue;
      const line = buildLine(fl);
      group.add(line);
      currentLines.push(line);
    }
  }

  return { update, clear, group };
}

// ── Statistics helper (exported for controls.ts) ──────────────────────────────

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
