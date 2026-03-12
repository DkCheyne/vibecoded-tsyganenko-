/**
 * overlays.ts — Additional visualization overlays for the magnetosphere.
 *
 * Provides parametric surfaces (magnetopause, bow shock), current sheet,
 * solar wind particles, equatorial heatmap, and polar cap boundaries.
 * All geometry is computed client-side from a few scalar parameters.
 */

import * as THREE from 'three';

// ── Magnetopause (Shue et al. 1998) ──────────────────────────────────────────

export interface MagnetopauseOverlay {
  group: THREE.Group;
  update(pdyn: number, bz: number): void;
  setVisible(v: boolean): void;
  setWireOpacity(opacity: number): void;
}

function shueR0(pdyn: number, bz: number): number {
  return (10.22 + 1.29 * Math.tanh(0.184 * (bz + 8.14))) * Math.pow(pdyn, -1 / 6.6);
}

function shueAlpha(pdyn: number, bz: number): number {
  return (0.58 - 0.007 * bz) * (1 + 0.024 * Math.log(pdyn));
}

function buildParametricShell(
  r0: number,
  alpha: number,
  thetaSegs: number,
  phiSegs: number,
  maxTheta = Math.PI,
): THREE.BufferGeometry {
  const positions: number[] = [];
  const indices: number[] = [];

  for (let it = 0; it <= thetaSegs; it++) {
    const theta = (it / thetaSegs) * maxTheta;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    // Cap R at 50 Re: the Shue (1998) formula diverges as θ→π (cos θ→−1),
    // producing Infinity in the vertex buffer and corrupting WebGL geometry.
    const R = Math.min(r0 * Math.pow(2 / (1 + cosT), alpha), 50.0);
    for (let ip = 0; ip <= phiSegs; ip++) {
      const phi = (ip / phiSegs) * 2 * Math.PI;
      positions.push(R * cosT, R * sinT * Math.cos(phi), R * sinT * Math.sin(phi));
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
  return geo;
}

export function createMagnetopause(): MagnetopauseOverlay {
  const group = new THREE.Group();
  group.name = 'Magnetopause';

  const solidMat = new THREE.MeshBasicMaterial({
    color: 0x3366bb,
    transparent: true,
    opacity: 0.12,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x66aaff,
    wireframe: true,
    transparent: true,
    opacity: 0.22,
  });

  let solidMesh = new THREE.Mesh(buildParametricShell(10.5, 0.58, 40, 40), solidMat);
  let wireMesh = new THREE.Mesh(solidMesh.geometry, wireMat);
  group.add(solidMesh, wireMesh);

  return {
    group,
    update(pdyn: number, bz: number) {
      const r0 = shueR0(pdyn, bz);
      const alpha = shueAlpha(pdyn, bz);
      const newGeo = buildParametricShell(r0, alpha, 40, 40);
      solidMesh.geometry.dispose();
      solidMesh.geometry = newGeo;
      wireMesh.geometry = newGeo;
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
    setWireOpacity(opacity: number) {
      wireMat.opacity = opacity;
    },
  };
}

// ── Bow Shock ─────────────────────────────────────────────────────────────────

export interface BowShockOverlay {
  group: THREE.Group;
  update(pdyn: number, bz: number): void;
  setVisible(v: boolean): void;
  setWireOpacity(opacity: number): void;
}

export function createBowShock(): BowShockOverlay {
  const group = new THREE.Group();
  group.name = 'BowShock';

  const solidMat = new THREE.MeshBasicMaterial({
    color: 0xcc7722,
    transparent: true,
    opacity: 0.07,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0xffcc55,
    wireframe: true,
    transparent: true,
    opacity: 0.18,
  });

  // Jerab et al. 2005 simplified: standoff ~ 1.28 * r_mp
  let solidMesh = new THREE.Mesh(buildParametricShell(14.0, 0.81, 36, 36), solidMat);
  let wireMesh = new THREE.Mesh(solidMesh.geometry, wireMat);
  group.add(solidMesh, wireMesh);

  return {
    group,
    update(pdyn: number, bz: number) {
      const r0_bs = 1.28 * shueR0(pdyn, bz);
      const newGeo = buildParametricShell(r0_bs, 0.81, 36, 36);
      solidMesh.geometry.dispose();
      solidMesh.geometry = newGeo;
      wireMesh.geometry = newGeo;
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
    setWireOpacity(opacity: number) {
      wireMat.opacity = opacity;
    },
  };
}

// ── Tail Current Sheet ────────────────────────────────────────────────────────

export interface CurrentSheetOverlay {
  group: THREE.Group;
  update(bz: number, dst: number): void;
  setVisible(v: boolean): void;
}

export function createCurrentSheet(): CurrentSheetOverlay {
  const group = new THREE.Group();
  group.name = 'CurrentSheet';

  const EXTENT_X = 40;
  const EXTENT_Y = 20;
  const SEGS_X = 80;
  const SEGS_Y = 50;

  const geo = new THREE.PlaneGeometry(EXTENT_X, EXTENT_Y * 2, SEGS_X, SEGS_Y);
  const colors = new Float32Array(geo.attributes.position.count * 3);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const mesh = new THREE.Mesh(geo, mat);
  // GSM equatorial plane is z=0 (the XY plane); PlaneGeometry is already in XY — no rotation
  mesh.position.set(-EXTENT_X / 2, 0, 0);
  group.add(mesh);

  function updateColors(bz: number, dst: number) {
    const pos = geo.attributes.position;
    const col = geo.attributes.color;
    const bzEffect = Math.max(0, (-bz) / 10);
    const dstEffect = Math.max(0, (-dst) / 100);
    const intensity = Math.min(2.0, bzEffect + dstEffect + 0.15);

    for (let i = 0; i < pos.count; i++) {
      const localX = pos.getX(i);
      const localY = pos.getY(i);
      const worldX = localX + mesh.position.x;

      // Tailward fade: peaks in mid-tail (x ~ -15 to -30), zero at x=0
      const tailFrac = Math.max(0, -worldX) / EXTENT_X;
      const tailFactor = Math.pow(tailFrac, 0.5);

      // Dawn-dusk Gaussian envelope
      const yNorm = localY / EXTENT_Y;
      const yFactor = Math.exp(-2.0 * yNorm * yNorm);

      const jDensity = intensity * tailFactor * yFactor;
      const t = Math.min(1, jDensity);

      // Vivid color ramp: transparent → dark blue → magenta → bright red/orange
      if (t < 0.15) {
        col.setXYZ(i, 0.05, 0.02, 0.15 * (t / 0.15));
      } else if (t < 0.4) {
        const s = (t - 0.15) / 0.25;
        col.setXYZ(i, 0.1 + 0.4 * s, 0.02, 0.15 + 0.55 * s);
      } else if (t < 0.7) {
        const s = (t - 0.4) / 0.3;
        col.setXYZ(i, 0.5 + 0.4 * s, 0.02 + 0.15 * s, 0.7 - 0.4 * s);
      } else {
        const s = (t - 0.7) / 0.3;
        col.setXYZ(i, 0.9 + 0.1 * s, 0.17 + 0.63 * s, 0.3 - 0.2 * s);
      }
    }

    col.needsUpdate = true;
  }

  updateColors(-5, -20);

  return {
    group,
    update(bz: number, dst: number) {
      updateColors(bz, dst);
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Solar Wind Particles ──────────────────────────────────────────────────────

export interface SolarWindOverlay {
  group: THREE.Group;
  animate(dt: number): void;
  updateSpeed(pdyn: number): void;
  setVisible(v: boolean): void;
}

export function createSolarWind(): SolarWindOverlay {
  const group = new THREE.Group();
  group.name = 'SolarWind';

  const COUNT = 800;
  const SPAWN_X = 40; // sunward spawn distance
  const EXTENT_YZ = 30;

  const positions = new Float32Array(COUNT * 3);
  const velocities = new Float32Array(COUNT);

  for (let i = 0; i < COUNT; i++) {
    positions[i * 3] = SPAWN_X - Math.random() * SPAWN_X * 2;
    positions[i * 3 + 1] = (Math.random() - 0.5) * EXTENT_YZ;
    positions[i * 3 + 2] = (Math.random() - 0.5) * EXTENT_YZ;
    velocities[i] = 0.8 + Math.random() * 0.4;
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

  const mat = new THREE.PointsMaterial({
    color: 0xffcc44,
    size: 0.12,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.4,
  });

  const points = new THREE.Points(geo, mat);
  group.add(points);

  // Sun direction arrow
  const arrowDir = new THREE.Vector3(-1, 0, 0);
  const arrowOrigin = new THREE.Vector3(SPAWN_X + 2, 0, 0);
  const arrow = new THREE.ArrowHelper(arrowDir, arrowOrigin, 5, 0xffdd44, 1.2, 0.6);
  group.add(arrow);

  // "Sun" label sphere
  const sunGeo = new THREE.SphereGeometry(1.5, 16, 16);
  const sunMat = new THREE.MeshBasicMaterial({ color: 0xffdd44 });
  const sunSphere = new THREE.Mesh(sunGeo, sunMat);
  sunSphere.position.set(SPAWN_X + 5, 0, 0);
  group.add(sunSphere);

  let speedScale = 1.0;

  return {
    group,
    animate(dt: number) {
      const posAttr = geo.attributes.position as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;

      for (let i = 0; i < COUNT; i++) {
        arr[i * 3] -= velocities[i] * speedScale * dt * 8;

        // Respawn when past tail
        if (arr[i * 3] < -SPAWN_X) {
          arr[i * 3] = SPAWN_X;
          arr[i * 3 + 1] = (Math.random() - 0.5) * EXTENT_YZ;
          arr[i * 3 + 2] = (Math.random() - 0.5) * EXTENT_YZ;
        }
      }

      posAttr.needsUpdate = true;
    },
    updateSpeed(pdyn: number) {
      // Speed scales roughly as Pdyn^(1/4)
      speedScale = Math.pow(pdyn / 2.0, 0.25);
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Equatorial Plane Heatmap ──────────────────────────────────────────────────

export interface EquatorialPlaneOverlay {
  group: THREE.Group;
  update(dst: number, pdyn: number): void;
  setVisible(v: boolean): void;
}

/**
 * Build a disc geometry with concentric rings for radial color resolution.
 * CircleGeometry only has center + edge vertices — useless for heatmaps.
 */
function buildRadialDisc(radius: number, nRings: number, nSlices: number): THREE.BufferGeometry {
  const positions: number[] = [];
  const indices: number[] = [];

  // Center vertex
  positions.push(0, 0, 0);

  for (let ir = 1; ir <= nRings; ir++) {
    const r = (ir / nRings) * radius;
    for (let is = 0; is < nSlices; is++) {
      const angle = (is / nSlices) * 2 * Math.PI;
      positions.push(r * Math.cos(angle), r * Math.sin(angle), 0);
    }
  }

  // Center fan (ring 0 → first ring)
  for (let is = 0; is < nSlices; is++) {
    const next = (is + 1) % nSlices;
    indices.push(0, 1 + is, 1 + next);
  }

  // Ring-to-ring quads
  for (let ir = 1; ir < nRings; ir++) {
    const base0 = 1 + (ir - 1) * nSlices;
    const base1 = 1 + ir * nSlices;
    for (let is = 0; is < nSlices; is++) {
      const next = (is + 1) % nSlices;
      indices.push(base0 + is, base1 + is, base1 + next);
      indices.push(base0 + is, base1 + next, base0 + next);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  return geo;
}

export function createEquatorialPlane(): EquatorialPlaneOverlay {
  const group = new THREE.Group();
  group.name = 'EquatorialPlane';

  const RADIUS = 22;
  const N_RINGS = 50;
  const N_SLICES = 64;

  const geo = buildRadialDisc(RADIUS, N_RINGS, N_SLICES);
  const nVerts = geo.attributes.position.count;
  const colors = new Float32Array(nVerts * 3);
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  const mat = new THREE.MeshBasicMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.35,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const mesh = new THREE.Mesh(geo, mat);
  // GSM equatorial plane is z=0 (the XY plane); disc is already in XY — no rotation
  group.add(mesh);

  function updateColors(dst: number, pdyn: number) {
    const pos = geo.attributes.position;
    const col = geo.attributes.color;
    const r_mp = shueR0(pdyn, 0);

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const r = Math.sqrt(x * x + y * y);

      if (r < 0.9) {
        col.setXYZ(i, 0.02, 0.03, 0.08);
        continue;
      }

      // Dipole |B| ~ B0/r^3
      let B = 31000 / (r * r * r);

      // Dst ring current depression — Gaussian at 4.5 Re
      const ringFactor = Math.exp(-(r - 4.5) * (r - 4.5) / 3);
      B += dst * ringFactor * 1.5;

      // Dayside compression bump near magnetopause
      const dayAngle = Math.atan2(y, x);
      const dayFactor = 0.5 * (1 + Math.cos(dayAngle));
      if (r > 3) {
        B += pdyn * 3 * dayFactor * Math.exp(-(r - r_mp) * (r - r_mp) / 6);
      }

      // Log-scale normalization
      const logB = Math.log10(Math.max(0.5, Math.abs(B)));
      // Range: log10(0.5) ≈ -0.3 to log10(31000) ≈ 4.5
      const t = Math.min(1, Math.max(0, (logB + 0.3) / 4.8));

      // 5-stop color ramp: deep indigo → blue → cyan → green → yellow → red
      if (t < 0.2) {
        const s = t / 0.2;
        col.setXYZ(i, 0.05 * s, 0, 0.2 + 0.6 * s);
      } else if (t < 0.4) {
        const s = (t - 0.2) / 0.2;
        col.setXYZ(i, 0.05 - 0.05 * s, 0.5 * s, 0.8 + 0.2 * s);
      } else if (t < 0.6) {
        const s = (t - 0.4) / 0.2;
        col.setXYZ(i, 0.1 * s, 0.5 + 0.5 * s, 1.0 - 0.7 * s);
      } else if (t < 0.8) {
        const s = (t - 0.6) / 0.2;
        col.setXYZ(i, 0.1 + 0.9 * s, 1.0 - 0.1 * s, 0.3 - 0.3 * s);
      } else {
        const s = (t - 0.8) / 0.2;
        col.setXYZ(i, 1.0, 0.9 - 0.7 * s, 0.1 * (1 - s));
      }
    }

    col.needsUpdate = true;
  }

  updateColors(-20, 2);

  return {
    group,
    update(dst: number, pdyn: number) {
      updateColors(dst, pdyn);
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Polar Cap Boundaries ──────────────────────────────────────────────────────

export interface PolarCapOverlay {
  group: THREE.Group;
  update(tiltDeg: number, bz: number, pdyn: number): void;
  setVisible(v: boolean): void;
}

export function createPolarCaps(): PolarCapOverlay {
  const group = new THREE.Group();
  group.name = 'PolarCaps';

  const RING_SEGS = 96;
  const R_EARTH = 1.02; // slightly above sphere surface

  function makeRing(color: number): THREE.Line {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i <= RING_SEGS; i++) pts.push(new THREE.Vector3());
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color, linewidth: 2, transparent: true, opacity: 0.9 });
    return new THREE.Line(geo, mat);
  }

  function makeCap(color: number): THREE.Mesh {
    // Use radial disc so it can display gradients later
    const geo = buildRadialDisc(1, 8, RING_SEGS);
    const mat = new THREE.MeshBasicMaterial({
      color,
      transparent: true,
      opacity: 0.15,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    return new THREE.Mesh(geo, mat);
  }

  const northRing = makeRing(0x00ff88);
  const southRing = makeRing(0xff8800);
  const northCap = makeCap(0x00ff88);
  const southCap = makeCap(0xff8800);
  group.add(northRing, southRing, northCap, southCap);

  function setRingPoints(ring: THREE.Line, colatRad: number, hemisphere: 1 | -1) {
    const posAttr = ring.geometry.attributes.position as THREE.BufferAttribute;
    const sinC = Math.sin(colatRad);
    const cosC = Math.cos(colatRad);

    for (let i = 0; i <= RING_SEGS; i++) {
      const phi = (i / RING_SEGS) * 2 * Math.PI;
      // GSM: X=Sun, Y=Dusk, Z=North — ring circles around the Z axis
      posAttr.setXYZ(
        i,
        R_EARTH * sinC * Math.cos(phi),
        R_EARTH * sinC * Math.sin(phi),
        hemisphere * R_EARTH * cosC,
      );
    }
    posAttr.needsUpdate = true;
  }

  function setCapDisc(cap: THREE.Mesh, colatRad: number, hemisphere: 1 | -1) {
    const capRadius = R_EARTH * Math.sin(colatRad);
    const capZ = hemisphere * R_EARTH * Math.cos(colatRad);

    cap.scale.set(capRadius, capRadius, capRadius);
    cap.position.set(0, 0, capZ);
    // buildRadialDisc is in XY plane (normal +Z) — already perpendicular to the Z polar axis
    cap.rotation.set(0, 0, 0);
  }

  // Initialize with a reasonable default
  const defaultColat = Math.asin(Math.sqrt(1.0 / 10));
  setRingPoints(northRing, defaultColat, 1);
  setRingPoints(southRing, defaultColat, -1);
  setCapDisc(northCap, defaultColat, 1);
  setCapDisc(southCap, defaultColat, -1);

  return {
    group,
    update(tiltDeg: number, bz: number, pdyn: number) {
      const r_mp = shueR0(pdyn, bz);
      const colatRad = Math.asin(Math.sqrt(1.0 / Math.max(4, r_mp)));

      setRingPoints(northRing, colatRad, 1);
      setRingPoints(southRing, colatRad, -1);
      setCapDisc(northCap, colatRad, 1);
      setCapDisc(southCap, colatRad, -1);

      // Apply dipole tilt: in GSM, the dipole axis tilts from Z toward +X by
      // angle ψ = tiltDeg in the X–Z plane, equivalent to a Y-axis rotation.
      // Without this, both caps are always centred on the geographic pole (Z),
      // not the magnetic pole — visually wrong by up to 35° at solstice.
      group.rotation.set(0, tiltDeg * (Math.PI / 180), 0);
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Equatorial Convection (Volland-Stern E×B drift) ──────────────────────────

export interface ConvectionOverlay {
  group: THREE.Group;
  animate(dt: number): void;
  update(pdyn: number, bz: number, dst: number): void;
  setVisible(v: boolean): void;
}

/**
 * Volland-Stern convection + corotation in 3D.
 *
 * Potential: Φ = −A·r²·sin(φ) − C/r
 * E×B drift (equatorial, B = B₀/r³ along +Z):
 *   v_r  = E_φ / B = A·r⁴·cos(φ) / B₀
 *   v_φ  = −E_r / B = (−2A·r⁴·sin(φ) + C·r) / B₀
 *
 * Particles bounce along dipole field lines (r = L·cos²λ) while
 * drifting in longitude, giving a full 3D visualization.
 */
export function createConvection(): ConvectionOverlay {
  const group = new THREE.Group();
  group.name = 'Convection';

  const N_PARTICLES = 700;
  const R_MIN = 1.5;
  const R_MAX = 18;

  const positions = new Float32Array(N_PARTICLES * 3);
  // Particle state: L-shell, longitude, magnetic latitude, bounce phase
  const pL = new Float32Array(N_PARTICLES);
  const pPhi = new Float32Array(N_PARTICLES);
  const pLam = new Float32Array(N_PARTICLES);     // magnetic latitude (rad)
  const pBounceV = new Float32Array(N_PARTICLES); // bounce velocity

  function spawnParticle(i: number) {
    pL[i] = R_MIN + Math.random() * (R_MAX - R_MIN);
    pPhi[i] = Math.random() * 2 * Math.PI;
    // Start at a random latitude within the bounce range
    const maxLam = Math.min(Math.PI / 3, Math.acos(Math.pow(1.0 / pL[i], 0.25)));
    pLam[i] = (Math.random() * 2 - 1) * maxLam;
    pBounceV[i] = (Math.random() > 0.5 ? 1 : -1) * (0.8 + Math.random() * 0.4);
    syncPosition(i);
  }

  function syncPosition(i: number) {
    const L = pL[i];
    const phi = pPhi[i];
    const lam = pLam[i];
    const cosL = Math.cos(lam);
    // Dipole field line: r = L · cos²(λ)
    const r = L * cosL * cosL;
    // GSM: X=Sun, Y=Dusk, Z=North
    positions[i * 3] = r * cosL * Math.cos(phi);
    positions[i * 3 + 1] = r * cosL * Math.sin(phi);
    positions[i * 3 + 2] = r * Math.sin(lam);
  }

  for (let i = 0; i < N_PARTICLES; i++) spawnParticle(i);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));

  const mat = new THREE.PointsMaterial({
    color: 0x22ffaa,
    size: 0.15,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.6,
  });

  group.add(new THREE.Points(geo, mat));

  // Direction arrows at fixed positions in the equatorial plane
  const N_ARROWS = 48;
  const arrowGroup = new THREE.Group();
  const arrowMeshes: THREE.Mesh[] = [];
  const coneMat = new THREE.MeshBasicMaterial({
    color: 0x22ffaa, transparent: true, opacity: 0.35,
  });

  for (let i = 0; i < N_ARROWS; i++) {
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.15, 0.5, 6), coneMat);
    cone.visible = false;
    arrowGroup.add(cone);
    arrowMeshes.push(cone);
  }
  group.add(arrowGroup);

  let convA = 0.015;
  const COROT_C = 0.9;

  /** Equatorial E×B drift velocity (v_r, v_φ) */
  function driftVelocity(r: number, phi: number): [number, number] {
    if (r < R_MIN) return [0, 0];
    const B0inv = r * r * r;
    const scale = 0.0003;
    // v_r = A · r · cos(φ) · r³ / B₀
    const vr = convA * r * Math.cos(phi) * B0inv * scale;
    // v_φ = (−2A·r·sin(φ) + C/r²) · r³ / B₀
    const vphi = (-2 * convA * r * Math.sin(phi) + COROT_C / (r * r)) * B0inv * scale;
    return [vr, vphi];
  }

  function updateArrows() {
    let idx = 0;
    const radii = [3, 5, 8, 12];
    const nPerRing = Math.floor(N_ARROWS / radii.length);
    for (const r of radii) {
      for (let j = 0; j < nPerRing && idx < N_ARROWS; j++, idx++) {
        const phi = (j / nPerRing) * 2 * Math.PI;
        const [vr, vphi] = driftVelocity(r, phi);
        const speed = Math.sqrt(vr * vr + vphi * vphi);
        const cone = arrowMeshes[idx];
        if (speed < 1e-6) { cone.visible = false; continue; }
        cone.visible = true;
        cone.position.set(r * Math.cos(phi), r * Math.sin(phi), 0);
        const vx = vr * Math.cos(phi) - vphi * Math.sin(phi);
        const vy = vr * Math.sin(phi) + vphi * Math.cos(phi);
        cone.rotation.set(0, 0, Math.atan2(vy, vx) - Math.PI / 2);
      }
    }
    for (; idx < N_ARROWS; idx++) arrowMeshes[idx].visible = false;
  }

  updateArrows();

  return {
    group,
    animate(dt: number) {
      const posAttr = geo.attributes.position as THREE.BufferAttribute;
      for (let i = 0; i < N_PARTICLES; i++) {
        const L = pL[i];
        const phi = pPhi[i];
        const [vr, vphi] = driftVelocity(L, phi);

        // Drift in equatorial L-shell and longitude
        pL[i] += vr * dt * 5;
        pPhi[i] += (vphi / Math.max(L, 0.5)) * dt * 5;

        // Bounce along field line (mirror latitude depends on L)
        const maxLam = Math.min(Math.PI / 3, Math.acos(Math.pow(1.0 / Math.max(pL[i], 1.1), 0.25)));
        const bounceSpeed = 3.0 / Math.max(1, Math.sqrt(pL[i]));
        pLam[i] += pBounceV[i] * bounceSpeed * dt;
        // Reflect at mirror points
        if (pLam[i] > maxLam) { pLam[i] = maxLam; pBounceV[i] = -Math.abs(pBounceV[i]); }
        if (pLam[i] < -maxLam) { pLam[i] = -maxLam; pBounceV[i] = Math.abs(pBounceV[i]); }

        if (pL[i] < R_MIN || pL[i] > R_MAX || !isFinite(pL[i]) || !isFinite(pPhi[i])) {
          spawnParticle(i);
        }
        syncPosition(i);
      }
      posAttr.needsUpdate = true;
    },
    update(pdyn: number, bz: number, _dst: number) {
      const bzSouth = Math.max(0, -bz);
      const phiPC = 30 + 20 * Math.pow(bzSouth, 0.6) * Math.pow(pdyn, 0.3);
      convA = phiPC * 0.0004;
      updateArrows();
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Plasmasphere Boundary ────────────────────────────────────────────────────

export interface PlasmasphereOverlay {
  group: THREE.Group;
  update(dst: number, pdyn: number, bz: number): void;
  setVisible(v: boolean): void;
}

/**
 * The plasmasphere is the torus of cold, dense plasma corotating with Earth.
 * Its outer boundary (plasmapause) sits where the corotation electric field
 * balances the convection electric field. We use:
 *
 *   L_pp(φ) = L_pp0 · (1 + ε · sin(φ))
 *
 * where L_pp0 depends on activity (Dst/Kp) and ε gives the duskward bulge.
 * We render it as a 3D torus whose cross-section follows dipole field lines.
 */
export function createPlasmasphere(): PlasmasphereOverlay {
  const group = new THREE.Group();
  group.name = 'Plasmasphere';

  const N_PHI = 96;    // around equator
  const N_THETA = 32;  // poloidal angle (field-line cross-section)

  function buildPlasmasphereGeo(Lpp0: number, bulge: number): THREE.BufferGeometry {
    const positions: number[] = [];
    const indices: number[] = [];

    for (let ip = 0; ip <= N_PHI; ip++) {
      const phi = (ip / N_PHI) * 2 * Math.PI;
      // Plasmapause L-value at this local time (φ=0 is noon/sunward)
      const Lpp = Lpp0 * (1 + bulge * Math.sin(phi));

      for (let it = 0; it <= N_THETA; it++) {
        const theta = -Math.PI / 2 + (it / N_THETA) * Math.PI;
        // Dipole field line: r = L · cos²(λ), where λ is magnetic latitude
        const cosLam = Math.cos(theta);
        const r = Lpp * cosLam * cosLam;
        // Cartesian (GSM: X=sun, Y=dusk, Z=north)
        const x = r * cosLam * Math.cos(phi);
        const y = r * cosLam * Math.sin(phi);
        const z = r * Math.sin(theta);
        positions.push(x, y, z);
      }
    }

    for (let ip = 0; ip < N_PHI; ip++) {
      for (let it = 0; it < N_THETA; it++) {
        const a = ip * (N_THETA + 1) + it;
        const b = a + N_THETA + 1;
        indices.push(a, b, a + 1, b, b + 1, a + 1);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  const solidMat = new THREE.MeshBasicMaterial({
    color: 0x7744dd,
    transparent: true,
    opacity: 0.08,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x9966ff,
    wireframe: true,
    transparent: true,
    opacity: 0.12,
  });

  // Equatorial ring to highlight the plasmapause cross-section
  const ringPoints: THREE.Vector3[] = [];
  for (let i = 0; i <= N_PHI; i++) ringPoints.push(new THREE.Vector3());
  const ringGeo = new THREE.BufferGeometry().setFromPoints(ringPoints);
  const ringMat = new THREE.LineBasicMaterial({
    color: 0xbb88ff,
    transparent: true,
    opacity: 0.7,
    linewidth: 2,
  });
  const ringLine = new THREE.Line(ringGeo, ringMat);

  let solidMesh = new THREE.Mesh(buildPlasmasphereGeo(4.5, 0.15), solidMat);
  let wireMesh = new THREE.Mesh(solidMesh.geometry, wireMat);
  group.add(solidMesh, wireMesh, ringLine);

  function updateRing(Lpp0: number, bulge: number) {
    const posAttr = ringGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i <= N_PHI; i++) {
      const phi = (i / N_PHI) * 2 * Math.PI;
      const L = Lpp0 * (1 + bulge * Math.sin(phi));
      posAttr.setXYZ(i, L * Math.cos(phi), L * Math.sin(phi), 0);
    }
    posAttr.needsUpdate = true;
  }

  return {
    group,
    update(dst: number, _pdyn: number, _bz: number) {
      // Carpenter & Anderson (1992): Lpp ≈ 5.6 − 0.46·Kp
      // Approximate Kp from Dst: Kp ≈ max(0, -Dst/10)
      const kpEst = Math.max(0, Math.min(9, -dst / 12));
      const Lpp0 = Math.max(2.0, 5.6 - 0.46 * kpEst);

      // Duskward bulge increases with activity
      const bulge = 0.1 + 0.05 * kpEst;

      const newGeo = buildPlasmasphereGeo(Lpp0, bulge);
      solidMesh.geometry.dispose();
      solidMesh.geometry = newGeo;
      wireMesh.geometry = newGeo;

      updateRing(Lpp0, bulge);
    },
    setVisible(v: boolean) {
      group.visible = v;
    },
  };
}

// ── Dst Timeline (rendered to a 2D canvas overlay) ───────────────────────────

export interface DstTimelineOverlay {
  canvas: HTMLCanvasElement;
  setData(times: Date[], dstValues: number[]): void;
  setCurrentIndex(idx: number): void;
  clear(): void;
  setVisible(v: boolean): void;
}

export function createDstTimeline(): DstTimelineOverlay {
  const canvas = document.createElement('canvas');
  canvas.id = 'dst-timeline-canvas';
  canvas.width = 600;
  canvas.height = 80;
  canvas.style.cssText = `
    position: absolute;
    bottom: 8px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(10,12,20,0.85);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 6px;
    pointer-events: none;
    z-index: 15;
    display: none;
  `;

  let times: Date[] = [];
  let dstValues: number[] = [];
  let currentIdx = -1;

  function draw() {
    const ctx = canvas.getContext('2d');
    if (!ctx || dstValues.length < 2) return;

    const W = canvas.width;
    const H = canvas.height;
    const PAD_L = 40;
    const PAD_R = 10;
    const PAD_T = 12;
    const PAD_B = 20;
    const plotW = W - PAD_L - PAD_R;
    const plotH = H - PAD_T - PAD_B;

    ctx.clearRect(0, 0, W, H);

    // Find data range
    const dstMin = Math.min(...dstValues, -50);
    const dstMax = Math.max(...dstValues, 10);
    const range = dstMax - dstMin || 1;

    // Zero line
    const zeroY = PAD_T + plotH * (1 - (0 - dstMin) / range);

    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(PAD_L, zeroY);
    ctx.lineTo(W - PAD_R, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Y-axis labels
    ctx.fillStyle = 'rgba(255,255,255,0.4)';
    ctx.font = '9px monospace';
    ctx.textAlign = 'right';
    ctx.fillText(`${Math.round(dstMax)}`, PAD_L - 4, PAD_T + 8);
    ctx.fillText(`${Math.round(dstMin)}`, PAD_L - 4, H - PAD_B);
    ctx.fillText('0', PAD_L - 4, zeroY + 3);

    // Title
    ctx.fillStyle = 'rgba(255,255,255,0.5)';
    ctx.font = 'bold 9px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('Dst (nT)', PAD_L, PAD_T - 2);

    // X-axis: time labels
    ctx.fillStyle = 'rgba(255,255,255,0.3)';
    ctx.font = '8px monospace';
    ctx.textAlign = 'center';
    const firstT = times[0];
    const lastT = times[times.length - 1];
    ctx.fillText(fmtShort(firstT), PAD_L, H - 4);
    ctx.fillText(fmtShort(lastT), W - PAD_R, H - 4);

    // Dst curve
    ctx.strokeStyle = '#4488ff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < dstValues.length; i++) {
      const x = PAD_L + (i / (dstValues.length - 1)) * plotW;
      const y = PAD_T + plotH * (1 - (dstValues[i] - dstMin) / range);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Fill under curve (depression region)
    ctx.fillStyle = 'rgba(68,136,255,0.08)';
    ctx.lineTo(W - PAD_R, zeroY);
    ctx.lineTo(PAD_L, zeroY);
    ctx.closePath();
    ctx.fill();

    // Current frame marker
    if (currentIdx >= 0 && currentIdx < dstValues.length) {
      const mx = PAD_L + (currentIdx / (dstValues.length - 1)) * plotW;
      const my = PAD_T + plotH * (1 - (dstValues[currentIdx] - dstMin) / range);

      // Vertical line
      ctx.strokeStyle = 'rgba(255,200,50,0.5)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mx, PAD_T);
      ctx.lineTo(mx, H - PAD_B);
      ctx.stroke();

      // Dot
      ctx.fillStyle = '#ffcc33';
      ctx.beginPath();
      ctx.arc(mx, my, 4, 0, Math.PI * 2);
      ctx.fill();

      // Value label
      ctx.fillStyle = '#ffcc33';
      ctx.font = 'bold 10px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${Math.round(dstValues[currentIdx])} nT`, mx, my - 8);
    }
  }

  function fmtShort(d: Date): string {
    return d.toISOString().slice(5, 16).replace('T', ' ');
  }

  return {
    canvas,
    setData(t: Date[], d: number[]) {
      times = t;
      dstValues = d;
      currentIdx = -1;
      draw();
    },
    setCurrentIndex(idx: number) {
      currentIdx = idx;
      draw();
    },
    clear() {
      times = [];
      dstValues = [];
      currentIdx = -1;
      const ctx = canvas.getContext('2d');
      if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
    },
    setVisible(v: boolean) {
      canvas.style.display = v ? 'block' : 'none';
    },
  };
}
