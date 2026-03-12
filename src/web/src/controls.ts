/**
 * controls.ts — Control panel logic for the magnetosphere visualizer.
 *
 * Wires up HTML sliders, datetime picker, real-time checkbox, overlay
 * toggle buttons, animation, Dst timeline, and MP4 export.
 */

import type { TraceParams, TraceResult } from './main';
import type { FieldLineManager, ColorMode } from './fieldlines';
import type {
  MagnetopauseOverlay,
  BowShockOverlay,
  CurrentSheetOverlay,
  SolarWindOverlay,
  EquatorialPlaneOverlay,
  PolarCapOverlay,
  ConvectionOverlay,
  PlasmasphereOverlay,
  DstTimelineOverlay,
} from './overlays';
import { computeStats } from './fieldlines';
import { exportMp4 } from './export-mp4';

// ── Dependency injection ─────────────────────────────────────────────────────

export interface Overlays {
  magnetopause: MagnetopauseOverlay;
  bowShock: BowShockOverlay;
  currentSheet: CurrentSheetOverlay;
  solarWind: SolarWindOverlay;
  equatorialPlane: EquatorialPlaneOverlay;
  polarCaps: PolarCapOverlay;
  convection: ConvectionOverlay;
  plasmasphere: PlasmasphereOverlay;
  dstTimeline: DstTimelineOverlay;
}

export interface CameraControl {
  setView(position: [number, number, number], target?: [number, number, number]): void;
}

export interface ControlDeps {
  fetchTrace: (params: TraceParams) => Promise<TraceResult | null>;
  fetchRealtimeParams: () => Promise<Partial<TraceParams> | null>;
  fieldLineManager: FieldLineManager;
  showLoading: () => void;
  hideLoading: () => void;
  overlays: Overlays;
  getCanvas: () => HTMLCanvasElement;
  forceRender: () => void;
  camera: CameraControl;
}

// ── DOM helpers ───────────────────────────────────────────────────────────────

function el<T extends HTMLElement>(id: string): T {
  const e = document.getElementById(id);
  if (!e) throw new Error(`Element #${id} not found`);
  return e as T;
}

function setStatus(text: string, state: 'ok' | 'busy' | 'error' | 'idle' = 'idle') {
  const dot = el<HTMLElement>('status-dot');
  const txt = el<HTMLElement>('status-text');
  txt.textContent = text;
  dot.className = state === 'idle' ? '' : state;
}

// ── Slider binding ───────────────────────────────────────────────────────────

interface SliderBinding {
  sliderId: string;
  valueId: string;
  decimals: number;
  suffix?: string;
  onChange?: (value: number) => void;
}

function bindSlider(b: SliderBinding): () => number {
  const slider = el<HTMLInputElement>(b.sliderId);
  const display = el<HTMLElement>(b.valueId);

  function updateDisplay() {
    const v = parseFloat(slider.value);
    display.textContent = v.toFixed(b.decimals) + (b.suffix ?? '');
  }

  slider.addEventListener('input', () => {
    updateDisplay();
    b.onChange?.(parseFloat(slider.value));
  });

  updateDisplay();
  return () => parseFloat(slider.value);
}

// ── Toggle button binding ────────────────────────────────────────────────────

function bindToggleBtn(btnId: string, onToggle: (active: boolean) => void): () => boolean {
  const btn = el<HTMLButtonElement>(btnId);
  let active = btn.classList.contains('active');

  btn.addEventListener('click', () => {
    active = !active;
    btn.classList.toggle('active', active);
    onToggle(active);
  });

  // Apply initial state
  onToggle(active);
  return () => active;
}

// ── Datetime helpers ─────────────────────────────────────────────────────────

function nowUtcLocal(): string {
  const now = new Date();
  const utcMs = now.getTime() - now.getTimezoneOffset() * 60_000;
  return new Date(utcMs).toISOString().slice(0, 16);
}

function datetimeInputToIso(value: string): string {
  return value.length >= 16 ? value + ':00Z' : new Date().toISOString();
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function toDatetimeLocal(d: Date): string {
  const utcMs = d.getTime() - d.getTimezoneOffset() * 60_000;
  return new Date(utcMs).toISOString().slice(0, 16);
}

function parseDatetimeLocal(value: string): Date {
  return new Date(value + ':00Z');
}

// ── Real-time polling ────────────────────────────────────────────────────────

let realtimePollTimer: ReturnType<typeof setInterval> | null = null;

// ── Main init ────────────────────────────────────────────────────────────────

export function initControls(deps: ControlDeps): void {
  const {
    fetchTrace,
    fetchRealtimeParams,
    fieldLineManager,
    showLoading,
    hideLoading,
    overlays,
    getCanvas,
    forceRender,
    camera,
  } = deps;

  // ── Camera presets ─────────────────────────────────────────────────────────
  const presets: Record<string, { pos: [number, number, number]; target?: [number, number, number] }> = {
    'cam-front':  { pos: [25, 0, 0] },                          // sunward (front)
    'cam-side':   { pos: [0, 22, 4] },                          // dusk side (cusps visible)
    'cam-top':    { pos: [0, 0, 28] },                          // north pole
    'cam-tail':   { pos: [-25, 5, 8] },                         // from magnetotail
    'cam-cusp':   { pos: [8, 14, 12], target: [2, 0, 3] },     // cusp close-up
    'cam-default': { pos: [18, 8, 12] },                        // default perspective
  };

  for (const [id, p] of Object.entries(presets)) {
    try {
      el<HTMLButtonElement>(id).addEventListener('click', () => camera.setView(p.pos, p.target));
    } catch { /* button may not exist yet */ }
  }

  // ── Bind sliders ──────────────────────────────────────────────────────────

  const getPdyn = bindSlider({
    sliderId: 'slider-pdyn',
    valueId: 'val-pdyn',
    decimals: 2,
    onChange: (v) => {
      overlays.magnetopause.update(v, getBz());
      overlays.bowShock.update(v, getBz());
      overlays.equatorialPlane.update(getDst(), v);
      overlays.solarWind.updateSpeed(v);
      overlays.convection.update(v, getBz(), getDst());
      overlays.plasmasphere.update(getDst(), v, getBz());
    },
  });

  const getDst = bindSlider({
    sliderId: 'slider-dst',
    valueId: 'val-dst',
    decimals: 0,
    onChange: (v) => {
      overlays.currentSheet.update(getBz(), v);
      overlays.equatorialPlane.update(v, getPdyn());
      overlays.convection.update(getPdyn(), getBz(), v);
      overlays.plasmasphere.update(v, getPdyn(), getBz());
    },
  });

  const getBz = bindSlider({
    sliderId: 'slider-bz',
    valueId: 'val-bz',
    decimals: 2,
    onChange: (v) => {
      overlays.magnetopause.update(getPdyn(), v);
      overlays.bowShock.update(getPdyn(), v);
      overlays.currentSheet.update(v, getDst());
      overlays.convection.update(getPdyn(), v, getDst());
      overlays.plasmasphere.update(getDst(), getPdyn(), v);
    },
  });

  const getBy = bindSlider({
    sliderId: 'slider-by',
    valueId: 'val-by',
    decimals: 2,
  });

  const getNLines = bindSlider({
    sliderId: 'slider-nlines',
    valueId: 'val-nlines',
    decimals: 0,
  });

  bindSlider({
    sliderId: 'slider-wire-opacity',
    valueId: 'val-wire-opacity',
    decimals: 2,
    onChange: (v) => {
      overlays.magnetopause.setWireOpacity(v);
      overlays.bowShock.setWireOpacity(v);
    },
  });

  // ── Seed preset buttons ───────────────────────────────────────────────────
  let seedPreset = 'classic';
  const seedBtns: Record<string, string> = {
    'seed-shells': 'classic',
    'seed-meridional': 'meridional',
    'seed-cusp': 'cusp',
    'seed-tail': 'tail',
    'seed-equatorial': 'equatorial',
    'seed-xz-plane': 'xz_plane',
    'seed-yz-plane': 'yz_plane',
  };
  for (const [btnId, preset] of Object.entries(seedBtns)) {
    try {
      el<HTMLButtonElement>(btnId).addEventListener('click', () => {
        seedPreset = preset;
        // Auto-switch camera for plane presets
        if (preset === 'equatorial') {
          camera.setView([0, 0, 28]);
        } else if (preset === 'xz_plane') {
          camera.setView([0, 28, 0]);
        } else if (preset === 'yz_plane') {
          camera.setView([28, 0, 0]);
        }
        scheduleTrace();
      });
    } catch { /* button may not exist */ }
  }

  // ── Datetime picker ───────────────────────────────────────────────────────
  const datetimeInput = el<HTMLInputElement>('datetime-input');
  datetimeInput.value = nowUtcLocal();

  function getDatetimeIso(): string {
    return datetimeInputToIso(datetimeInput.value);
  }

  // ── Real-time checkbox ────────────────────────────────────────────────────
  const realtimeCheckbox = el<HTMLInputElement>('realtime-checkbox');

  async function applyRealtimeParams() {
    setStatus('Fetching real-time data…', 'busy');
    const params = await fetchRealtimeParams();
    if (!params) {
      setStatus('Real-time fetch failed', 'error');
      return;
    }

    if (params.pdyn !== undefined) {
      const s = el<HTMLInputElement>('slider-pdyn');
      s.value = String(params.pdyn);
      s.dispatchEvent(new Event('input'));
    }
    if (params.dst !== undefined) {
      const s = el<HTMLInputElement>('slider-dst');
      s.value = String(params.dst);
      s.dispatchEvent(new Event('input'));
    }
    if (params.imf_bz !== undefined) {
      const s = el<HTMLInputElement>('slider-bz');
      s.value = String(params.imf_bz);
      s.dispatchEvent(new Event('input'));
    }
    if (params.imf_by !== undefined) {
      const s = el<HTMLInputElement>('slider-by');
      s.value = String(params.imf_by);
      s.dispatchEvent(new Event('input'));
    }
    if (params.datetime) {
      datetimeInput.value = params.datetime.slice(0, 16);
    }

    setStatus('Real-time params loaded', 'ok');
    await doTrace();
  }

  realtimeCheckbox.addEventListener('change', async () => {
    if (realtimeCheckbox.checked) {
      el<HTMLInputElement>('slider-pdyn').disabled = true;
      el<HTMLInputElement>('slider-dst').disabled = true;
      el<HTMLInputElement>('slider-bz').disabled = true;
      el<HTMLInputElement>('slider-by').disabled = true;
      datetimeInput.disabled = true;

      await applyRealtimeParams();
      realtimePollTimer = setInterval(applyRealtimeParams, 60_000);
    } else {
      el<HTMLInputElement>('slider-pdyn').disabled = false;
      el<HTMLInputElement>('slider-dst').disabled = false;
      el<HTMLInputElement>('slider-bz').disabled = false;
      el<HTMLInputElement>('slider-by').disabled = false;
      datetimeInput.disabled = false;

      if (realtimePollTimer !== null) {
        clearInterval(realtimePollTimer);
        realtimePollTimer = null;
      }
      setStatus('Manual mode', 'idle');
    }
  });

  // ── Overlay toggle buttons ────────────────────────────────────────────────

  bindToggleBtn('toggle-fieldlines', (v) => { fieldLineManager.group.visible = v; });
  bindToggleBtn('toggle-magnetopause', (v) => overlays.magnetopause.setVisible(v));
  bindToggleBtn('toggle-bowshock', (v) => overlays.bowShock.setVisible(v));
  bindToggleBtn('toggle-currentsheet', (v) => overlays.currentSheet.setVisible(v));
  bindToggleBtn('toggle-solarwind', (v) => overlays.solarWind.setVisible(v));
  bindToggleBtn('toggle-eqplane', (v) => overlays.equatorialPlane.setVisible(v));
  bindToggleBtn('toggle-polarcap', (v) => overlays.polarCaps.setVisible(v));
  bindToggleBtn('toggle-convection', (v) => overlays.convection.setVisible(v));
  bindToggleBtn('toggle-plasmasphere', (v) => overlays.plasmasphere.setVisible(v));

  const isDstTimelineOn = bindToggleBtn('toggle-dsttimeline', (v) => {
    if (!v) overlays.dstTimeline.setVisible(false);
  });

  // ── Color mode ────────────────────────────────────────────────────────────
  const colorModeSelect = el<HTMLSelectElement>('color-mode');
  colorModeSelect.addEventListener('change', () => {
    fieldLineManager.setColorMode(colorModeSelect.value as ColorMode);
  });

  // ── Summary panel ─────────────────────────────────────────────────────────

  function updateSummary(params: TraceParams, result: TraceResult) {
    el('sum-pdyn').textContent = params.pdyn.toFixed(2);
    el('sum-dst').textContent = String(params.dst);
    el('sum-bz').textContent = params.imf_bz.toFixed(2);
    el('sum-by').textContent = params.imf_by.toFixed(2);
    el('sum-tilt').textContent = result.tilt_deg.toFixed(1);
    el('sum-lines').textContent = String(result.field_lines.length);
    el('sum-closed').textContent = String(result.n_closed);
    el('sum-open').textContent = String(result.n_open);
  }

  function updateSummaryParams(params: TraceParams) {
    el('sum-pdyn').textContent = params.pdyn.toFixed(2);
    el('sum-dst').textContent = String(params.dst);
    el('sum-bz').textContent = params.imf_bz.toFixed(2);
    el('sum-by').textContent = params.imf_by.toFixed(2);
  }

  // ── Update overlays after a trace ─────────────────────────────────────────

  function updateOverlaysFromResult(params: TraceParams, result: TraceResult) {
    overlays.magnetopause.update(params.pdyn, params.imf_bz);
    overlays.bowShock.update(params.pdyn, params.imf_bz);
    overlays.currentSheet.update(params.imf_bz, params.dst);
    overlays.solarWind.updateSpeed(params.pdyn);
    overlays.equatorialPlane.update(params.dst, params.pdyn);
    overlays.polarCaps.update(result.tilt_deg, params.imf_bz, params.pdyn);
    overlays.convection.update(params.pdyn, params.imf_bz, params.dst);
    overlays.plasmasphere.update(params.dst, params.pdyn, params.imf_bz);
  }

  // ── Trace action ──────────────────────────────────────────────────────────
  const traceBtn = el<HTMLButtonElement>('trace-btn');

  async function doTrace() {
    const params: TraceParams & { seed_preset: string } = {
      pdyn: getPdyn(),
      dst: getDst(),
      imf_bz: getBz(),
      imf_by: getBy(),
      datetime: getDatetimeIso(),
      n_lines: getNLines(),
      seed_preset: seedPreset,
    };

    traceBtn.disabled = true;
    showLoading();
    setStatus('Tracing field lines…', 'busy');
    updateSummaryParams(params);

    try {
      const result = await fetchTrace(params);
      if (!result) {
        setStatus('Trace failed — check backend', 'error');
        return;
      }

      fieldLineManager.update(result.field_lines);
      updateSummary(params, result);
      updateOverlaysFromResult(params, result);

      const stats = computeStats(result.field_lines);
      setStatus(
        `Done — ${stats.total} lines (${stats.closed} closed, ${stats.open} open)`,
        'ok',
      );
    } catch (err) {
      console.error('[doTrace]', err);
      setStatus('Unexpected error — see console', 'error');
    } finally {
      traceBtn.disabled = false;
      hideLoading();
    }
  }

  traceBtn.addEventListener('click', doTrace);

  // ── Auto-trace on slider change (debounced) ───────────────────────────────
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;

  function scheduleTrace() {
    if (realtimeCheckbox.checked) return;
    if (debounceTimer !== null) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(doTrace, 800);
  }

  for (const id of ['slider-pdyn', 'slider-dst', 'slider-bz', 'slider-by']) {
    const s = el<HTMLInputElement>(id);
    s.addEventListener('input', scheduleTrace);
    s.addEventListener('change', scheduleTrace);
  }
  datetimeInput.addEventListener('change', scheduleTrace);

  // ── Animation ─────────────────────────────────────────────────────────────

  const animStartInput = el<HTMLInputElement>('anim-start');
  const animEndInput = el<HTMLInputElement>('anim-end');
  const animStepsSlider = el<HTMLInputElement>('slider-anim-steps');
  const animStepsVal = el<HTMLElement>('val-anim-steps');
  const animSpeedSlider = el<HTMLInputElement>('slider-anim-speed');
  const animSpeedVal = el<HTMLElement>('val-anim-speed');
  const animPlayBtn = el<HTMLButtonElement>('anim-play-btn');
  const animStopBtn = el<HTMLButtonElement>('anim-stop-btn');
  const animProgressWrap = el<HTMLElement>('anim-progress-wrap');
  const animProgressFill = el<HTMLElement>('anim-progress-fill');
  const animFrameLabel = el<HTMLElement>('anim-frame-label');
  const animTimeLabel = el<HTMLElement>('anim-time-label');
  const exportBtn = el<HTMLButtonElement>('export-mp4-btn');

  const now = new Date();
  const dayAgo = new Date(now.getTime() - 24 * 3600_000);
  animEndInput.value = toDatetimeLocal(now);
  animStartInput.value = toDatetimeLocal(dayAgo);

  animStepsSlider.addEventListener('input', () => {
    animStepsVal.textContent = animStepsSlider.value;
  });
  animSpeedSlider.addEventListener('input', () => {
    animSpeedVal.textContent = parseFloat(animSpeedSlider.value).toFixed(2) + 'x';
  });

  el<HTMLButtonElement>('preset-24h').addEventListener('click', () => {
    const n = new Date();
    animEndInput.value = toDatetimeLocal(n);
    animStartInput.value = toDatetimeLocal(new Date(n.getTime() - 24 * 3600_000));
  });
  el<HTMLButtonElement>('preset-7d').addEventListener('click', () => {
    const n = new Date();
    animEndInput.value = toDatetimeLocal(n);
    animStartInput.value = toDatetimeLocal(new Date(n.getTime() - 7 * 24 * 3600_000));
  });
  el<HTMLButtonElement>('preset-30d').addEventListener('click', () => {
    const n = new Date();
    animEndInput.value = toDatetimeLocal(n);
    animStartInput.value = toDatetimeLocal(new Date(n.getTime() - 30 * 24 * 3600_000));
  });

  // ── Frame cache ───────────────────────────────────────────────────────────

  interface CachedFrame {
    params: TraceParams;
    result: TraceResult;
    displayStr: string;
  }

  let frameCache: CachedFrame[] = [];
  let animRunning = false;
  let animCancelled = false;

  function setAnimUI(mode: 'idle' | 'rendering' | 'playing' | 'exporting') {
    const replayBtn = el<HTMLButtonElement>('anim-replay-btn');

    if (mode === 'idle') {
      animPlayBtn.disabled = false;
      animPlayBtn.textContent = 'Render Frames';
      replayBtn.disabled = frameCache.length === 0;
      animStopBtn.disabled = true;
      traceBtn.disabled = false;
      exportBtn.disabled = frameCache.length === 0;
    } else if (mode === 'rendering') {
      animPlayBtn.disabled = true;
      animPlayBtn.textContent = 'Rendering…';
      replayBtn.disabled = true;
      animStopBtn.disabled = false;
      traceBtn.disabled = true;
      exportBtn.disabled = true;
    } else if (mode === 'playing') {
      animPlayBtn.disabled = true;
      replayBtn.disabled = true;
      animStopBtn.disabled = false;
      traceBtn.disabled = true;
      exportBtn.disabled = true;
    } else if (mode === 'exporting') {
      animPlayBtn.disabled = true;
      replayBtn.disabled = true;
      animStopBtn.disabled = true;
      traceBtn.disabled = true;
      exportBtn.disabled = true;
    }
  }

  animStopBtn.addEventListener('click', () => {
    animCancelled = true;
  });

  function showFrame(frame: CachedFrame) {
    datetimeInput.value = frame.params.datetime.slice(0, 16);
    fieldLineManager.update(frame.result.field_lines);
    updateSummary(frame.params, frame.result);
    updateOverlaysFromResult(frame.params, frame.result);
  }

  const stormProfileCb = el<HTMLInputElement>('storm-profile-cb');

  /**
   * Generate storm-modulated parameters at fractional time t ∈ [0, 1].
   * Models a classic CME-driven storm:
   *   1. Sudden commencement: Pdyn spike at t ≈ 0.15
   *   2. Main phase: Bz turns strongly southward, Dst drops (t ≈ 0.15–0.55)
   *   3. Recovery: Bz recovers, Dst slowly returns (t ≈ 0.55–1.0)
   */
  function stormParams(t: number, basePdyn: number, baseDst: number, baseBz: number, baseBy: number) {
    // Sudden commencement pulse (sharp Pdyn spike)
    const scPulse = Math.exp(-Math.pow((t - 0.15) / 0.04, 2));
    // Main phase Bz turning: southward from ~0.1 to 0.55, peak at 0.3
    const bzTurn = Math.exp(-Math.pow((t - 0.3) / 0.15, 2));
    // Dst main phase: minimum at t ≈ 0.5, asymmetric recovery
    const dstDrop = t < 0.5
      ? Math.exp(-Math.pow((t - 0.5) / 0.2, 2))
      : Math.exp(-Math.pow((t - 0.5) / 0.35, 2));

    return {
      pdyn: basePdyn + basePdyn * 3 * scPulse + basePdyn * 0.8 * bzTurn,
      dst: baseDst - 120 * dstDrop,
      imf_bz: baseBz - 15 * bzTurn,
      imf_by: baseBy + 5 * bzTurn * Math.sin(t * Math.PI * 4),
    };
  }

  // Render all frames, populate Dst timeline, then auto-play
  animPlayBtn.addEventListener('click', async () => {
    if (animRunning) return;
    animRunning = true;
    animCancelled = false;
    setAnimUI('rendering');
    animProgressWrap.style.display = 'block';

    const tStart = parseDatetimeLocal(animStartInput.value).getTime();
    const tEnd = parseDatetimeLocal(animEndInput.value).getTime();
    const steps = parseInt(animStepsSlider.value, 10);

    if (tEnd <= tStart || steps < 2) {
      setStatus('Invalid animation range', 'error');
      animRunning = false;
      setAnimUI('idle');
      return;
    }

    const dt = (tEnd - tStart) / (steps - 1);
    const useStorm = stormProfileCb.checked;
    const basePdyn = getPdyn();
    const baseDst = getDst();
    const baseBz = getBz();
    const baseBy = getBy();

    frameCache = [];
    showLoading();

    for (let i = 0; i < steps; i++) {
      if (animCancelled) break;

      const frameTime = new Date(tStart + i * dt);
      const isoStr = frameTime.toISOString();
      const displayStr = isoStr.slice(0, 16).replace('T', ' ') + ' UTC';

      animFrameLabel.textContent = `Rendering ${i + 1} / ${steps}`;
      animTimeLabel.textContent = displayStr;
      animProgressFill.style.width = `${((i + 1) / steps) * 100}%`;

      let params: TraceParams;
      if (useStorm) {
        const tFrac = i / (steps - 1);
        const sp = stormParams(tFrac, basePdyn, baseDst, baseBz, baseBy);
        params = { pdyn: sp.pdyn, dst: sp.dst, imf_bz: sp.imf_bz, imf_by: sp.imf_by, datetime: isoStr };
      } else {
        params = { pdyn: basePdyn, dst: baseDst, imf_bz: baseBz, imf_by: baseBy, datetime: isoStr };
      }

      setStatus(`Rendering frame ${i + 1}/${steps}…`, 'busy');

      try {
        const result = await fetchTrace(params);
        if (result && !animCancelled) {
          frameCache.push({ params, result, displayStr });
        }
      } catch (err) {
        console.error('[render frame]', err);
      }
    }

    hideLoading();

    if (animCancelled || frameCache.length === 0) {
      setStatus(animCancelled ? 'Render cancelled' : 'No frames rendered', 'error');
      animRunning = false;
      setAnimUI('idle');
      return;
    }

    // Populate Dst timeline
    if (isDstTimelineOn()) {
      const times = frameCache.map((f) => new Date(f.params.datetime));
      const dstValues = frameCache.map((f) => f.params.dst);
      overlays.dstTimeline.setData(times, dstValues);
      overlays.dstTimeline.setVisible(true);
    }

    setStatus(`Rendered ${frameCache.length} frames — playing…`, 'ok');
    await playCache();

    animRunning = false;
    setAnimUI('idle');
  });

  async function playCache() {
    if (frameCache.length === 0) return;

    animCancelled = false;
    setAnimUI('playing');
    animProgressWrap.style.display = 'block';

    const speed = parseFloat(animSpeedSlider.value);
    const frameDelay = 200 / speed;

    for (let i = 0; i < frameCache.length; i++) {
      if (animCancelled) break;

      const frame = frameCache[i];
      animFrameLabel.textContent = `Frame ${i + 1} / ${frameCache.length}`;
      animTimeLabel.textContent = frame.displayStr;
      animProgressFill.style.width = `${((i + 1) / frameCache.length) * 100}%`;

      showFrame(frame);

      if (isDstTimelineOn()) {
        overlays.dstTimeline.setCurrentIndex(i);
      }

      setStatus(`Playing ${i + 1}/${frameCache.length} — ${frame.displayStr}`, 'ok');

      if (i < frameCache.length - 1 && !animCancelled) {
        await sleep(frameDelay);
      }
    }

    if (!animCancelled) {
      setStatus(`Playback complete (${frameCache.length} frames cached)`, 'ok');
    } else {
      setStatus('Paused', 'idle');
    }
  }

  el<HTMLButtonElement>('anim-replay-btn').addEventListener('click', async () => {
    if (animRunning) return;
    animRunning = true;
    await playCache();
    animRunning = false;
    setAnimUI('idle');
  });

  // ── MP4 Export ────────────────────────────────────────────────────────────

  const exportProgressWrap = el<HTMLElement>('export-progress-wrap');
  const exportProgressFill = el<HTMLElement>('export-progress-fill');
  const exportStatusLabel = el<HTMLElement>('export-status-label');
  const exportPctLabel = el<HTMLElement>('export-pct-label');

  exportBtn.addEventListener('click', async () => {
    if (frameCache.length === 0) return;
    if (animRunning) return;
    animRunning = true;

    setAnimUI('exporting');
    exportProgressWrap.style.display = 'block';
    exportProgressFill.style.width = '0%';
    exportStatusLabel.textContent = 'Encoding frames…';
    exportPctLabel.textContent = '0%';
    setStatus('Exporting MP4…', 'busy');

    const canvas = getCanvas();
    const fps = 15;
    const total = frameCache.length;

    try {
      await exportMp4(
        canvas,
        async (idx: number) => {
          const frame = frameCache[idx];
          showFrame(frame);
          forceRender();

          if (isDstTimelineOn()) {
            overlays.dstTimeline.setCurrentIndex(idx);
          }
        },
        total,
        fps,
        {
          onProgress(done, totalF) {
            const pct = Math.round((done / totalF) * 100);
            exportProgressFill.style.width = `${pct}%`;
            exportPctLabel.textContent = `${pct}%`;
            exportStatusLabel.textContent = `Encoding ${done}/${totalF}…`;
          },
          onComplete(_blob, filename) {
            setStatus(`Exported ${filename} (${total} frames)`, 'ok');
            exportStatusLabel.textContent = 'Export complete!';
            exportPctLabel.textContent = '100%';
          },
          onError(msg) {
            setStatus(`Export failed: ${msg}`, 'error');
            exportStatusLabel.textContent = msg;
          },
        },
      );
    } catch (err) {
      console.error('[export-mp4]', err);
      setStatus('Export error — see console', 'error');
    }

    setTimeout(() => {
      exportProgressWrap.style.display = 'none';
    }, 3000);

    animRunning = false;
    setAnimUI('idle');
  });

  // ── Initial state ─────────────────────────────────────────────────────────
  setStatus('Ready — click Trace to begin', 'idle');

  updateSummaryParams({
    pdyn: getPdyn(),
    dst: getDst(),
    imf_bz: getBz(),
    imf_by: getBy(),
    datetime: getDatetimeIso(),
  });

  // Auto-trace on load
  doTrace();
}
