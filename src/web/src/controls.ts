/**
 * controls.ts — Control panel logic for the magnetosphere visualizer.
 *
 * Wires up HTML sliders, datetime picker, real-time checkbox, and the
 * Trace button to the backend API.  Updates the summary panel and field
 * line display on each successful fetch.
 *
 * No external UI framework — plain TypeScript DOM manipulation only.
 */

import type { TraceParams, TraceResult } from './main';
import type { FieldLineManager } from './fieldlines';
import { computeStats } from './fieldlines';

// ── Dependency injection interface ────────────────────────────────────────────

export interface ControlDeps {
  fetchTrace: (params: TraceParams) => Promise<TraceResult | null>;
  fetchRealtimeParams: () => Promise<Partial<TraceParams> | null>;
  fieldLineManager: FieldLineManager;
  showLoading: () => void;
  hideLoading: () => void;
  updateMagnetopauseSize: (pdyn: number) => void;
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

// ── Slider binding helper ─────────────────────────────────────────────────────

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

  function refresh() {
    const v = parseFloat(slider.value);
    display.textContent = v.toFixed(b.decimals) + (b.suffix ?? '');
    b.onChange?.(v);
  }

  slider.addEventListener('input', refresh);
  refresh(); // initialise display
  return () => parseFloat(slider.value);
}

// ── Datetime helpers ──────────────────────────────────────────────────────────

function nowUtcLocal(): string {
  // datetime-local input expects "YYYY-MM-DDTHH:MM" in local time,
  // but we want to default to current UTC expressed as local.
  const now = new Date();
  // Shift to UTC by subtracting timezone offset
  const utcMs = now.getTime() - now.getTimezoneOffset() * 60_000;
  return new Date(utcMs).toISOString().slice(0, 16);
}

function datetimeInputToIso(value: string): string {
  // value is "YYYY-MM-DDTHH:MM" — treat as UTC
  return value.length >= 16 ? value + ':00Z' : new Date().toISOString();
}

// ── Real-time polling ─────────────────────────────────────────────────────────

let realtimePollTimer: ReturnType<typeof setInterval> | null = null;

// ── Main init ─────────────────────────────────────────────────────────────────

export function initControls(deps: ControlDeps): void {
  const {
    fetchTrace,
    fetchRealtimeParams,
    fieldLineManager,
    showLoading,
    hideLoading,
    updateMagnetopauseSize,
  } = deps;

  // ── Bind sliders ────────────────────────────────────────────────────────────
  const getPdyn = bindSlider({
    sliderId: 'slider-pdyn',
    valueId: 'val-pdyn',
    decimals: 2,
    onChange: (v) => updateMagnetopauseSize(v),
  });

  const getDst = bindSlider({
    sliderId: 'slider-dst',
    valueId: 'val-dst',
    decimals: 0,
  });

  const getBz = bindSlider({
    sliderId: 'slider-bz',
    valueId: 'val-bz',
    decimals: 2,
  });

  const getBy = bindSlider({
    sliderId: 'slider-by',
    valueId: 'val-by',
    decimals: 2,
  });

  // ── Datetime picker ─────────────────────────────────────────────────────────
  const datetimeInput = el<HTMLInputElement>('datetime-input');
  datetimeInput.value = nowUtcLocal();

  function getDatetimeIso(): string {
    return datetimeInputToIso(datetimeInput.value);
  }

  // ── Real-time checkbox ──────────────────────────────────────────────────────
  const realtimeCheckbox = el<HTMLInputElement>('realtime-checkbox');

  async function applyRealtimeParams() {
    setStatus('Fetching real-time data…', 'busy');
    const params = await fetchRealtimeParams();
    if (!params) {
      setStatus('Real-time fetch failed', 'error');
      return;
    }

    // Update sliders if values are present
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
      // Convert ISO to datetime-local format
      datetimeInput.value = params.datetime.slice(0, 16);
    }

    setStatus('Real-time params loaded', 'ok');
  }

  realtimeCheckbox.addEventListener('change', async () => {
    if (realtimeCheckbox.checked) {
      // Disable manual inputs
      el<HTMLInputElement>('slider-pdyn').disabled = true;
      el<HTMLInputElement>('slider-dst').disabled = true;
      el<HTMLInputElement>('slider-bz').disabled = true;
      el<HTMLInputElement>('slider-by').disabled = true;
      datetimeInput.disabled = true;

      await applyRealtimeParams();

      // Poll every 60 s
      realtimePollTimer = setInterval(applyRealtimeParams, 60_000);
    } else {
      // Re-enable manual inputs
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

  // ── Summary panel update ────────────────────────────────────────────────────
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

  // ── Trace action ────────────────────────────────────────────────────────────
  const traceBtn = el<HTMLButtonElement>('trace-btn');

  async function doTrace() {
    const params: TraceParams = {
      pdyn: getPdyn(),
      dst: getDst(),
      imf_bz: getBz(),
      imf_by: getBy(),
      datetime: getDatetimeIso(),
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

      // Update 3D display
      fieldLineManager.update(result.field_lines);

      // Update summary
      updateSummary(params, result);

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

  // ── Auto-trace on slider change (debounced) ─────────────────────────────────
  let debounceTimer: ReturnType<typeof setTimeout> | null = null;

  function scheduleTrace() {
    if (realtimeCheckbox.checked) return; // real-time mode handles its own timing
    if (debounceTimer !== null) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(doTrace, 800);
  }

  for (const id of ['slider-pdyn', 'slider-dst', 'slider-bz', 'slider-by']) {
    el<HTMLInputElement>(id).addEventListener('change', scheduleTrace);
  }

  datetimeInput.addEventListener('change', scheduleTrace);

  // ── Initial status ──────────────────────────────────────────────────────────
  setStatus('Ready — click Trace to begin', 'idle');

  // Initialise summary with default values
  updateSummaryParams({
    pdyn: getPdyn(),
    dst: getDst(),
    imf_bz: getBz(),
    imf_by: getBy(),
    datetime: getDatetimeIso(),
  });
}
