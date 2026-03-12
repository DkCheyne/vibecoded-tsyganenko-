/**
 * mock-backend.ts — Offline mock for development without the FastAPI backend.
 *
 * Usage: import and call `enableMockBackend()` before initControls() in main.ts
 * to intercept fetch('/api/trace') calls and return synthetic field lines.
 *
 * This is NOT imported by default — it is a development utility only.
 */

export interface MockFieldLine {
  points: Array<[number, number, number]>;
  closed: boolean;
}

/**
 * Generate a synthetic dipole field line starting from a given L-shell and
 * magnetic longitude. Uses the analytic dipole formula:
 *   r = L * cos²(λ)
 * where λ is the magnetic latitude.
 */
function syntheticDipoleLine(
  L: number,
  phi: number,
  tiltDeg: number,
): MockFieldLine {
  const tilt = (tiltDeg * Math.PI) / 180;
  const points: Array<[number, number, number]> = [];
  const steps = 80;

  for (let i = 0; i <= steps; i++) {
    // Magnetic latitude from -π/2 to +π/2
    const lambda = (i / steps) * Math.PI - Math.PI / 2;
    const r = L * Math.cos(lambda) ** 2;
    if (r < 1.0) continue; // inside Earth

    // Dipole coordinates (no tilt)
    const x0 = r * Math.cos(lambda) * Math.cos(phi);
    const y0 = r * Math.cos(lambda) * Math.sin(phi);
    const z0 = r * Math.sin(lambda);

    // Apply dipole tilt (rotation about Y axis)
    const x = x0 * Math.cos(tilt) + z0 * Math.sin(tilt);
    const z = -x0 * Math.sin(tilt) + z0 * Math.cos(tilt);

    points.push([x, y0, z]);
  }

  const closed = L <= 10;
  return { points, closed };
}

/**
 * Generate a set of synthetic field lines for mock display.
 */
export function generateMockFieldLines(
  nLines = 64,
  tiltDeg = 15,
): MockFieldLine[] {
  const lines: MockFieldLine[] = [];

  // Closed field lines — inner magnetosphere
  const closedL = [3, 4, 5, 6, 7, 8];
  const nPhi = Math.ceil((nLines * 0.6) / closedL.length);

  for (const L of closedL) {
    for (let ip = 0; ip < nPhi; ip++) {
      const phi = (ip / nPhi) * 2 * Math.PI;
      const fl = syntheticDipoleLine(L, phi, tiltDeg);
      if (fl.points.length >= 2) lines.push(fl);
    }
  }

  // Open / tail field lines — stretched
  const nOpen = nLines - lines.length;
  for (let i = 0; i < nOpen; i++) {
    const phi = (i / nOpen) * 2 * Math.PI;
    const fl = syntheticDipoleLine(12 + Math.random() * 3, phi, tiltDeg);
    fl.closed = false;
    if (fl.points.length >= 2) lines.push(fl);
  }

  return lines;
}

type JsonValue = null | boolean | number | string | JsonValue[] | { [k: string]: JsonValue };

function jsonResponse(body: JsonValue, init?: ResponseInit): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
}

/**
 * Intercept fetch() calls to /api/* and return mock responses.
 * Call this once before any fetch calls are made.
 *
 * Endpoints mocked:
 *   - POST /api/trace  -> { field_lines: [{points, closed}], tilt_deg, n_closed, n_open }
 *   - GET  /api/params -> { pdyn, dst, imf_by, imf_bz, datetime }
 */
export function enableMockBackend(opts?: { nLines?: number; tiltDeg?: number }): void {
  const nLines = opts?.nLines ?? 96;
  const tiltDeg = opts?.tiltDeg ?? 15;

  const originalFetch = globalThis.fetch.bind(globalThis);

  globalThis.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;

    // Only intercept same-origin API calls
    if (!url.startsWith('/api/')) {
      return originalFetch(input as any, init);
    }

    // /api/trace
    if (url === '/api/trace') {
      const method = (init?.method ?? 'GET').toUpperCase();
      if (method !== 'POST') {
        return jsonResponse({ error: 'mock backend: /api/trace expects POST' }, { status: 405 });
      }

      const fieldLines = generateMockFieldLines(nLines, tiltDeg);
      const nClosed = fieldLines.reduce((acc, fl) => acc + (fl.closed ? 1 : 0), 0);
      const nOpen = fieldLines.length - nClosed;

      // Match the frontend’s expected shape as closely as possible.
      return jsonResponse({
        field_lines: fieldLines as unknown as JsonValue,
        tilt_deg: tiltDeg,
        n_closed: nClosed,
        n_open: nOpen,
      } as JsonValue);
    }

    // /api/params (real-time params)
    if (url === '/api/params') {
      const now = new Date();
      return jsonResponse({
        pdyn: 2.0,
        dst: -10,
        imf_bz: 2.0,
        imf_by: 0.0,
        datetime: now.toISOString(),
      });
    }

    return jsonResponse({ error: `mock backend: unhandled endpoint ${url}` }, { status: 404 });
  };
}
