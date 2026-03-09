# Implementation White Paper: Solar Wind & Geomagnetic Data Pipeline

**Scope.** This document specifies the *implementation-level* data pipeline that supplies upstream driving parameters to the GPU-accelerated Tsyganenko-class magnetospheric field simulation. The pipeline ingests (i) near-real-time solar wind plasma and IMF measurements, (ii) geomagnetic indices (Dst), and (iii) historical solar wind products for backfill and reproducibility. It then derives the canonical parameter set required by Tsyganenko external field models (e.g., T96, TS04) and exposes it to the rest of the repository as a single typed object.

**Primary coordinate and unit policy.** The simulation’s primary physics frame is **GSM** (Russell, 1971; Hapgood, 1992). However, the upstream data sources provide IMF vectors in their own published frames (often GSE-like or instrument frames). This pipeline therefore treats the upstream IMF components as *source-frame components* and only labels them as GSM once the repository’s coordinate transform layer has been applied (see “Assumptions” below). Magnetic field is in **nT**, distance in **$R_E$**, pressure in **nPa**, and angles are **radians internally** (degrees may appear only in tables), consistent with [`project_spec.md`](../../project_spec.md).

**Repository context.**
- High-level system context and required inputs: [`project_spec.md`](../../project_spec.md) §4 (Data Ingestion).
- External model inputs and their physical meaning: [Tsyganenko Models (Theory)](../theory/tsyganenko_models.md).
- Coordinate frame definitions and why GSM is primary: [Field Line Tracing (Theory)](../theory/field_line_tracing.md) (frame policy section) and references therein.
- Verification report for this pipeline: [Verification](../verification/data_pipeline_verification.md) (forthcoming).
- Closely related implementation docs: [Server API](./server_api.md) (forthcoming), [Coordinate Transforms](./coords.md) (forthcoming).

**Assumptions (explicit).**
1. **DSCOVR real-time products** are fetched from NOAA SWPC’s public “products” endpoints under `https://services.swpc.noaa.gov/products/solar-wind/` (NOAA SWPC, product documentation; see repository source list in `AGENT.md`). The exact JSON schema is treated as an external contract and must be validated at runtime.
2. **Dst** is fetched from Kyoto WDC endpoints under `https://wdc.kugi.kyoto-u.ac.jp/` (Kyoto WDC, Dst service). The pipeline treats Dst as an hourly index in nT.
3. **Historical solar wind** is fetched from NASA OMNI (OMNIWeb / CDAWeb) (NASA OMNI, service documentation). The pipeline uses OMNI primarily for backfill and reproducibility, not for lowest-latency operations.
4. **IMF coordinate labeling.** Many real-time feeds provide IMF components in a solar-ecliptic frame (commonly GSE) rather than GSM. This pipeline stores the components as provided and records the source frame; conversion to GSM is performed by the repository’s coordinate transform layer (Russell, 1971; Hapgood, 1992). If the upstream feed explicitly states GSM, the pipeline may mark it as GSM; otherwise it must not silently relabel.
5. **Dynamic pressure derivation** uses the standard kinetic definition $P_{\mathrm{dyn}}=\rho V^2$ with $\rho=m_p n$ for a proton plasma (Tsyganenko, 1995, input definition context; OMNI parameter definitions). If alpha/heavy-ion corrections are desired, they must be implemented explicitly and documented; this pipeline defaults to proton-only unless the source provides a corrected pressure product.

---

## 1. Notation

### 1.1 Notation table

All variables are defined here before first use. Unless stated otherwise, vectors are intended for GSM usage downstream, but may be stored in a source frame at ingestion time (Assumption 4).

| Symbol | Units | Definition |
|---|---:|---|
| $t$ | UTC | Timestamp (ISO 8601) associated with a measurement or derived parameter |
| $\Delta t$ | s | Age of a cached value relative to “now” |
| $n_p$ | cm$^{-3}$ | Solar wind proton number density |
| $V$ | km/s | Solar wind bulk speed magnitude |
| $\mathbf{V}$ | km/s | Solar wind bulk velocity vector (if available) |
| $\mathbf{B}_{\mathrm{IMF}}$ | nT | IMF vector as provided by source (frame recorded separately) |
| $B_x, B_y, B_z$ | nT | IMF components in the recorded source frame (often GSE; sometimes GSM) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure derived from $n_p$ and $V$ (Eq. (2)) |
| $\rho$ | kg/m$^3$ | Mass density, $\rho=m_p n$ (Eq. (1)) |
| $m_p$ | kg | Proton mass (constant; see CODATA; do not hardcode without citation) |
| $\mathrm{Dst}$ | nT | Disturbance storm time index (Kyoto WDC) |
| $\tau_{\mathrm{TTL}}$ | s | Cache time-to-live (TTL) for a given product |
| $Q$ | – | Data quality flag (source-specific; stored but not interpreted unless documented) |

### 1.2 Coordinate frames (implementation-facing)

GSM is the primary simulation frame (Russell, 1971; Hapgood, 1992). The ingestion layer must therefore:
- record the *source frame* for IMF components (e.g., “GSE”, “GSM”, “unknown”),
- avoid silently converting frames unless the conversion is explicitly implemented and tested,
- provide downstream code enough metadata to perform correct transforms.

This is particularly important because Tsyganenko external models are formulated in GSM (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005), and incorrect IMF frame labeling can produce qualitatively wrong magnetospheric configurations.

---

## 2. Data sources

### 2.1 NOAA SWPC DSCOVR real-time JSON endpoints (plasma, mag)

**Purpose.** Provide low-latency solar wind plasma and IMF measurements suitable for real-time visualization and “nowcasting” of magnetospheric configuration.

**Endpoint family.** NOAA SWPC publishes real-time products under:

- Base: `https://services.swpc.noaa.gov/products/solar-wind/`
- Plasma product (typical): `.../plasma-<cadence>.json`
- Magnetometer product (typical): `.../mag-<cadence>.json`

The repository must treat the exact filenames as configuration, not as hardcoded constants, because SWPC product naming and cadence variants can change.

**Schema expectations (implementation contract).**
- The JSON is typically an array-of-arrays or array-of-objects with a header row/fields and subsequent data rows.
- Each record includes a timestamp and measured quantities (e.g., density, speed, temperature for plasma; $B_x,B_y,B_z$ and $|B|$ for mag).
- Missing values may appear as `null`, empty strings, or sentinel values; the parser must normalize these to `None` and propagate “missingness” to derivation logic.

**Latency and cadence.** SWPC real-time products are near-real-time but not instantaneous; latency can be on the order of minutes. The pipeline must therefore:
- accept that the newest record may be older than “now”,
- compute and expose staleness $\Delta t$,
- avoid extrapolation unless explicitly requested.

**Citation note.** SWPC product definitions are operational documentation rather than journal literature; for the physics usage of these parameters in Tsyganenko models, see Tsyganenko (1995) and Tsyganenko & Sitnov (2005).

### 2.2 Kyoto WDC Dst index (near-real-time)

**Purpose.** Provide the Dst index used as a proxy for ring current intensity in Tsyganenko models (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).

**Endpoint family.** Kyoto WDC publishes Dst products under:

- Base: `https://wdc.kugi.kyoto-u.ac.jp/`
- Real-time Dst pages and/or ASCII tables (exact URL patterns vary by product and year)

**Parsing considerations.**
- Kyoto products are often HTML pages or fixed-width ASCII tables rather than JSON.
- The parser must be robust to minor formatting changes and should prefer machine-readable endpoints when available.
- Dst is typically hourly; the pipeline must define how to map an hourly index to a minute-resolution simulation time (see §4.3).

**Scientific context.** Dst is a global index derived from low-latitude magnetometer stations and is widely used as a storm-time proxy (Tsyganenko, 1995). The pipeline does not re-derive Dst; it only ingests and time-aligns it.

### 2.3 NASA OMNI historical solar wind (OMNIWeb / CDAWeb)

**Purpose.** Provide historical, quality-controlled solar wind and IMF parameters for:
- reproducible case studies,
- backfilling gaps when real-time feeds are unavailable,
- verification and regression testing of the simulation pipeline.

**Service family.**
- OMNIWeb: `https://omniweb.gsfc.nasa.gov/`
- CDAWeb (CDF access): `https://cdaweb.gsfc.nasa.gov/`

**Implementation policy.**
- OMNI ingestion is typically not “every minute forever” in real time; it is used on-demand for specified time ranges.
- The pipeline should support a “historical mode” where a time interval is requested and the returned series is cached locally for repeat runs.

**Frame and parameter definitions.** OMNI provides IMF components in specified frames (often GSM and/or GSE depending on product). The pipeline must store the frame metadata and not assume equivalence (Russell, 1971; Hapgood, 1992).

---

## 3. Ingestion flow (async HTTP fetch → parse → derive → cache)

### 3.1 Overview

The ingestion subsystem is designed as a *non-blocking* producer of a canonical parameter object. The core loop is:

1. **Async fetch**: concurrently request plasma, mag, and Dst endpoints.
2. **Parse**: validate schema, normalize missing values, and extract the newest usable record(s).
3. **Derive**: compute derived parameters (notably $P_{\mathrm{dyn}}$) and time-align indices.
4. **Cache**: persist raw and derived values to a JSON file cache with staleness tracking.
5. **Serve**: provide the latest `SolarWindParams` to the simulation engine and API server.

This flow is consistent with the repository’s real-time architecture described in [`project_spec.md`](../../project_spec.md) and supports the external model parameterization described in [Tsyganenko Models (Theory)](../theory/tsyganenko_models.md).

### 3.2 Async fetch stage

**Concurrency model.** Use an asynchronous HTTP client (e.g., `aiohttp` or `httpx` in async mode) to fetch multiple endpoints concurrently. The implementation must:
- set per-request timeouts (connect + read),
- limit retries to avoid thundering herds,
- record fetch errors and propagate them to the status API.

**Determinism and reproducibility.** For historical mode (OMNI), the fetch stage should accept an explicit time range and store the retrieved payload in the cache keyed by (source, product, start, end). This enables exact replay of a case study.

### 3.3 Parse stage

**Schema validation.** Each source has a distinct schema. The parser must:
- detect header rows and map column names to canonical fields,
- parse timestamps into timezone-aware UTC datetimes,
- coerce numeric fields to floats,
- treat missing/sentinel values as `None`.

**Time selection.** For real-time feeds, the parser typically selects the newest record with all required fields present. If the newest record is missing a required field, the parser should search backward within a bounded window (e.g., last $N$ records) to find a usable record, and record that it is not the newest.

### 3.4 Derive stage

The derive stage produces a canonical parameter set required by Tsyganenko models (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The key derived quantity is $P_{\mathrm{dyn}}$ (Eq. (2)). Dst is time-aligned (see §4.3). IMF components are passed through with frame metadata.

### 3.5 Cache stage

The cache stage persists:
- raw source payloads (optional but recommended for debugging),
- parsed records (timestamped),
- derived canonical parameters,
- staleness metadata and source provenance.

The cache is a JSON file cache with TTL and staleness tracking (§5). This is intentionally simple and portable; higher-throughput deployments may later add SQLite/Redis, but the white paper here specifies the JSON cache required by the task.

---

## 4. Parameter derivation

### 4.1 Dynamic pressure from density and speed

**Physical definition.** Solar wind dynamic pressure is defined as
$$
P_{\mathrm{dyn}} = \rho V^2,
\tag{1}
$$
where $\rho$ is mass density and $V$ is bulk speed magnitude.  
**Source:** Standard solar wind parameter definition as used in magnetospheric modeling; Tsyganenko (1995) uses $P_{\mathrm{dyn}}$ as an input parameter (see Tsyganenko, 1995, model input definitions).

For a proton plasma with number density $n_p$ (in m$^{-3}$),
$$
\rho = m_p n_p.
\tag{2}
$$
**Source:** Plasma mass density definition; used implicitly in solar wind dynamic pressure definitions in OMNI parameter documentation and in Tsyganenko model input usage (Tsyganenko, 1995).

**Unit conversion and implementation formula.** The ingestion sources commonly provide:
- $n_p$ in cm$^{-3}$,
- $V$ in km/s,
- desired $P_{\mathrm{dyn}}$ in nPa.

Let $n_p^{(\mathrm{cm})}$ be density in cm$^{-3}$ and $V^{(\mathrm{km})}$ be speed in km/s. Convert to SI:
- $n_p = n_p^{(\mathrm{cm})}\times 10^{6}$ m$^{-3}$,
- $V = V^{(\mathrm{km})}\times 10^{3}$ m/s.

Then
$$
P_{\mathrm{dyn}}[\mathrm{Pa}] = m_p \left(n_p^{(\mathrm{cm})}\times 10^{6}\right)\left(V^{(\mathrm{km})}\times 10^{3}\right)^2.
\tag{3}
$$
Convert Pa to nPa by multiplying by $10^{9}$:
$$
P_{\mathrm{dyn}}[\mathrm{nPa}] = 10^{9} m_p \left(n_p^{(\mathrm{cm})}\times 10^{6}\right)\left(V^{(\mathrm{km})}\times 10^{3}\right)^2.
\tag{4}
$$
**Source:** Unit conversion applied to Eq. (1)–(2); physical definition consistent with Tsyganenko (1995) input usage. (Constant values for $m_p$ must be taken from an authoritative constants source; do not guess.)

**Implementation notes.**
- If either $n_p$ or $V$ is missing, $P_{\mathrm{dyn}}$ is `None` unless the source provides a direct pressure product.
- If the source provides a pressure product, the pipeline should prefer the provided value and record provenance (e.g., `pdyn_source="dscovr_direct"` vs `pdyn_source="derived"`).
- If alpha particle fraction corrections are desired, they must be explicitly implemented and cited; this pipeline defaults to proton-only (Assumption 5).

### 4.2 IMF components

**Inputs required by Tsyganenko models.** T96 uses IMF $B_y$ and $B_z$ (in GSM) as driving parameters (Tsyganenko, 1995). TS04 and later models use additional coupling functions, but $B_y,B_z$ remain core inputs (Tsyganenko & Sitnov, 2005).

**Ingestion rule.**
- Parse $B_x,B_y,B_z$ as provided by the source.
- Record `imf_frame` metadata (e.g., `"GSE"`, `"GSM"`, `"unknown"`).
- Downstream conversion to GSM is performed by the coordinate transform subsystem (Russell, 1971; Hapgood, 1992), not by this ingestion doc unless explicitly implemented.

**Why this matters.** GSM and GSE differ by a rotation about the Sun–Earth line that depends on dipole tilt and season (Russell, 1971; Hapgood, 1992). Mislabeling can change the sign and magnitude of $B_y^{\mathrm{GSM}}$ and $B_z^{\mathrm{GSM}}$, which directly affects reconnection coupling and model asymmetries (Tsyganenko, 1995; Shue et al., 1998).

### 4.3 Dst time alignment

Dst is typically hourly. The simulation may update at minute cadence. The pipeline must define a deterministic mapping from hourly Dst to the simulation timestamp $t$.

**Policy.** Let $\mathrm{Dst}(t_h)$ be the Dst value at the top of hour $t_h$. For a simulation time $t$ within the hour $[t_h, t_h+1\ \mathrm{hour})$, define:
$$
\mathrm{Dst}(t) = \mathrm{Dst}(t_h).
\tag{5}
$$
**Source:** This is a standard “sample-and-hold” alignment used when an index is defined at coarser cadence than the model evaluation time; Dst usage as an input is described in Tsyganenko (1995). (Kyoto WDC defines the cadence; Tsyganenko defines that Dst is an input parameter.)

**Alternative (linear interpolation).** If two adjacent hourly values are available, one may linearly interpolate:
$$
\mathrm{Dst}(t) = (1-\alpha)\mathrm{Dst}(t_h) + \alpha \mathrm{Dst}(t_h+1\ \mathrm{hour}),
\quad
\alpha=\frac{t-t_h}{1\ \mathrm{hour}}.
\tag{6}
$$
**Source:** Generic time interpolation approach; Dst is an index rather than a physical field, so interpolation is a numerical convenience. If used, it must be documented and tested because it changes storm-time response timing relative to canonical usage (Tsyganenko, 1995).

**Implementation choice.** This pipeline defaults to Eq. (5) (sample-and-hold) for simplicity and to avoid introducing artificial intermediate values. If interpolation is enabled, it must be a configuration option and the chosen method must be recorded in provenance metadata.

---

## 5. Caching strategy (JSON file cache with staleness tracking, configurable TTL)

### 5.1 Goals

The cache must satisfy:
1. **Continuity:** provide last-known-good parameters when endpoints are temporarily unavailable.
2. **Transparency:** expose staleness $\Delta t$ and provenance to downstream code and UI.
3. **Reproducibility:** allow replay of a specific time window (especially for OMNI historical mode).
4. **Simplicity:** use a JSON file cache to avoid external services for baseline deployments.

### 5.2 Cache record structure

A cache entry is a JSON object with at least:

- `key`: a stable identifier (e.g., `"dscovr_plasma_latest"`, `"dscovr_mag_latest"`, `"kyoto_dst_latest"`, `"omni_1min_YYYYMMDD_YYYYMMDD"`).
- `fetched_at`: UTC timestamp when the HTTP fetch succeeded.
- `source_time`: UTC timestamp of the measurement record used.
- `payload`: raw or parsed payload (configurable; raw recommended for debugging).
- `derived`: derived canonical fields (e.g., `pdyn_npa`, `by_nT`, `bz_nT`, `dst_nT`).
- `provenance`: source URL, parser version, frame metadata, and derivation method identifiers.
- `ttl_seconds`: TTL used for this entry at write time.

### 5.3 Staleness and TTL

Define staleness at time “now” as:
$$
\Delta t = t_{\mathrm{now}} - t_{\mathrm{source}},
\tag{7}
$$
where $t_{\mathrm{source}}$ is the measurement timestamp associated with the cached record.  
**Source:** Standard cache staleness definition; used here to decide whether a value is acceptable for real-time simulation.

A cache entry is considered **fresh** if:
$$
\Delta t \le \tau_{\mathrm{TTL}}.
\tag{8}
$$
**Source:** Standard TTL policy; implementation-level definition.

**TTL configuration.** TTL must be configurable per product because cadences differ:
- DSCOVR plasma/mag: TTL on the order of minutes (cadence-dependent).
- Kyoto Dst: TTL on the order of hours.
- OMNI historical: TTL can be effectively infinite once downloaded (but may still be invalidated if the user requests refresh).

This document does not prescribe numeric TTL values because operational requirements vary; the implementation must provide defaults and allow overrides via configuration (environment variables or a config file).

### 5.4 Atomic writes and corruption resistance

Because the cache is a JSON file, the implementation should:
- write to a temporary file and atomically rename to the final path,
- include a schema version field,
- handle partial/corrupt cache files by falling back to “no cache” and emitting a warning.

---

## 6. Failover behavior (endpoints down → cached → defaults → warn)

### 6.1 Failure modes

The pipeline must handle:
- DNS failures / connection timeouts,
- HTTP non-200 responses,
- malformed JSON / HTML changes,
- missing required fields in the newest record,
- stale data (endpoint returns old timestamps).

### 6.2 Failover policy (ordered)

When a fetch/parse step fails for a product:

1. **Use cached value if fresh** (Eq. (8)).
2. **Use cached value if stale but within a “max staleness” bound**, and mark the output as stale with a warning. This supports continuity during short outages.
3. **Use defaults** only if no cached value exists or staleness exceeds the maximum bound. Defaults must be explicitly labeled as defaults and must not be silently used.

**Default values policy.** This repository must avoid “scientific-looking” hardcoded defaults that could be mistaken for real measurements. If defaults are used, they should be conservative and clearly flagged (e.g., `source="default"`, `quality="invalid_for_science"`). If the project later defines canonical defaults, they must be documented and cited in a dedicated document; this white paper does not invent them.

### 6.3 Warning propagation

Warnings must be propagated to:
- server logs,
- the status endpoint (for UI display),
- the `SolarWindParams` object (e.g., `stale=True`, `warnings=[...]`).

This is essential for research-grade usage: users must be able to determine whether a visualization corresponds to real-time measurements or fallback behavior.

---

## 7. Data flow diagram

### 7.1 ASCII diagram (runtime “latest params” mode)

```
                         ┌──────────────────────────────┐
                         │  Scheduler / Poll Loop       │
                         │  (e.g., every 60 s)          │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
     ┌───────────────────┐     ┌───────────────────┐     ┌───────────────────┐
     │ NOAA DSCOVR Plasma │     │ NOAA DSCOVR Mag    │     │ Kyoto WDC Dst     │
     │ JSON endpoint      │     │ JSON endpoint      │     │ HTML/ASCII        │
     └─────────┬─────────┘     └─────────┬─────────┘     └─────────┬─────────┘
               │ async HTTP              │ async HTTP              │ async HTTP
               ▼                         ▼                         ▼
     ┌───────────────────┐     ┌───────────────────┐     ┌───────────────────┐
     │ Plasma parser      │     │ Mag parser         │     │ Dst parser         │
     │ n_p, V, T...       │     │ Bx, By, Bz...      │     │ Dst(t_h)           │
     └─────────┬─────────┘     └─────────┬─────────┘     └─────────┬─────────┘
               └───────────────┬─────────┴───────────────┬─────────┘
                               ▼                         ▼
                        ┌─────────────────────────────────────────┐
                        │ Derivation / Alignment                   │
                        │ - Pdyn from n_p, V (Eq. 4)               │
                        │ - Dst sample-and-hold (Eq. 5)            │
                        │ - Record IMF frame metadata              │
                        └───────────────────┬─────────────────────┘
                                            │
                                            ▼
                        ┌─────────────────────────────────────────┐
                        │ JSON Cache (atomic write)                │
                        │ - payload + derived + provenance         │
                        │ - staleness Δt (Eq. 7)                   │
                        └───────────────────┬─────────────────────┘
                                            │
                                            ▼
                        ┌─────────────────────────────────────────┐
                        │ SolarWindParams (canonical object)       │
                        │ - served to GPU compute + API server     │
                        └─────────────────────────────────────────┘
```

### 7.2 Historical mode (OMNI backfill)

In historical mode, OMNI fetch is triggered by a user request (time range). The resulting time series is cached and then iterated deterministically to drive the simulation at the requested timestamps. This mode is essential for verification and reproducible figures.

---

## 8. API: `SolarWindParams` dataclass fields and units

This section defines the canonical parameter object produced by the pipeline. The exact Python location is expected to be in `src/ingest/params.py` (per repository layout in `AGENT.md`), but this document specifies the *interface contract* rather than inventing code.

### 8.1 Field list (minimum required)

| Field | Type | Units | Meaning / notes |
|---|---|---:|---|
| `time` | datetime | UTC | Timestamp associated with the parameter set (typically the newest common time) |
| `source` | str | – | Primary source used (e.g., `"dscovr"`, `"omni"`, `"mixed"`, `"default"`) |
| `n_p` | float \| None | cm$^{-3}$ | Proton density from plasma feed |
| `v_sw` | float \| None | km/s | Solar wind speed magnitude |
| `pdyn` | float \| None | nPa | Dynamic pressure (derived via Eq. (4) or direct product) |
| `bx` | float \| None | nT | IMF $B_x$ in `imf_frame` |
| `by` | float \| None | nT | IMF $B_y$ in `imf_frame` (GSM required downstream for T96; Tsyganenko, 1995) |
| `bz` | float \| None | nT | IMF $B_z$ in `imf_frame` (GSM required downstream for T96; Tsyganenko, 1995) |
| `imf_frame` | str | – | Frame label for IMF components (e.g., `"GSE"`, `"GSM"`, `"unknown"`) |
| `dst` | float \| None | nT | Dst index aligned to `time` (Eq. (5) or Eq. (6)) |
| `staleness_seconds` | float | s | $\Delta t$ for the *primary* measurement time (Eq. (7)) |
| `is_stale` | bool | – | Whether any required field exceeded TTL (Eq. (8)) |
| `warnings` | list[str] | – | Human-readable warnings (fetch failures, stale cache, defaults used) |
| `provenance` | dict | – | URLs, fetch times, parser versions, derivation method identifiers |

### 8.2 Optional fields (recommended)

| Field | Type | Units | Meaning / notes |
|---|---|---:|---|
| `temperature` | float \| None | K | Solar wind temperature (if provided) |
| `quality_flags` | dict | – | Source-specific quality indicators |
| `raw_times` | dict | UTC | Individual timestamps for plasma, mag, and Dst records used |

### 8.3 Downstream contract with Tsyganenko models

Tsyganenko external models require $P_{\mathrm{dyn}}$, $B_y$, $B_z$, and Dst (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The ingestion pipeline must therefore guarantee that:
- units match the model expectations (nPa, nT),
- missing values are explicit (`None`) rather than silently replaced,
- frame metadata is present so that $B_y,B_z$ can be converted to GSM before model evaluation (Russell, 1971; Hapgood, 1992).

---

## 9. Implementation notes (practical engineering constraints)

### 9.1 Time synchronization across products

Plasma and mag feeds may have slightly different timestamps. The pipeline must define a rule for selecting a coherent parameter set. A robust approach is:
- choose the newest plasma record time $t_p$ and newest mag record time $t_b$,
- if $|t_p - t_b|$ is below a configured tolerance, set `time = max(t_p, t_b)` and use both,
- otherwise, select the pair of records that minimizes time difference within a bounded search window, and record the mismatch in `warnings`.

This avoids combining density from one time with IMF from a significantly different time, which can distort derived coupling.

### 9.2 Numerical stability and missingness

Derived quantities must be computed only when inputs are present and physically plausible. For example:
- if $n_p \le 0$ or $V \le 0$, treat as invalid and do not compute $P_{\mathrm{dyn}}$,
- if IMF components are missing, do not fabricate them.

### 9.3 Logging and observability

For research-grade operation, the pipeline should log:
- fetch durations and HTTP status,
- parse success/failure counts,
- staleness metrics,
- failover events (cache used, defaults used).

These logs support debugging and are essential when comparing simulation outputs across time.

---

## 10. Validation

This section lists *commands and checks* expected to validate the pipeline end-to-end. Exact command names depend on repository tooling; the intent is to provide a reproducible validation workflow.

### 10.1 Unit tests (offline, deterministic)

Run the test suite focusing on ingestion:

```bash
pytest -q
```

Expected behavior:
- parsers correctly handle representative payloads (including missing values),
- $P_{\mathrm{dyn}}$ derivation matches Eq. (4) given known inputs,
- cache TTL and staleness logic follow Eq. (7)–(8),
- failover uses cached values and emits warnings.

Corresponding verification report: [Verification](../verification/data_pipeline_verification.md) (forthcoming).

### 10.2 Live smoke test (network required)

If the repository provides a CLI entry point for ingestion (expected under `src/ingest/`), run a single fetch/derive cycle and print the resulting `SolarWindParams`:

```bash
python -m src.ingest.fetcher --once --print
```

If the repository instead exposes a server endpoint, start the server and query the params endpoint:

```bash
python -m src.server.app
curl -s http://127.0.0.1:8000/api/params | jq .
```

**Note:** The exact module paths and endpoints must match the repository’s implementation; this document does not invent them. If these commands do not exist, the validation procedure must be updated to reflect the actual CLI/server entry points.

### 10.3 Cache behavior test (endpoint outage simulation)

1. Run a live fetch once to populate cache.
2. Disable network (or block the SWPC/Kyoto domains).
3. Run the fetch again and confirm:
   - cached values are used,
   - `is_stale` and `warnings` reflect the outage,
   - no silent defaults are substituted.

---

## 11. Limitations and known risks

1. **Frame ambiguity for IMF.** If a source does not clearly specify whether IMF components are GSM or GSE, the pipeline must mark the frame as unknown and require explicit downstream handling (Russell, 1971; Hapgood, 1992). Silent assumptions here can invalidate scientific conclusions.
2. **Index cadence mismatch.** Dst is hourly; using sample-and-hold (Eq. (5)) is standard but can introduce step changes at hour boundaries. Interpolation (Eq. (6)) smooths but may not match canonical usage in some studies (Tsyganenko, 1995).
3. **Real-time feed quality.** DSCOVR real-time products are operational and may contain gaps or provisional values. For publication-grade analysis, OMNI (quality-controlled) is generally preferred for historical intervals (NASA OMNI documentation).
4. **JSON cache scalability.** JSON file caches are simple but not ideal for high-frequency writes or multi-process access. If the server scales to multiple workers, a more robust cache (SQLite/Redis) may be required; this document specifies the baseline JSON cache only.

---

## 12. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research: Space Physics, 103(A8), 17691–17700.
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research: Space Physics, 110, A03208.

---

## Related Documents

**References (linked in this document):**
- [`project_spec.md`](../../project_spec.md)
- [Tsyganenko Models (Theory)](../theory/tsyganenko_models.md)
- [Field Line Tracing (Theory)](../theory/field_line_tracing.md)
- [IGRF Theory](../theory/igrf.md) (context for internal field; not directly ingested but part of total field)
- [Verification](../verification/data_pipeline_verification.md) (forthcoming)
- [Server API](./server_api.md) (forthcoming)
- [Coordinate Transforms](./coords.md) (forthcoming)

**Documents that depend on this one (expected):**
- `docs/impl/server_api.md` (forthcoming) — needs `SolarWindParams` contract and staleness semantics.
- `docs/impl/t96.md` (forthcoming) — needs parameter units and provenance rules for $P_{\mathrm{dyn}},B_y,B_z,\mathrm{Dst}$.
- `docs/verification/data_pipeline_verification.md` (forthcoming) — will validate parsing, derivation, caching, and failover.
- `docs/verification/tsy_params_verification.md` (existing per `docs/theory/README.md` index) — expected to reference parameter derivation and units.
