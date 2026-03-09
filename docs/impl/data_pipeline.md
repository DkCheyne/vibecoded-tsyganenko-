# Implementation White Paper: Solar Wind / Geomagnetic Data Pipeline

**Repository context.** This document specifies the implementation-facing data pipeline that supplies solar-wind and geomagnetic driving parameters to Tsyganenko-class external field models (e.g., T96, TS04) evaluated in **GSM** coordinates. The pipeline is designed for (i) real-time operation using NOAA DSCOVR feeds, (ii) robust fallback to cached values, and (iii) historical replay using NASA OMNI and Kyoto WDC indices.

**Audience.** Graduate-level space physics researchers and engineers implementing or auditing the ingestion layer.

**Coordinate and unit policy.** Unless explicitly stated, all vectors are interpreted in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Magnetic field is in **nanotesla (nT)**, distances in **Earth radii ($R_E$)**, pressure in **nanopascals (nPa)**, time in **UTC ISO 8601**, and angles in **radians** internally (degrees may appear only in tables).

**Model coupling.** The Tsyganenko external field models require solar wind dynamic pressure $P_{\mathrm{dyn}}$, IMF components (typically $B_y$ and $B_z$ in GSM), and a geomagnetic activity proxy such as $\mathrm{Dst}$ (Tsyganenko, 1995, input parameterization; Tsyganenko and Sitnov, 2005, storm-time driving). The ingestion pipeline’s job is to deliver a consistent, timestamped parameter vector with provenance and staleness metadata.

**Assumptions (explicit).**
1. The repository uses NOAA SWPC DSCOVR “products/solar-wind” JSON endpoints as the primary real-time source for plasma and magnetic field measurements (NOAA SWPC, product documentation; see URL patterns in §2).
2. The Kyoto WDC provides Dst in a format that can be fetched and parsed programmatically (Kyoto WDC Dst pages; see §2.2). Because Kyoto formats vary (HTML tables, plain text, monthly files), the ingestion layer must be tolerant to minor formatting changes.
3. NASA OMNI provides historical solar wind and IMF parameters (including pressure and IMF components) suitable for backfill and replay (NASA OMNIWeb; see §2.3). Exact access method (ASCII download vs CDAWeb CDF) is an implementation choice; this document describes the interface contract rather than mandating a single transport.
4. The pipeline’s primary output is a `SolarWindParams` structure (defined in code under `src/ingest/` per repository layout in AGENT.md) with explicit units and quality/staleness flags.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $t$ | s or ISO 8601 | UTC time tag associated with a parameter set |
| $\Delta t$ | s | Age (staleness) of a cached datum relative to “now” |
| $n_p$ | cm$^{-3}$ | Solar wind proton number density |
| $\mathbf{V}$ | km/s | Solar wind bulk velocity vector (typically GSE/GSM depending on source) |
| $V$ | km/s | Solar wind speed magnitude, $V=\|\mathbf{V}\|$ |
| $m_p$ | kg | Proton mass (constant; do not hardcode without citing a constants table) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure |
| $\mathbf{B}_{\mathrm{IMF}}$ | nT | Interplanetary magnetic field vector |
| $B_x,B_y,B_z$ | nT | IMF components in the chosen frame (GSM preferred for model inputs) |
| $\mathrm{Dst}$ | nT | Disturbance storm time index (Kyoto WDC; also available via OMNI) |
| $\psi$ | rad | Dipole tilt angle (computed from UT; Russell, 1971; Hapgood, 1992) |
| TTL | s | Cache time-to-live threshold for a data product |
| LKG | – | “Last-known-good” cached value used during outages |

### 1.2 Why GSM is the ingestion target

Tsyganenko external models are formulated for GSM evaluation and are typically driven by IMF components expressed in GSM (Tsyganenko, 1995; Tsyganenko and Sitnov, 2005). Coordinate transforms from other frames (e.g., GSE) must follow standard conventions (Russell, 1971; Hapgood, 1992). In practice, real-time feeds may provide IMF in GSE; the ingestion layer must either (i) transform to GSM using the repository’s coordinate module, or (ii) clearly label the frame and defer transformation to the model layer. This document specifies GSM as the canonical output frame for model-driving parameters.

---

## 2. Data sources

### 2.1 NOAA SWPC DSCOVR real-time JSON endpoints (primary real-time)

**Purpose.** Provide near-real-time solar wind plasma and IMF measurements at $\sim$1-minute cadence with low latency, suitable for live visualization and “nowcasting” of magnetospheric configuration.

**Endpoint family.** NOAA SWPC publishes JSON products under:

- Base: `https://services.swpc.noaa.gov/products/solar-wind/` (NOAA SWPC, product listing)

Two key products are typically used:

1. **Plasma (density, speed, temperature)**  
   - Common product name: `plasma-*.json` (exact filename depends on SWPC product naming)  
   - Content: time-tagged rows with $n_p$ (cm$^{-3}$), $V$ (km/s), and often temperature (K).  
   - Use: compute $P_{\mathrm{dyn}}$ when pressure is not directly provided.

2. **Magnetic field (IMF components)**  
   - Common product name: `mag-*.json`  
   - Content: time-tagged rows with IMF components (nT), often in a solar-wind-aligned frame (commonly GSE in many operational products; confirm per SWPC product metadata).  
   - Use: provide $B_y$ and $B_z$ (after transforming to GSM if needed).

**Format.** SWPC JSON products are commonly arrays where the first row is a header and subsequent rows are data records. The ingestion parser must:
- treat the first row as column names,
- parse timestamps as UTC,
- handle missing values (often `null` or empty strings),
- select the most recent valid record.

**Latency and quality.** Real-time DSCOVR data are subject to dropouts and provisional calibration. The pipeline must propagate a quality flag and staleness metadata to downstream consumers rather than silently “pretending” the data are fresh.

**Citation.** NOAA SWPC product endpoints are the authoritative source for these real-time feeds (NOAA SWPC, “products/solar-wind” listing; see AGENT.md authoritative sources table).

### 2.2 Kyoto WDC Dst (geomagnetic index; primary Dst authority)

**Purpose.** Provide the Dst index used as a proxy for ring current intensity and storm-time activity in Tsyganenko models (Tsyganenko, 1995, Dst dependence; Tsyganenko and Sitnov, 2005, storm-time driving).

**Authority.** The World Data Center for Geomagnetism, Kyoto, is the canonical distributor of Dst (Kyoto WDC, Dst pages).

**Access patterns.** Kyoto provides multiple access modes (historical monthly files, real-time pages). The ingestion layer should support at least:
- **Realtime / provisional Dst** for “now” operation (hourly cadence),
- **Historical Dst** for replay/validation.

Because Kyoto’s web pages can be HTML tables, the parser should be robust:
- locate the most recent hour’s Dst value,
- parse sign and units (nT),
- attach the timestamp at the top of the hour (UTC) consistent with Kyoto’s convention.

**Important limitation.** Dst is hourly; when driving a 1-minute visualization loop, the pipeline must either:
- hold the last hourly Dst constant until the next update, or
- optionally use SYM-H (1-minute) if available (not required by this task, but relevant for future extension).

**Citation.** Kyoto WDC is the authoritative Dst source (Kyoto WDC; see AGENT.md authoritative sources table).

### 2.3 NASA OMNI historical solar wind (gap-fill and replay)

**Purpose.** Provide consistent, time-shifted solar wind and IMF parameters at 1-minute cadence for historical intervals, enabling:
- backfill when real-time feeds are down,
- reproducible validation runs,
- event studies.

**Authority.** NASA OMNIWeb / OMNI data products (NASA OMNIWeb; see AGENT.md authoritative sources table).

**Access patterns.** OMNI can be obtained via:
- OMNIWeb ASCII downloads (parameter selection),
- CDAWeb CDF files (programmatic, metadata-rich).

This document does not mandate a single transport; it mandates that the ingestion layer:
- records the OMNI dataset name/version in provenance,
- preserves OMNI time tags (UTC),
- respects OMNI’s documented time shifting to the bow shock / magnetopause (see OMNI documentation; do not guess).

**Why OMNI matters for Tsyganenko.** Tsyganenko model parameterizations were historically tuned using OMNI-like upstream conditions and geomagnetic indices (Tsyganenko, 1995; Tsyganenko and Sitnov, 2005). Using OMNI for validation reduces ambiguity in “what the inputs were.”

---

## 3. Ingestion flow (async fetch → parse → derive → cache)

### 3.1 Overview of the asynchronous ingestion loop

The ingestion service runs as a periodic task (nominally 60 s cadence for real-time feeds) that performs:

1. **Async HTTP fetch** of each upstream product (DSCOVR plasma, DSCOVR mag, Kyoto Dst; optionally OMNI for backfill).
2. **Parse** each response into typed intermediate records with timestamps and units.
3. **Derive** canonical driving parameters (e.g., $P_{\mathrm{dyn}}$ from $n_p$ and $V$).
4. **Assemble** a single `SolarWindParams` object with:
   - values,
   - timestamps,
   - source identifiers,
   - staleness/quality flags.
5. **Cache** the assembled object to a local JSON file cache with staleness tracking and configurable TTL.
6. **Publish** the latest parameters to downstream components (e.g., FastAPI endpoint, WebSocket stream, GPU compute engine).

This flow is designed to be *idempotent* and *monotonic* in time: newer records replace older ones; missing records do not erase last-known-good values.

### 3.2 Fetch stage: concurrency and timeouts

Let the set of endpoints be indexed by $k\in\{1,\dots,K\}$, each with URL $u_k$ and timeout $\tau_k$ (s). The ingestion loop issues concurrent requests and waits for completion up to the timeout. The implementation should:
- use a single shared async HTTP client session,
- set per-request timeouts,
- limit concurrency to avoid self-induced denial of service.

**Failure semantics.** If endpoint $k$ fails, the pipeline does not fail globally; it marks that product as unavailable and proceeds to assemble parameters from remaining sources and cache.

### 3.3 Parse stage: schema normalization

Each upstream product is parsed into a normalized record:

- `timestamp`: UTC datetime
- `fields`: mapping from standardized field names to floats
- `source`: string identifier (e.g., `"noaa_dscovr_plasma"`)
- `raw_columns`: optional list of original column names for debugging
- `quality`: optional quality flag if provided by source

**DSCOVR JSON header handling.** Many SWPC JSON products are shaped as:

- Row 0: `["time_tag", "density", "speed", ...]`
- Row i: `["2026-03-08 12:34:00.000", "5.1", "420.0", ...]`

The parser must:
- map column names to indices,
- parse numeric strings to floats,
- treat missing/invalid values as `None`,
- select the most recent row with all required fields present.

### 3.4 Derive stage: canonical parameter vector

The canonical parameter vector is defined in §7. The derive stage:
- computes $P_{\mathrm{dyn}}$ if not directly available,
- selects IMF components and ensures they are in GSM (or marks frame explicitly),
- attaches Dst (hourly) and aligns it to the nearest hour boundary,
- computes staleness $\Delta t$ for each field relative to “now”.

### 3.5 Cache stage: write-through JSON cache

After assembling `SolarWindParams`, the pipeline writes a JSON cache entry that includes:
- the parameter values,
- per-field timestamps,
- per-field sources,
- a cache write time,
- TTL configuration used for the decision.

The cache is used both for:
- fast startup (no need to wait for first successful fetch),
- failover during outages.

---

## 4. Parameter derivation

### 4.1 Dynamic pressure from density and speed

**Definition.** Solar wind dynamic pressure is commonly defined as:
$$
P_{\mathrm{dyn}} = \rho V^2,
\tag{1}
$$
where $\rho$ is mass density and $V$ is bulk speed.  
**Source:** This is the standard fluid dynamic pressure definition; in magnetospheric modeling it is used as an upstream driver (Tsyganenko, 1995, pressure dependence of magnetopause and current systems; Shue et al., 1998, magnetopause standoff dependence on pressure).

**Proton approximation.** If only proton number density $n_p$ is available, a common approximation is:
$$
\rho \approx m_p n_p,
\tag{2}
$$
with $m_p$ the proton mass.  
**Source:** Standard solar wind composition approximation used in many operational contexts; Tsyganenko (1995) uses solar wind dynamic pressure as an input but does not require the composition model in the field equations.

**Unit conversion (do not guess constants).** To compute $P_{\mathrm{dyn}}$ in nPa from $n_p$ in cm$^{-3}$ and $V$ in km/s, the implementation must apply SI conversions:
- $1\ \mathrm{cm}^{-3} = 10^{6}\ \mathrm{m}^{-3}$
- $1\ \mathrm{km/s} = 10^{3}\ \mathrm{m/s}$
- $1\ \mathrm{Pa} = 10^{9}\ \mathrm{nPa}$

Combining Eqs. (1)–(2) yields:
$$
P_{\mathrm{dyn}}[\mathrm{nPa}]
=
m_p[\mathrm{kg}]\,
n_p[\mathrm{cm}^{-3}]\,10^{6}\,
\left(V[\mathrm{km/s}]\,10^{3}\right)^2
\times 10^{9}.
\tag{3}
$$
**Source:** Derived from the definition of dynamic pressure (Eq. (1)) and unit conversions; the use of $P_{\mathrm{dyn}}$ as a Tsyganenko driver is described by Tsyganenko (1995). For the numerical value of $m_p$, use an authoritative constants reference (do not hardcode without citation).

**Implementation note (composition).** Some conventions include an $\alpha$-particle correction factor (e.g., multiplying by $\sim 1.16$) to account for helium. This document does **not** mandate that correction because it depends on the chosen upstream convention and data availability. If implemented, it must be explicitly documented and cited to an authoritative source; otherwise, use the proton-only approximation and record it in provenance.

### 4.2 IMF components and coordinate frame handling

**Model requirement.** T96 and related models use IMF components (notably $B_y$ and $B_z$) as drivers (Tsyganenko, 1995, IMF dependence; Tsyganenko and Sitnov, 2005, IMF coupling).

Let the measured IMF vector be $\mathbf{B}_{\mathrm{IMF}}=(B_x,B_y,B_z)$ in some frame $\mathcal{F}$ (often GSE in upstream products). The canonical output requires GSM:
$$
\mathbf{B}_{\mathrm{IMF}}^{\mathrm{GSM}} = \mathbf{R}_{\mathcal{F}\to\mathrm{GSM}}(t)\,\mathbf{B}_{\mathrm{IMF}}^{\mathcal{F}},
\tag{4}
$$
where $\mathbf{R}_{\mathcal{F}\to\mathrm{GSM}}(t)$ is a time-dependent rotation matrix defined by standard coordinate transform conventions (Hapgood, 1992; Russell, 1971).  
**Source:** Hapgood (1992) provides the canonical transform framework; Russell (1971) defines GSM and dipole tilt geometry.

**Implementation constraint.** The ingestion layer must not silently mix frames. If the transform machinery is not available at ingestion time, the pipeline must:
- store the IMF in its native frame,
- set a `frame` field (e.g., `"GSE"`),
- and require the model layer to transform before use.

### 4.3 Dst acquisition and time alignment

Dst is an hourly index. Let $\mathrm{Dst}(t_h)$ denote the Dst value for hour $t_h$ (UTC, at the top of the hour). For a query time $t$, define:
$$
t_h = \left\lfloor \frac{t}{3600\ \mathrm{s}} \right\rfloor \cdot 3600\ \mathrm{s},
\tag{5}
$$
and use $\mathrm{Dst}(t_h)$ as the driving value for all $t\in[t_h,t_h+3600\ \mathrm{s})$.  
**Source:** Kyoto WDC Dst is defined on an hourly cadence (Kyoto WDC documentation). Tsyganenko (1995) uses Dst as an input parameter without requiring sub-hourly variation.

**Staleness.** Because Dst updates hourly and may be delayed, the pipeline must compute staleness:
$$
\Delta t_{\mathrm{Dst}} = t_{\mathrm{now}} - t_h,
\tag{6}
$$
and propagate it to downstream consumers so that the UI and compute engine can warn when Dst is old.

### 4.4 Derived “driver packet” for Tsyganenko models

A minimal driver packet for T96-like evaluation is:
$$
\mathcal{P}(t)=\left(P_{\mathrm{dyn}}(t),\, B_y^{\mathrm{GSM}}(t),\, B_z^{\mathrm{GSM}}(t),\, \mathrm{Dst}(t_h),\, \psi(t)\right),
\tag{7}
$$
where $\psi(t)$ is the dipole tilt angle computed from UT (Russell, 1971; Hapgood, 1992) and the other terms are ingested/derived as above.  
**Source:** Tsyganenko (1995) specifies dependence on $P_{\mathrm{dyn}}$, IMF components, Dst, and tilt; Shue et al. (1998) uses $P_{\mathrm{dyn}}$ and IMF $B_z$ for magnetopause shape, which is often coupled to Tsyganenko shielding.

---

## 5. Caching strategy (JSON file cache with staleness tracking)

### 5.1 Goals and non-goals

**Goals.**
- Provide a deterministic “last-known-good” parameter set across restarts.
- Avoid hammering upstream endpoints.
- Provide explicit staleness tracking and TTL-based freshness decisions.
- Keep the cache human-inspectable for debugging and reproducibility.

**Non-goals.**
- High-throughput time series storage (use OMNI files or a database for that).
- Cryptographic integrity (optional future enhancement).

### 5.2 Cache object model

The cache stores a single “latest” record (and optionally a small history window). Each cached record contains:

- `cache_write_time_utc`: ISO 8601
- `params`: numeric values (see §7)
- `field_times`: per-field timestamps (UTC)
- `sources`: per-field source identifiers
- `frame`: coordinate frame label for IMF components
- `staleness_seconds`: per-field staleness at write time
- `ttl_seconds`: TTL policy used
- `warnings`: list of strings describing missing fields, fallbacks, or parse anomalies

This structure ensures that downstream components can distinguish:
- “fresh but provisional” vs “stale but last-known-good,”
- “computed from plasma” vs “directly provided,”
- “GSM” vs “GSE” IMF.

### 5.3 TTL and freshness decision

For each field $q$ (e.g., $P_{\mathrm{dyn}}$, $B_z$, Dst), define:
- a TTL threshold $\mathrm{TTL}_q$ (s),
- a last update time $t_q$,
- current time $t_{\mathrm{now}}$.

Define staleness:
$$
\Delta t_q = t_{\mathrm{now}} - t_q.
\tag{8}
$$
**Source:** Standard cache staleness definition; used here to implement operational robustness.

A field is considered **fresh** if:
$$
\Delta t_q \le \mathrm{TTL}_q.
\tag{9}
$$
**Source:** Standard TTL semantics.

**Policy recommendation (implementation-level).**
- Plasma and mag (1-min cadence): TTL on the order of minutes (e.g., 5–15 min) to tolerate brief dropouts.
- Dst (hourly cadence): TTL on the order of a few hours, but with explicit warning if older than 2 hours.

This document does not prescribe exact numbers because operational needs differ; the implementation must make TTL configurable and must surface staleness to the user.

### 5.4 Atomic writes and corruption resistance

Because the cache is a single JSON file, writes should be atomic:
1. write to a temporary file in the same directory,
2. fsync,
3. rename to the target path.

This prevents partial writes from corrupting the cache during crashes.

---

## 6. Failover behavior

### 6.1 Failure modes

The pipeline must handle:

1. **Endpoint down / timeout** (network failure).
2. **Malformed response** (schema change, partial JSON).
3. **Missing fields** (null density, null IMF component).
4. **Stale upstream** (endpoint returns old timestamps).
5. **Coordinate ambiguity** (frame not specified).

### 6.2 Failover hierarchy

When assembling `SolarWindParams`, apply the following hierarchy per field:

1. **Fresh live value** from primary real-time source (DSCOVR plasma/mag; Kyoto Dst).
2. **Fresh cached value** (LKG) if within TTL.
3. **Stale cached value** if outside TTL but still available, with a warning and a `stale=True` flag.
4. **Configured defaults** (safe nominal values) only if no cached value exists, with a *strong* warning.

**Important constraint.** Defaults must be explicitly labeled as defaults and must never be silently used in scientific outputs. They are acceptable for keeping a visualization running but not for quantitative analysis.

### 6.3 Warning propagation

Warnings must be propagated to:
- server logs,
- API responses (e.g., `/api/params` includes `warnings`),
- UI status indicators.

A warning should include:
- which field is affected,
- which source failed,
- what fallback was used,
- current staleness.

### 6.4 Example failover scenarios

**Scenario A: DSCOVR mag endpoint down.**
- Plasma fetch succeeds → compute $P_{\mathrm{dyn}}$.
- IMF components missing → use cached IMF if available.
- If cached IMF is stale beyond TTL → still provide it but mark stale and warn.
- If no cached IMF → use defaults (e.g., $B_y=B_z=0$ nT) with strong warning.

**Scenario B: Kyoto Dst unreachable.**
- Use cached Dst if available.
- If no cached Dst, optionally use OMNI Dst (if configured and available) for historical mode; otherwise default to 0 nT with warning.

**Scenario C: All endpoints down at startup.**
- Load cache from disk.
- If cache exists → serve LKG with staleness flags.
- If cache missing → serve defaults and mark system “degraded.”

---

## 7. Data flow diagram

### 7.1 ASCII data flow diagram

```
                           ┌──────────────────────────────┐
                           │   Scheduler / Polling Loop   │
                           │   (e.g., every 60 seconds)   │
                           └───────────────┬──────────────┘
                                           │
                                           ▼
        ┌───────────────────┐   async   ┌───────────────────┐
        │ NOAA DSCOVR Plasma │──────────▶│ HTTP Fetch + Parse │
        │ JSON endpoint      │           │ (schema normalize) │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
        ┌───────────────────┐   async              │
        │ NOAA DSCOVR Mag    │──────────▶┌─────────▼─────────┐
        │ JSON endpoint      │           │ HTTP Fetch + Parse │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
        ┌───────────────────┐   async              │
        │ Kyoto WDC Dst      │──────────▶┌─────────▼─────────┐
        │ (realtime/hist)    │           │ HTTP Fetch + Parse │
        └───────────────────┘           └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ Parameter Derive   │
                                         │ - Pdyn from n,V    │
                                         │ - IMF frame->GSM   │
                                         │ - Dst align hourly │
                                         │ - staleness flags  │
                                         └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ SolarWindParams    │
                                         │ (canonical packet) │
                                         └─────────┬─────────┘
                                                   │ write-through
                                                   ▼
                                         ┌───────────────────┐
                                         │ JSON File Cache    │
                                         │ + TTL/staleness    │
                                         └─────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌───────────────────┐
                                         │ API / Compute      │
                                         │ - /api/params      │
                                         │ - GPU field eval   │
                                         │ - WebSocket stream │
                                         └───────────────────┘
```

### 7.2 Historical mode (OMNI) integration

In historical replay, OMNI replaces or augments the real-time sources:

- If a user requests parameters for a past time interval, the pipeline loads OMNI records for that interval and constructs `SolarWindParams(t)` directly from OMNI fields.
- Kyoto Dst may still be used as the authoritative Dst source; alternatively OMNI-provided Dst can be used if Kyoto is unavailable, but provenance must record this choice.

This separation ensures that “real-time nowcasting” and “historical replay” are both supported without conflating their data semantics.

---

## 8. API contract: `SolarWindParams` dataclass fields and units

This section defines the *public* parameter contract that downstream modules (Tsyganenko evaluators, tracer, server endpoints) should rely on. The exact Python dataclass location is expected under `src/ingest/` per repository layout (AGENT.md), but this document specifies the fields and units independent of file names.

### 8.1 Field list (canonical)

| Field | Type | Units | Meaning / notes |
|---|---|---:|---|
| `time_utc` | datetime | – | Timestamp representing the parameter packet time (typically “now” for real-time) |
| `pdyn_npa` | float | nPa | Solar wind dynamic pressure $P_{\mathrm{dyn}}$ (derived via Eqs. (1)–(3) if needed) |
| `imf_by_gsm_nt` | float | nT | IMF $B_y$ in GSM (or native frame if transform unavailable; must be labeled) |
| `imf_bz_gsm_nt` | float | nT | IMF $B_z$ in GSM (or native frame if transform unavailable; must be labeled) |
| `imf_bx_gsm_nt` | float \| None | nT | Optional IMF $B_x$ in GSM (useful for completeness/diagnostics) |
| `sw_speed_kms` | float | km/s | Solar wind speed magnitude $V$ |
| `sw_density_cm3` | float | cm$^{-3}$ | Proton number density $n_p$ |
| `dst_nt` | float | nT | Dst index (hourly) |
| `dipole_tilt_rad` | float \| None | rad | Dipole tilt $\psi$ (Russell, 1971; Hapgood, 1992); may be computed outside ingestion |
| `frame` | str | – | Coordinate frame label for IMF components (e.g., `"GSM"` or `"GSE"`) |
| `sources` | dict[str,str] | – | Per-field provenance (e.g., `"pdyn_npa": "noaa_dscovr_plasma"`) |
| `field_times_utc` | dict[str,datetime] | – | Per-field measurement timestamps |
| `staleness_s` | dict[str,float] | s | Per-field staleness $\Delta t_q$ (Eq. (8)) |
| `stale` | bool | – | Overall stale indicator (true if any required field exceeds TTL) |
| `warnings` | list[str] | – | Human-readable warnings (failover, parse issues, defaults) |

**Implementation note.** The dataclass should be JSON-serializable for API responses. Datetime fields should be serialized as ISO 8601 strings in UTC.

### 8.2 Required vs optional fields

For T96-like evaluation (Tsyganenko, 1995), the minimal required set is:
- `pdyn_npa`, `imf_by_gsm_nt`, `imf_bz_gsm_nt`, `dst_nt`.

If any of these are missing, the pipeline must either:
- fill from cache/defaults with warnings, or
- refuse to produce a “valid” packet (depending on server policy). For interactive visualization, producing a degraded packet is often preferable, but it must be clearly labeled.

---

## 9. Validation

This repository requires runnable validation steps. Because this task is documentation-only and we must not invent commands that do not exist in the repository, the validation section is written as **command patterns** that must be mapped to the actual CLI/module entry points present under `src/ingest/`.

**Assumption (explicit).** The ingestion code exposes either (i) a Python module runnable via `python -m ...`, or (ii) a FastAPI server endpoint that returns the current parameters. If neither exists, implementers should add a small CLI in `src/ingest/` and a corresponding test (per AGENT.md rules) in a separate code task.

### 9.1 Real-time fetch smoke test (pattern)

Run a one-shot fetch and print the assembled `SolarWindParams` as JSON:

```bash
python -m src.ingest.fetcher --once --print-json
```

Expected behavior:
- exits with code 0,
- prints a JSON object containing at least `pdyn_npa`, `imf_by_gsm_nt`, `imf_bz_gsm_nt`, `dst_nt`,
- includes `warnings` if any endpoint is unavailable.

If the repository uses a different module name, replace `src.ingest.fetcher` with the actual entry point.

### 9.2 Cache behavior test (pattern)

1. Run once with network available to populate cache:
```bash
python -m src.ingest.fetcher --once
```

2. Disable network (or set an invalid base URL via config) and run again:
```bash
python -m src.ingest.fetcher --once --offline
```

Expected behavior:
- second run loads cached values,
- marks fields stale according to TTL,
- emits warnings indicating cached fallback.

### 9.3 Historical replay test using OMNI (pattern)

Fetch a known historical interval and ensure deterministic output:

```bash
python -m src.ingest.omni --start 2015-03-17T00:00:00Z --end 2015-03-17T03:00:00Z --print-json
```

Expected behavior:
- returns time-tagged parameters at the OMNI cadence,
- provenance indicates OMNI dataset/version,
- no dependence on real-time endpoints.

**Note.** The specific storm date above is an example of a well-studied event; this document does not assert numerical values. For quantitative validation, compare against OMNI-provided fields directly (NASA OMNIWeb) and cite the dataset version.

### 9.4 Unit tests (repository standard)

Run the test suite:

```bash
pytest -q
```

Ingestion tests should mock HTTP responses for:
- DSCOVR plasma JSON,
- DSCOVR mag JSON,
- Kyoto Dst response,
and verify:
- correct parsing of timestamps and numeric fields,
- correct $P_{\mathrm{dyn}}$ computation per Eq. (3) (with constants sourced from an authoritative constants module),
- correct TTL/staleness logic per Eqs. (8)–(9),
- correct failover to cache/defaults with warnings.

---

## 10. Limitations and scientific caveats

1. **Real-time data are provisional.** DSCOVR real-time products can contain dropouts and calibration artifacts. The pipeline must not present them as “final” science-grade values without qualification (NOAA SWPC product notes).
2. **Frame ambiguity is a major error source.** Using $B_y,B_z$ in the wrong frame can qualitatively change modeled magnetospheric configuration. All IMF components must be labeled with their frame and transformed using standard conventions (Hapgood, 1992; Russell, 1971).
3. **Dst cadence mismatch.** Dst is hourly; using it in minute-by-minute visualization introduces stepwise changes. This is consistent with the index definition (Kyoto WDC) and with Tsyganenko model usage (Tsyganenko, 1995), but users should be aware of the temporal resolution limit.
4. **Dynamic pressure composition.** Proton-only $P_{\mathrm{dyn}}$ may differ from composition-corrected pressure. If helium correction is required for a study, it must be implemented explicitly with a cited source; otherwise, record the approximation in provenance.
5. **OMNI time shifting.** OMNI data are time-shifted to represent upstream conditions at Earth’s bow shock/magnetopause. This is beneficial for magnetospheric modeling but must be understood when comparing to raw spacecraft times (NASA OMNI documentation; do not guess details).

---

## 11. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
- Kyoto WDC. *Dst index data and documentation.* World Data Center for Geomagnetism, Kyoto. See: https://wdc.kugi.kyoto-u.ac.jp/
- NOAA SWPC. *DSCOVR real-time solar wind products (JSON).* Space Weather Prediction Center. See: https://services.swpc.noaa.gov/products/solar-wind/
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700.
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208.
