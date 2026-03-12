# Field Model and Real-Time Parameter Pipeline

**Scope.** This document describes the magnetic field model in use, how its driving parameters are derived from real-time solar wind observations, and how the model is integrated into the FastAPI backend. It covers the T96 empirical model, the IGRF internal field, the geopack Python package that wraps both, the NOAA DSCOVR real-time data feeds, and the fallback chain used when external data is unavailable.

**Coordinate and unit policy.** All positions are in GSM (Geocentric Solar Magnetospheric) coordinates, distances in Earth radii ($R_E$), magnetic field in nanotesla (nT), and angles in radians internally (degrees in UI only). The GSM frame has $\hat{X}$ pointing from Earth toward the Sun, $\hat{Z}$ in the plane containing $\hat{X}$ and the geodipole axis (positive northward), and $\hat{Y}$ completing the right-hand system (dusk side).

---

## 1. The Tsyganenko T96 Model

### 1.1 Overview

The primary field model used by this application is **T96** (Tsyganenko, 1995), an empirical model of Earth's external magnetospheric magnetic field. T96 was fit to a large dataset of spacecraft magnetometer measurements and parameterizes the external field as a function of four solar wind driving parameters:

| Parameter | Symbol | Units | Physical meaning |
|---|---|---|---|
| Solar wind dynamic pressure | $P_\mathrm{dyn}$ | nPa | Controls magnetopause standoff; compresses/expands the magnetosphere |
| Dst index | $\mathrm{Dst}$ | nT | Proxy for ring current intensity; negative during storms |
| IMF $B_y$ (GSM) | $B_y^\mathrm{IMF}$ | nT | Controls dawn-dusk asymmetry of the magnetosphere |
| IMF $B_z$ (GSM) | $B_z^\mathrm{IMF}$ | nT | Controls dayside reconnection rate; southward ($B_z < 0$) drives geomagnetic storms |

The T96 external field models contributions from:
- **Ring current** — symmetric and partial ring current driven by Dst
- **Cross-tail current sheet** — extended nightside current sheet stretched by $P_\mathrm{dyn}$ and $B_z^\mathrm{IMF}$
- **Magnetopause (Chapman-Ferraro) currents** — shielding currents confining the field inside the magnetopause
- **Interconnection field** — IMF penetration component driven by $B_y^\mathrm{IMF}$ and $B_z^\mathrm{IMF}$

**Reference**: Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.

**Valid parameter ranges for T96:**

| Parameter | Practical range | Notes |
|---|---|---|
| $P_\mathrm{dyn}$ | 0.5–20 nPa | Clipped at 0.5 nPa minimum (model instability below) |
| $\mathrm{Dst}$ | 0 to −300 nT | Normal: −30 to −50; Extreme storm: −100 to −300 |
| $B_y^\mathrm{IMF}$ | −20 to +20 nT | Typical quiet: ±3 nT |
| $B_z^\mathrm{IMF}$ | −20 to +20 nT | Southward (negative) drives reconnection |

### 1.2 Total field equation

The total magnetic field at any position $\mathbf{r}$ in GSM is:

$$
\mathbf{B}(\mathbf{r}) = \mathbf{B}_\mathrm{IGRF}(\mathbf{r}) + \mathbf{B}_\mathrm{T96}(\mathbf{r};\,P_\mathrm{dyn},\,\mathrm{Dst},\,B_y^\mathrm{IMF},\,B_z^\mathrm{IMF},\,\psi)
\tag{1}
$$

where $\psi$ is the **geodipole tilt angle** — the angle between the geodipole axis and the GSM $Z$-axis (positive when the north magnetic pole tilts toward the Sun). $\psi$ varies with the Earth's orbital position and rotation; it is computed from the UTC timestamp via `geopack.recalc()`.

**Important**: IGRF and T96 are additive. The internal IGRF field and T96 external field represent physically distinct current systems; there is no double-counting.

### 1.3 IGRF internal field

The **International Geomagnetic Reference Field** (IGRF) describes the core and lithospheric internal magnetic field using a spherical harmonic expansion up to degree/order $n=13$:

$$
\mathbf{B}_\mathrm{IGRF} = -\nabla V, \quad V = R_E \sum_{n=1}^{13} \left(\frac{R_E}{r}\right)^{n+1} \sum_{m=0}^{n} \left(g_n^m \cos m\lambda + h_n^m \sin m\lambda\right) P_n^m(\cos\theta)
\tag{2}
$$

where $g_n^m$, $h_n^m$ are Gauss coefficients (interpolated between 5-year epochs), $P_n^m$ are associated Legendre functions, $\theta$ is geocentric colatitude, and $\lambda$ is geographic longitude.

IGRF coefficients are bundled with the `geopack` Python package and updated from a local copy at startup (no network request required — see Section 3.1).

**Reference**: Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.

---

## 2. The geopack Python Package

### 2.1 What geopack provides

The application uses the [`geopack`](https://pypi.org/project/geopack/) Python package, which wraps the canonical Fortran `GEOPACK-2008` library by N. A. Tsyganenko. This is the **authoritative reference implementation** of the T96 model — the same Fortran code used in published research. The Python package provides thin bindings over the compiled Fortran routines.

Key routines used:

| geopack call | Purpose |
|---|---|
| `geopack.recalc(ut_timestamp)` | Initialise GSM coordinate frame for a Unix timestamp; returns dipole tilt $\psi$ in radians |
| `geopack.igrf_gsm(x, y, z)` | Evaluate IGRF internal field in GSM at $(x, y, z)$ Re; returns $(B_x, B_y, B_z)$ in nT |
| `geopack.t96.t96(parmod, ps, x, y, z)` | Evaluate T96 **external-only** field in GSM; returns $(B_x, B_y, B_z)$ in nT |

The `parmod` array passed to `t96()` has 10 elements:

```
parmod = [Pdyn, Dst, By_IMF, Bz_IMF, 0, 0, 0, 0, 0, 0]
```

Elements 5–10 are reserved (zero-padded) in T96; they are used in later model versions (TS04/TS05).

### 2.2 Thread safety

`geopack` stores coordinate-frame state (dipole tilt, rotation matrices) in **Fortran module-level globals** set by `recalc()`. This makes it **non-reentrant across threads**. The backend serialises all `recalc()` calls using a Python `threading.Lock()`:

```python
_GEOPACK_LOCK = threading.Lock()

with _GEOPACK_LOCK:
    tilt_rad = geopack.recalc(ut_timestamp)
```

After `recalc()`, the returned closure captures the tilt angle and `parmod` values; subsequent `igrf_gsm()` and `t96()` calls are read-only and safe to call concurrently on the same frame state.

### 2.3 IGRF coefficient initialisation (WSL2 note)

`geopack.init_igrf()` normally calls `geopack.update_igrf()` which makes an HTTP request to NOAA to download the latest IGRF coefficient file. In WSL2 and other offline/firewalled environments this request hangs indefinitely.

The backend suppresses this network call by monkey-patching `update_igrf` to a no-op before calling `init_igrf()`:

```python
geopack.update_igrf = lambda local_dir: None   # suppress HTTP request
geopack.init_igrf()                            # loads bundled local coefficients
```

The IGRF-13 coefficients are already bundled inside the installed `geopack` package and are sufficient for all computations through the 2020–2025 epoch period.

**Implementation**: `src/tsyganenko/t96_external.py`

---

## 3. Real-Time Parameter Derivation

### 3.1 Data sources

Real-time solar wind parameters are fetched from **NOAA Space Weather Prediction Center (SWPC)** JSON feeds at `https://services.swpc.noaa.gov/products/solar-wind/`. These feeds provide 2-hour rolling windows at 1-minute resolution from the **DSCOVR** spacecraft at the L1 Lagrange point, approximately 1.5 million km upstream of Earth.

Two feeds are fetched in parallel:

| Feed | URL path | Format | Provides |
|---|---|---|---|
| Plasma | `plasma-2-hour.json` | `[time_tag, density, speed, temperature]` | $n$ (cm⁻³), $v$ (km/s) |
| Magnetic field | `mag-2-hour.json` | `[time_tag, Bx, By, Bz, lon, lat, Bt]` | $B_y^\mathrm{GSM}$, $B_z^\mathrm{GSM}$ (nT) |

The most recent valid data point (working backward from the latest) is selected from each feed.

### 3.2 Dynamic pressure calculation

Solar wind dynamic pressure is derived from plasma density $n$ (cm⁻³) and bulk speed $v$ (km/s):

$$
P_\mathrm{dyn} = m_p \cdot n \cdot v^2 \times 1.6726 \times 10^{-6} \;\; \text{(nPa)}
\tag{3}
$$

where $m_p = 1.6726 \times 10^{-27}$ kg is the proton mass, and the numerical factor converts from SI to nPa assuming a pure proton plasma (helium alpha contribution ~4% typically neglected in T96 parameterisation).

**Example values:**
- Quiet solar wind: $n \approx 5$ cm⁻³, $v \approx 450$ km/s → $P_\mathrm{dyn} \approx 1.7$ nPa
- Moderate storm driver: $n \approx 15$ cm⁻³, $v \approx 600$ km/s → $P_\mathrm{dyn} \approx 9.0$ nPa
- Extreme CME: $n \approx 50$ cm⁻³, $v \approx 900$ km/s → $P_\mathrm{dyn} \approx 67$ nPa (model extrapolation)

### 3.3 IMF components

The DSCOVR magnetometer data is already provided in GSM coordinates ($B_y^\mathrm{GSM}$, $B_z^\mathrm{GSM}$), so no coordinate transformation is required. These are passed directly as $B_y^\mathrm{IMF}$ and $B_z^\mathrm{IMF}$ to the T96 model.

### 3.4 Dst from Kyoto WDC via NOAA (observed)

The Dst geomagnetic index measures the globally-averaged perturbation of the horizontal magnetic field at low-latitude ground stations, dominated by the ring current. NOAA SWPC republishes the Kyoto World Data Centre Dst index as a machine-readable JSON feed at:

```
https://services.swpc.noaa.gov/products/kyoto-dst.json
```

Format: `[["time_tag", "dst"], ["2026-03-11 12:00:00", "-24"], ...]` — hourly cadence, approximately 1–6 hours behind real time (provisional Dst; final Dst from Kyoto is delayed ~1 month). The feed covers the most recent ~7 days (~168 hourly values).

The application fetches this feed alongside the DSCOVR plasma and magnetometer data, selecting the most recent valid (non-null) row. No derived proxy is needed.

**Fallback**: If the Kyoto/NOAA feed is unavailable (network timeout, feed outage), the application falls back to the first-order proxy:

$$
\mathrm{Dst}_\mathrm{fallback} \approx \min\!\left(0,\; 7 \cdot B_z^\mathrm{IMF}\right) \;\; \text{(nT)}
\tag{4}
$$

This proxy exploits the empirical correlation between southward IMF and ring current injection (Burton et al., 1975). It is used only when observed Dst is unavailable.

**Observed vs proxy accuracy**: During quiet conditions ($B_z \approx 0$, Dst $\approx$ +10 to −30 nT), the proxy produces Dst $\approx 0$, a 10–30 nT error. During moderate storm main phase, the proxy underestimates the Dst depression by 2–5× because ring current buildup lags the IMF by 1–3 hours and has a ~10-hour decay timescale. The observed Kyoto Dst captures both effects correctly.

**The `source` field** in the `/api/params` response indicates which path was used: `"NOAA DSCOVR + Dst:Kyoto/NOAA"` for the observed path, or `"NOAA DSCOVR + Dst:proxy"` if the Kyoto feed failed.

**Reference (Burton equation, used only as fallback)**: Burton, R. K., McPherron, R. L., & Russell, C. T. (1975). *An empirical relationship between interplanetary conditions and Dst.* Journal of Geophysical Research, 80(31), 4204–4214.

### 3.5 Dipole tilt angle

The dipole tilt angle $\psi$ is derived directly from the UTC timestamp by `geopack.recalc(ut_timestamp)`, which computes the Sun–Earth geometry and the dipole axis orientation. No solar wind data is needed for this quantity. Typical values: $\psi \in [-34°, +34°]$, varying with season (annual) and universal time (diurnal).

### 3.6 Real-time fetch behaviour

The `/api/params` endpoint:
1. Fetches both NOAA feeds concurrently (asyncio, `run_in_executor`)
2. Applies a 5-second timeout per request
3. Iterates backward through the 2-hour window to find the most recent non-null entry
4. Computes $P_\mathrm{dyn}$, passes $B_y$, $B_z$ directly, and estimates Dst via Eq. (4)
5. Falls back to quiet-time defaults (`pdyn=2.0, dst=−10, by=0, bz=−2`) if the fetch fails

The frontend polls `/api/params` every 60 seconds when "Use Real-Time Data" is checked.

---

## 4. Field Function Fallback Chain

When the full geopack/T96 stack is not available (e.g., missing package, import error), the backend falls back in order:

| Priority | Strategy | When used | Physical accuracy |
|---|---|---|---|
| 1 (primary) | IGRF + real T96 external (geopack) | geopack installed, valid timestamp | High — official Fortran model |
| 2 | IGRF only | geopack installed but T96 unavailable | Medium — correct internal field, no storm response |
| 3 | Parametric dipole + ad-hoc corrections | No geopack | Low — qualitative only |

**Strategy 3** (dipole fallback) uses a tilted dipole field:

$$
\mathbf{B}_\mathrm{dipole}(\mathbf{r}) = \frac{B_0}{r^5}\left[3(\hat{\mathbf{m}}\cdot\mathbf{r})\mathbf{r} - r^2\hat{\mathbf{m}}\right]
\tag{5}
$$

with $B_0 = -30000$ nT at $r=1\,R_E$, and ad-hoc corrections for the ring current (Gaussian centred at $r \approx 4.5\,R_E$, scaled by Dst) and tail current sheet (tanh profile, scaled by $|B_z^\mathrm{IMF}|$ and $|\mathrm{Dst}|$). These corrections capture qualitative storm-time topology changes but are not validated against spacecraft data and should not be used for quantitative research.

**Implementation**: `src/server/app.py` — `_build_field_fn()` (strategies 1–3), `_dipole_field()` (strategy 3 base field)

---

## 5. Complete Parameter Flow

The following diagram shows the end-to-end flow from observation to field line trace:

```
NOAA DSCOVR L1 spacecraft
  │
  ├── plasma-2-hour.json: density n (cm⁻³), speed v (km/s)
  │     └── Pdyn = 1.6726e-6 × n × v²   [nPa]
  │
  ├── mag-2-hour.json: By_GSM, Bz_GSM   [nT]
  │     ├── By_IMF = By_GSM              (direct)
  │     ├── Bz_IMF = Bz_GSM              (direct)
  │     └── Dst_est = min(0, 7 × Bz)    [nT proxy]
  │
  └── UTC timestamp
        └── ψ = geopack.recalc(ut)      [dipole tilt, radians]
              │
              └── parmod = [Pdyn, Dst, By, Bz, 0,0,0,0,0,0]
                    │
                    ├── B_IGRF(r) = geopack.igrf_gsm(x, y, z)
                    ├── B_T96(r)  = geopack.t96.t96(parmod, ψ, x, y, z)
                    └── B_total(r) = B_IGRF + B_T96
                          │
                          └── RK45 field line tracer
                                └── /api/trace → JSON response → Three.js
```

---

## 6. Limitations

1. **T96 not T01/TS04**: T96 is the 1995 model. Later models (T01, TS04, TS07) have improved current system representations, especially for storm-time and asymmetric magnetosphere conditions. T96 is appropriate for educational and exploratory use; for research-quality storm-time analysis, upgrade to TS04 or TS07.

2. **Dst proxy accuracy**: The $\mathrm{Dst} \approx 7 \cdot B_z$ estimate (Eq. 4) is crude. During storm main phases the actual Dst can be 2–5× more negative than this proxy predicts. Users performing storm-time analysis should input observed Dst manually via the slider.

3. **No G-index or W-index**: T01 and TS04 use additional parameters ($G_1$, $G_2$, $W_1$–$W_6$) derived from the IMF history. T96 uses only the four instantaneous parameters listed in Section 1.1; it has no memory of prior solar wind conditions.

4. **geopack thread safety**: The geopack Fortran library stores state in module-level globals. The backend serialises all `recalc()` calls. For high-throughput production use (many simultaneous users), consider process-level isolation or a process pool executor.

5. **DSCOVR feed latency**: NOAA DSCOVR real-time data has ~15-minute latency at L1. For real-time aurora forecasting or event detection, this lag matters. For visualisation and parameter-space exploration, it is sufficient.

---

## 7. Quick Reference: Parameter Ranges

| Condition | $P_\mathrm{dyn}$ (nPa) | Dst (nT) | $B_z^\mathrm{IMF}$ (nT) |
|---|---|---|---|
| Typical quiet | 1–3 | −10 to −30 | ±5 |
| Moderate storm (Kp 5–6) | 3–8 | −50 to −100 | −5 to −15 |
| Intense storm (Kp 7–8) | 5–15 | −100 to −200 | −15 to −25 |
| Extreme storm (Kp 9) | 10–30+ | −200 to −400 | −20 to −50 |

The application's preset buttons use:
- **Quiet**: Pdyn=2, Dst=−10, By=0, Bz=0
- **Storm**: Pdyn=8, Dst=−100, By=5, Bz=−15
- **Extreme storm**: Pdyn=20, Dst=−300, By=10, Bz=−30

---

## Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- Burton, R. K., McPherron, R. L., & Russell, C. T. (1975). *An empirical relationship between interplanetary conditions and Dst.* Journal of Geophysical Research, 80(31), 4204–4214.
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. **(Primary model reference — T96)**
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208.

---

## Related Documents

- [Project Specification](../../project_spec.md)
- [Tsyganenko Models (Theory)](../theory/tsyganenko_models.md)
- [IGRF Theory](../theory/igrf.md)
- [Visualization Implementation](./visualization.md)
- [T96 Verification](../verification/t96_verification.md)

**Implementation files:**
- `src/tsyganenko/t96_external.py` — geopack wrapper, `build_total_field_fn()`, thread lock
- `src/server/app.py` — `_build_field_fn()` (fallback chain), `get_realtime_params()` (NOAA fetch + Dst proxy)
