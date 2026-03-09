# IGRF-13/IGRF-14 Internal Geomagnetic Field Model (Theory White Paper)

**Scope.** This document provides a research-grade, implementation-oriented theory description of the **International Geomagnetic Reference Field (IGRF)** internal field model as used in this repository’s GPU-accelerated magnetospheric simulation. The IGRF describes the **internal** (primarily core) geomagnetic field as the gradient of a scalar potential expanded in spherical harmonics. We emphasize: (i) the scalar potential formulation, (ii) Gauss coefficients and their time dependence (secular variation), (iii) derivation of spherical field components, (iv) Schmidt quasi-normalized associated Legendre functions and stable recursion, (v) coordinate conversion to Cartesian **GEO**, (vi) truncation/accuracy considerations, and (vii) a GPU parallelization strategy consistent with the project’s PyTorch/ROCm constraints.

**Coordinate-frame policy.** This repository uses **GSM** as the primary frame for magnetospheric physics. However, the IGRF is defined in an Earth-fixed geocentric frame (commonly **GEO**). Therefore, IGRF evaluation is naturally performed in GEO and then rotated into GSM using the coordinate transform machinery described elsewhere in `docs/` (see `docs/theory/` and `src/coords/`). The present document focuses on the IGRF itself; frame transforms follow standard conventions (Hapgood, 1992; Russell, 1971).

**Data policy (critical).** Numerical Gauss coefficients are *not reproduced* here to avoid transcription errors. Coefficients must be loaded from the authoritative IAGA/NOAA coefficient file (Alken et al., 2021; IAGA distribution). See repository tooling and `src/igrf/` for the downloader/parser.

---

## 1. Notation

All angles are in **radians** internally. Distances are in Earth radii ($R_E$) unless otherwise stated. Magnetic field is in **nanotesla (nT)**. The IGRF potential is typically expressed in SI units (tesla·meter) in the literature; in implementation we often compute in nT with consistent scaling. Where unit conventions differ across sources, we follow the IGRF convention used in the coefficient files and document the conversion explicitly.

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}$ | $R_E$ or m | Position vector from Earth center |
| $r$ | $R_E$ or m | Geocentric radius, $r=\|\mathbf{r}\|$ |
| $\theta$ | rad | Geocentric colatitude (0 at North pole) |
| $\phi$ | rad | East longitude (right-handed about +$z$) |
| $a$ | m | IGRF reference radius (see IAGA coefficient file header; Alken et al., 2021) |
| $V(r,\theta,\phi,t)$ | (varies) | Internal-field scalar potential at time $t$ |
| $\mathbf{B}$ | nT | Magnetic field vector, $\mathbf{B}=-\nabla V$ |
| $B_r$ | nT | Radial component of $\mathbf{B}$ in spherical coordinates |
| $B_\theta$ | nT | Colatitudinal component (positive toward increasing $\theta$) |
| $B_\phi$ | nT | Azimuthal component (positive toward increasing $\phi$) |
| $n$ | – | Spherical harmonic degree ($n\ge 1$) |
| $m$ | – | Spherical harmonic order ($0\le m\le n$) |
| $g_n^m(t)$ | nT | Gauss coefficient (cosine term) at time $t$ |
| $h_n^m(t)$ | nT | Gauss coefficient (sine term) at time $t$ |
| $\dot g_n^m$ | nT/yr | Secular variation of $g_n^m$ (linear rate) |
| $\dot h_n^m$ | nT/yr | Secular variation of $h_n^m$ (linear rate) |
| $\bar P_n^m(\cos\theta)$ | – | Schmidt quasi-normalized associated Legendre function |
| $\partial_\theta \bar P_n^m$ | – | Derivative w.r.t. $\theta$ |
| $\lambda$ | rad | Geocentric latitude, $\lambda=\frac{\pi}{2}-\theta$ |
| $(x,y,z)$ | $R_E$ | Cartesian coordinates in **GEO** |
| $\mathbf{R}_{\text{GEO}\to\text{GSM}}$ | – | Rotation matrix from GEO to GSM (Hapgood, 1992; Russell, 1971) |

### 1.2 Sign conventions and component definitions

We adopt the standard geocentric spherical basis $(\hat{\mathbf{e}}_r,\hat{\mathbf{e}}_\theta,\hat{\mathbf{e}}_\phi)$ with:
- $\hat{\mathbf{e}}_r$ pointing outward from Earth center,
- $\hat{\mathbf{e}}_\theta$ pointing toward increasing colatitude $\theta$ (southward),
- $\hat{\mathbf{e}}_\phi$ pointing toward increasing east longitude $\phi$ (eastward).

With these conventions, the internal field is computed from the scalar potential as $\mathbf{B}=-\nabla V$ (Alken et al., 2021, IGRF definition; Winch et al., 2005, spherical harmonic geomagnetic field formulation).

---

## 2. Spherical harmonic expansion of the scalar potential $V(r,\theta,\phi)$

### 2.1 Potential-field assumption for the internal field

Outside the conducting core and in the absence of internal currents in the region of interest (e.g., above Earth’s surface), the internal geomagnetic field is modeled as **potential**:
$$
\nabla \times \mathbf{B} = \mathbf{0}, \qquad \mathbf{B} = -\nabla V,
\tag{1}
$$
so that $V$ satisfies Laplace’s equation $\nabla^2 V = 0$ in source-free space.  
**Source:** Winch et al. (2005), geomagnetic field as gradient of scalar potential; Alken et al. (2021), IGRF internal field definition.

### 2.2 IGRF scalar potential expansion

The IGRF expresses the internal potential as a finite spherical harmonic series:
$$
V(r,\theta,\phi,t)
=
a \sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[
g_n^m(t)\cos(m\phi) + h_n^m(t)\sin(m\phi)
\right]
\,
\bar P_n^m(\cos\theta),
\tag{2}
$$
where:
- $a$ is the IGRF reference radius,
- $N$ is the truncation degree (e.g., $N=13$ for IGRF-13 main field; see Alken et al., 2021),
- $g_n^m(t)$ and $h_n^m(t)$ are Gauss coefficients at time $t$,
- $\bar P_n^m$ are Schmidt quasi-normalized associated Legendre functions.  
**Source:** Alken et al. (2021), IGRF model definition (spherical harmonic potential); Winch et al. (2005), Eq. set for potential expansion and normalization conventions.

**Implementation note (units).** In IGRF coefficient files, $g_n^m$ and $h_n^m$ are provided in nT. The prefactor $a$ and the power $(a/r)^{n+1}$ imply that $V$ has units of nT·m if $a$ and $r$ are in meters. Many implementations compute $\mathbf{B}$ directly in nT by carrying $a$ and $r$ in consistent length units and applying the gradient formulas below (Alken et al., 2021; Winch et al., 2005).

### 2.3 Why the radial dependence is $(a/r)^{n+1}$

For internal sources, the solution of Laplace’s equation that remains finite at infinity has radial dependence $r^{-(n+1)}$. Writing the potential relative to a reference radius $a$ yields $(a/r)^{n+1}$ (Winch et al., 2005, spherical harmonic solutions of Laplace’s equation; Alken et al., 2021, IGRF convention). This is distinct from external-source expansions (e.g., magnetospheric currents) which scale as $(r/a)^n$.

---

## 3. Gauss coefficients $g_n^m$, $h_n^m$ and time dependence (secular variation)

### 3.1 Definition and indexing

The Gauss coefficients $\{g_n^m, h_n^m\}$ parameterize the internal field’s spherical harmonic content. Degree $n$ controls spatial scale (higher $n$ → smaller-scale features), and order $m$ controls longitudinal structure (Winch et al., 2005). The IGRF provides coefficients for discrete epochs (typically 5-year intervals) and a secular variation model for the final interval (Alken et al., 2021).

### 3.2 Piecewise-linear time dependence within an epoch interval

Let $t$ denote decimal year (e.g., 2020.0). For a given epoch $t_k$ with main-field coefficients $g_n^m(t_k)$ and $h_n^m(t_k)$, and secular variation coefficients $\dot g_n^m(t_k)$ and $\dot h_n^m(t_k)$ valid over the subsequent interval, the standard IGRF interpolation is:
$$
g_n^m(t) = g_n^m(t_k) + (t - t_k)\,\dot g_n^m(t_k),
\qquad
h_n^m(t) = h_n^m(t_k) + (t - t_k)\,\dot h_n^m(t_k),
\tag{3}
$$
for $t$ within the validity range of that secular variation set.  
**Source:** Alken et al. (2021), IGRF time dependence and secular variation convention; Winch et al. (2005), time variation handling for geomagnetic reference models.

**Assumption (explicit).** This document assumes the repository uses the standard IGRF piecewise-linear secular variation within the final 5-year interval, as described by Alken et al. (2021). If IGRF-14 introduces different interpolation guidance, the authoritative IAGA release notes should be followed; this document does not reproduce those notes.

### 3.3 Epoch-to-epoch interpolation for historical times

For times between two main-field epochs $t_k$ and $t_{k+1}$ where both main-field coefficient sets are provided, a common approach is linear interpolation:
$$
g_n^m(t) = (1-\alpha)\,g_n^m(t_k) + \alpha\,g_n^m(t_{k+1}),
\qquad
h_n^m(t) = (1-\alpha)\,h_n^m(t_k) + \alpha\,h_n^m(t_{k+1}),
\tag{4}
$$
with $\alpha = \dfrac{t-t_k}{t_{k+1}-t_k}$.  
**Source:** Winch et al. (2005), interpolation of Gauss coefficients between epochs; Alken et al. (2021), IGRF epoch structure.

**Implementation note.** Many IGRF software packages implement Eq. (4) for all intervals except the final one, where Eq. (3) is used with published secular variation. The exact policy should match the IAGA coefficient file documentation (Alken et al., 2021).

### 3.4 Practical constraints for magnetospheric simulation

In magnetospheric applications, the internal field is typically a slowly varying background compared to external storm-time perturbations. Nonetheless, for long time series or validation against published synthetic values, correct time interpolation is essential (Alken et al., 2021). The coordinate transforms from GEO to GSM also depend on UT and Earth orientation conventions (Hapgood, 1992), so time handling must be consistent across both IGRF and transforms.

---

## 4. Derivation of $B_r$, $B_\theta$, $B_\phi$ from $V$

### 4.1 Gradient in spherical coordinates

For a scalar field $V(r,\theta,\phi)$, the gradient in spherical coordinates is:
$$
\nabla V
=
\hat{\mathbf{e}}_r \frac{\partial V}{\partial r}
+
\hat{\mathbf{e}}_\theta \frac{1}{r}\frac{\partial V}{\partial \theta}
+
\hat{\mathbf{e}}_\phi \frac{1}{r\sin\theta}\frac{\partial V}{\partial \phi}.
\tag{5}
$$
Therefore, with $\mathbf{B}=-\nabla V$,
$$
B_r = -\frac{\partial V}{\partial r},\qquad
B_\theta = -\frac{1}{r}\frac{\partial V}{\partial \theta},\qquad
B_\phi = -\frac{1}{r\sin\theta}\frac{\partial V}{\partial \phi}.
\tag{6}
$$
**Source:** Winch et al. (2005), spherical coordinate expressions for geomagnetic field components from potential.

### 4.2 Radial component $B_r$

Differentiate Eq. (2) with respect to $r$. Define the per-degree radial factor:
$$
F_n(r) = \left(\frac{a}{r}\right)^{n+1}.
\tag{7}
$$
Then:
$$
\frac{\partial}{\partial r}F_n(r)
=
-(n+1)\left(\frac{a}{r}\right)^{n+1}\frac{1}{r}
=
-\frac{n+1}{r}F_n(r).
\tag{8}
$$
**Source:** Winch et al. (2005), differentiation of internal-source radial dependence; Alken et al. (2021), IGRF radial dependence convention.

Substituting into Eq. (2) and applying Eq. (6) yields:
$$
B_r(r,\theta,\phi,t)
=
\sum_{n=1}^{N}
(n+1)\left(\frac{a}{r}\right)^{n+2}
\sum_{m=0}^{n}
\left[
g_n^m(t)\cos(m\phi) + h_n^m(t)\sin(m\phi)
\right]
\bar P_n^m(\cos\theta)\,a,
\tag{9}
$$
where the extra $(a/r)$ factor arises from the derivative and the prefactor $a$.  
**Source:** Winch et al. (2005), standard IGRF component formulas derived from the potential; Alken et al. (2021), IGRF definition.

**Implementation note (common rearrangement).** Many codes rewrite Eq. (9) as:
$$
B_r
=
\sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+2}
\sum_{m=0}^{n}
(n+1)\,
\left[
g_n^m\cos(m\phi) + h_n^m\sin(m\phi)
\right]
\bar P_n^m,
\tag{10}
$$
absorbing $a$ into the unit convention for $V$ and $\mathbf{B}$. The correct placement of $a$ depends on whether $r$ is in meters and whether $g,h$ are in nT; follow the IAGA reference implementation (Alken et al., 2021; Winch et al., 2005).

### 4.3 Colatitudinal component $B_\theta$

Differentiate Eq. (2) with respect to $\theta$:
$$
\frac{\partial V}{\partial \theta}
=
a \sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[
g_n^m\cos(m\phi) + h_n^m\sin(m\phi)
\right]
\frac{\partial}{\partial \theta}\bar P_n^m(\cos\theta).
\tag{11}
$$
Then:
$$
B_\theta(r,\theta,\phi,t)
=
-\frac{a}{r}
\sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[
g_n^m\cos(m\phi) + h_n^m\sin(m\phi)
\right]
\frac{\partial}{\partial \theta}\bar P_n^m(\cos\theta).
\tag{12}
$$
**Source:** Winch et al. (2005), derivation of $B_\theta$ from the potential; Alken et al. (2021), IGRF formulation.

### 4.4 Azimuthal component $B_\phi$

Differentiate Eq. (2) with respect to $\phi$:
$$
\frac{\partial}{\partial \phi}
\left[g_n^m\cos(m\phi) + h_n^m\sin(m\phi)\right]
=
m\left[-g_n^m\sin(m\phi) + h_n^m\cos(m\phi)\right].
\tag{13}
$$
**Source:** Winch et al. (2005), azimuthal derivative in spherical harmonic expansions.

Thus:
$$
\frac{\partial V}{\partial \phi}
=
a \sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
m\left[-g_n^m\sin(m\phi) + h_n^m\cos(m\phi)\right]
\bar P_n^m(\cos\theta),
\tag{14}
$$
and
$$
B_\phi(r,\theta,\phi,t)
=
-\frac{a}{r\sin\theta}
\sum_{n=1}^{N}
\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
m\left[-g_n^m\sin(m\phi) + h_n^m\cos(m\phi)\right]
\bar P_n^m(\cos\theta).
\tag{15}
$$
**Source:** Winch et al. (2005), standard expression for $B_\phi$ in Schmidt-normalized IGRF-like models; Alken et al. (2021), IGRF definition.

### 4.5 Handling the $\sin\theta \to 0$ polar singularity

Eq. (15) contains $1/\sin\theta$, which is singular at the poles. In practice:
- For points extremely close to the poles, $B_\phi$ should approach a finite limit because the $m$-dependent terms vanish appropriately, but floating-point cancellation can occur.
- Stable implementations either (i) avoid evaluating exactly at $\theta=0,\pi$, (ii) use series expansions near the poles, or (iii) compute Cartesian components directly from vector spherical harmonics (Winch et al., 2005, numerical considerations).

**Assumption (explicit).** This repository likely avoids exact pole evaluation in typical magnetospheric grids; if polar evaluation is required (e.g., ionospheric mapping), additional stabilization should be implemented following Winch et al. (2005).

---

## 5. Schmidt quasi-normalized associated Legendre functions

### 5.1 Why Schmidt quasi-normalization is used

The IGRF uses Schmidt quasi-normalized associated Legendre functions to:
1. Maintain consistent coefficient magnitudes across degrees/orders,
2. Improve numerical conditioning of the spherical harmonic sum,
3. Match the published Gauss coefficients (Alken et al., 2021; Winch et al., 2005).

Let $\bar P_n^m(x)$ denote the Schmidt quasi-normalized associated Legendre function with $x=\cos\theta$. The normalization differs from fully normalized or unnormalized conventions; therefore, the normalization used in code must match the coefficient file convention (Winch et al., 2005).

### 5.2 Recursion relations (degree/order recursion)

Efficient evaluation uses recursion in $n$ and $m$ rather than direct computation from factorial definitions. A common stable strategy is:
- compute $\bar P_m^m$ for each $m$,
- compute $\bar P_{m+1}^m$,
- then upward recurse in $n$ for fixed $m$.

The specific recursion coefficients depend on the chosen normalization. Winch et al. (2005) provides recursion relations consistent with Schmidt quasi-normalization used in geomagnetic field modeling software. In Schmidt quasi-normalized form, the recursions can be written generically as:
$$
\bar P_m^m(x) = C_m (1-x^2)^{m/2},
\tag{16}
$$
$$
\bar P_{m+1}^m(x) = D_m x \,\bar P_m^m(x),
\tag{17}
$$
$$
\bar P_n^m(x) = A_{n,m} x\,\bar P_{n-1}^m(x) - B_{n,m}\bar P_{n-2}^m(x), \qquad n\ge m+2,
\tag{18}
$$
where $A_{n,m}$, $B_{n,m}$, $C_m$, and $D_m$ are normalization-dependent constants.  
**Source:** Winch et al. (2005), recursion relations for Schmidt quasi-normalized associated Legendre functions used in geomagnetic field computations.

**Important limitation (explicit).** This document does not reproduce the explicit closed forms of $A_{n,m}$, $B_{n,m}$, $C_m$, $D_m$ because they are easy to mis-transcribe and must match the exact normalization used by the coefficient set. The authoritative expressions should be taken from Winch et al. (2005) and/or the IAGA reference software accompanying IGRF releases (Alken et al., 2021).

### 5.3 Derivatives with respect to $\theta$

The field component $B_\theta$ requires $\partial_\theta \bar P_n^m(\cos\theta)$. One may compute derivatives via:
1. analytic relations between $\partial_\theta \bar P_n^m(\cos\theta)$ and $\bar P_n^{m\pm 1}(\cos\theta)$, or
2. a coupled recursion that produces both $\bar P_n^m$ and its derivative.

Winch et al. (2005) discusses derivative evaluation strategies used in geomagnetic field software. A commonly used identity (in unnormalized form) is:
$$
\frac{\partial}{\partial \theta} P_n^m(\cos\theta)
=
-\sin\theta \,\frac{d}{dx}P_n^m(x)\bigg|_{x=\cos\theta},
\tag{19}
$$
with additional relations for $dP/dx$ in terms of neighboring degrees. In Schmidt quasi-normalized form, the same structure holds but with normalization factors carried consistently.  
**Source:** Winch et al. (2005), derivative relations and numerical evaluation for geomagnetic field models.

**Implementation note.** Many IGRF codes compute $\bar P_n^m$ and $\partial_\theta \bar P_n^m$ together using a recursion that avoids explicit division by $\sin\theta$ except where unavoidable (Winch et al., 2005).

### 5.4 Numerical stability considerations

Key stability issues and mitigations (Winch et al., 2005):
1. **Large $n$ and near-pole behavior.** For $x=\cos\theta\approx \pm 1$, $(1-x^2)^{m/2}$ underflows for moderate $m$. Use double precision and avoid evaluating exactly at the poles.
2. **Recursion direction.** Upward recursion in $n$ for fixed $m$ is typically stable for Schmidt quasi-normalized functions in the IGRF degree range ($N\le 13$), but care is still required for vectorized evaluation across many points.
3. **Derivative coupling.** Computing derivatives via finite differences in $\theta$ is discouraged due to cancellation; use analytic/recursive derivatives (Winch et al., 2005).

Given the modest truncation degree of IGRF (13 for IGRF-13 main field; Alken et al., 2021), stability is generally manageable in float64, but GPU implementations must still avoid branch-heavy code and ensure consistent normalization.

---

## 6. Conversion from spherical $(r,\theta,\phi)$ to Cartesian GEO

### 6.1 Spherical-to-Cartesian position conversion

Given geocentric spherical coordinates $(r,\theta,\phi)$, the corresponding Cartesian coordinates in **GEO** are:
$$
x = r\sin\theta\cos\phi,\qquad
y = r\sin\theta\sin\phi,\qquad
z = r\cos\theta.
\tag{20}
$$
**Source:** Standard spherical coordinate definitions as used in geomagnetic modeling; see Winch et al. (2005) for consistent conventions in geomagnetic field computations.

Conversely:
$$
r = \sqrt{x^2+y^2+z^2},\qquad
\theta = \arccos\left(\frac{z}{r}\right),\qquad
\phi = \mathrm{atan2}(y,x).
\tag{21}
$$
**Source:** Winch et al. (2005), coordinate relations used in geomagnetic field evaluation.

### 6.2 Spherical basis vectors in Cartesian components

To convert field components $(B_r,B_\theta,B_\phi)$ to Cartesian $(B_x,B_y,B_z)$ in GEO, use:
$$
\hat{\mathbf{e}}_r =
\begin{bmatrix}
\sin\theta\cos\phi\\
\sin\theta\sin\phi\\
\cos\theta
\end{bmatrix},
\quad
\hat{\mathbf{e}}_\theta =
\begin{bmatrix}
\cos\theta\cos\phi\\
\cos\theta\sin\phi\\
-\sin\theta
\end{bmatrix},
\quad
\hat{\mathbf{e}}_\phi =
\begin{bmatrix}
-\sin\phi\\
\cos\phi\\
0
\end{bmatrix}.
\tag{22}
$$
Then:
$$
\mathbf{B}_{\text{GEO}} =
B_r \hat{\mathbf{e}}_r + B_\theta \hat{\mathbf{e}}_\theta + B_\phi \hat{\mathbf{e}}_\phi.
\tag{23}
$$
**Source:** Winch et al. (2005), conversion between spherical and Cartesian components for geomagnetic field models.

### 6.3 GEO to GSM rotation (contextual note)

After computing $\mathbf{B}_{\text{GEO}}$, the simulation typically rotates it into GSM:
$$
\mathbf{B}_{\text{GSM}} = \mathbf{R}_{\text{GEO}\to\text{GSM}}(t)\,\mathbf{B}_{\text{GEO}},
\tag{24}
$$
where $\mathbf{R}_{\text{GEO}\to\text{GSM}}(t)$ depends on UT and Earth orientation parameters (Hapgood, 1992) and on the dipole tilt definition (Russell, 1971).  
**Source:** Hapgood (1992), coordinate transformation framework; Russell (1971), dipole tilt and GSM definition.

This document does not derive $\mathbf{R}_{\text{GEO}\to\text{GSM}}$; see the repository’s coordinate transform documentation and implementation.

---

## 7. Truncation order and accuracy

### 7.1 Truncation degree $N$ in IGRF-13/14

The IGRF main field is provided up to a maximum degree/order $N$ (IGRF-13 uses $N=13$ for the main field; Alken et al., 2021). Truncation controls the smallest spatial scales represented:
- Low degrees ($n=1,2,3$) capture dipole/quadrupole/octupole structure.
- Higher degrees capture regional anomalies and smaller-scale lithospheric contributions, though IGRF is primarily a core field model (Alken et al., 2021).

**Important limitation (explicit).** IGRF is not intended to model crustal anomalies at very high degree; for that, dedicated lithospheric field models (e.g., CHAOS, MF7) are used. This repository focuses on magnetospheric simulation where IGRF provides the dominant internal background (Alken et al., 2021).

### 7.2 Error sources relevant to magnetospheric applications

For magnetospheric field line tracing and external model coupling, the dominant error sources are often:
1. External model uncertainty (Tsyganenko model fit limitations; Tsyganenko 1989, 1995, 2005),
2. Coordinate transform errors (time handling, Earth orientation; Hapgood, 1992),
3. IGRF truncation and secular variation approximation (Alken et al., 2021).

The IGRF truncation at $N=13$ is generally sufficient for global magnetospheric applications because external fields dominate at several $R_E$, and internal higher-degree terms decay rapidly with radius as $r^{-(n+2)}$ in $\mathbf{B}$ (from Eq. (10); Winch et al., 2005).

### 7.3 Radial decay and practical cutoff with altitude

From Eq. (10), each degree contributes a factor $(a/r)^{n+2}$ to $B_r$ (and similarly for other components). Thus, at $r \gg a$, high-degree terms become negligible quickly. This motivates:
- using full $N=13$ near Earth (e.g., $r\lesssim 2R_E$),
- optionally reducing $N$ for far-tail evaluations if performance is critical, with quantified error bounds (Winch et al., 2005, decay properties; Alken et al., 2021, degree content).

**Assumption (explicit).** Any adaptive truncation strategy must be validated against IAGA synthetic test values (see Validation section) and should not be enabled by default without documented error analysis.

---

## 8. GPU parallelization strategy

### 8.1 Computational structure of IGRF evaluation

Evaluating $\mathbf{B}$ at $N_p$ points requires:
1. Convert Cartesian positions to spherical $(r,\theta,\phi)$ (Eqs. (21)).
2. Compute $\sin(m\phi)$ and $\cos(m\phi)$ for $m=0,\dots,N$.
3. Compute $\bar P_n^m(\cos\theta)$ and $\partial_\theta \bar P_n^m$ for all $(n,m)$ up to $N$.
4. Interpolate coefficients $g_n^m(t), h_n^m(t)$ (Eqs. (3)–(4)).
5. Accumulate sums for $B_r,B_\theta,B_\phi$ (Eqs. (10), (12), (15)).
6. Convert to Cartesian GEO (Eqs. (22)–(23)).
7. Rotate to GSM if needed (Eq. (24)).

The dominant cost for large $N_p$ is the per-point accumulation over $(n,m)$, which is highly parallel across points.

### 8.2 Parallelism over points (embarrassingly parallel)

For a batch of points, each point’s IGRF evaluation is independent. Therefore:
- **Primary GPU parallelization axis:** points $p=1,\dots,N_p$.
- Each GPU thread (or vector lane) can handle one point’s accumulation, or one can use tensorized operations where dimensions are `[N_p, N_terms]` and reduce over `N_terms`.

This matches the repository’s PyTorch strategy: represent arrays of positions as tensors and compute trigonometric and algebraic operations elementwise (AGENT.md GPU strategy; Alken et al., 2021 model structure).

### 8.3 Operations requiring sequential recurrence

The associated Legendre recursion in Eqs. (16)–(18) has dependencies:
- $\bar P_n^m$ depends on $\bar P_{n-1}^m$ and $\bar P_{n-2}^m$ for fixed $m$,
- and initialization depends on $\bar P_m^m$ and $\bar P_{m+1}^m$.

This introduces a **sequential** dependency in $n$ for each $m$ (Winch et al., 2005). There are two practical strategies:

**Strategy A (CPU recurrence, GPU summation).**
1. Compute $\bar P_n^m(\cos\theta_p)$ and $\partial_\theta \bar P_n^m(\cos\theta_p)$ on CPU for all points $p$ using vectorized NumPy loops over $n,m$ (still fast for $N\le 13$).
2. Transfer the resulting arrays to GPU.
3. Perform the coefficient-weighted sums (Eqs. (10), (12), (15)) on GPU.

This matches the project guidance: “Sequential/recursive parts (e.g., Legendre recurrence) stay on CPU; only transfer to GPU for large parallel operations” (AGENT.md).

**Strategy B (GPU recurrence per point).**
Implement the recursion directly on GPU, with each thread handling one point and iterating over $n,m$ sequentially. This avoids CPU↔GPU transfer but introduces:
- branch-heavy loops,
- potential performance loss due to low arithmetic intensity at small $N$,
- complexity in PyTorch (Python-level loops are slow; custom kernels are disallowed by project constraints).

Given $N=13$, Strategy A is typically preferable unless $N_p$ is extremely large and transfer dominates.

**Assumption (explicit).** The repository’s current IGRF implementation likely follows Strategy A (as suggested by AGENT.md and the referenced GPU_IGRF pattern). If the actual `src/igrf/` code differs, this section should be reconciled with that implementation.

### 8.4 Vectorization of trigonometric terms

For each point, the longitudinal dependence requires $\cos(m\phi)$ and $\sin(m\phi)$ for $m=0,\dots,N$. Efficient computation uses recurrence:
$$
\cos((m+1)\phi) = \cos\phi\cos(m\phi) - \sin\phi\sin(m\phi),
\tag{25}
$$
$$
\sin((m+1)\phi) = \sin\phi\cos(m\phi) + \cos\phi\sin(m\phi),
\tag{26}
$$
initialized with $\cos(0\phi)=1$, $\sin(0\phi)=0$ (standard trigonometric recurrences; used in geomagnetic field codes; see Winch et al., 2005 for computational strategies).  
**Source:** Winch et al. (2005), efficient computation patterns for spherical harmonic sums (including trig recurrences).

These recurrences are sequential in $m$ but cheap and stable for $N\le 13$. They can be computed on CPU alongside Legendre functions or on GPU per point.

### 8.5 Memory layout and reduction strategy

Let the number of harmonic terms be:
$$
N_{\text{terms}} = \sum_{n=1}^{N}(n+1) = \frac{(N+1)(N+2)}{2}-1.
\tag{27}
$$
**Source:** Standard counting of $(n,m)$ pairs; used in spherical harmonic implementations (Winch et al., 2005).

For $N=13$, $N_{\text{terms}}=104$ (computed from Eq. (27)). This is small, so:
- storing $\bar P_n^m$ for all terms per point is feasible,
- reductions over 104 terms are efficient on GPU.

A practical tensorization is:
- Precompute arrays `P[p, term]`, `dP[p, term]`, `cos_mphi[p, m]`, `sin_mphi[p, m]`.
- Build per-term longitudinal factors and multiply by coefficients and radial powers.
- Reduce over `term` to obtain $B_r,B_\theta,B_\phi$.

Because $N_{\text{terms}}$ is small, the overhead of building large intermediate tensors may dominate. A fused approach (compute and accumulate in one pass) is ideal, but in PyTorch one often accepts some intermediate allocations for clarity unless profiling indicates a bottleneck.

### 8.6 Chunking for large point clouds

For very large $N_p$ (e.g., field evaluation on dense 3D grids), GPU memory can be managed by chunking:
- process points in chunks of size $N_c$ (e.g., 100k points as suggested by AGENT.md),
- keep coefficient arrays resident on GPU,
- stream point chunks through the pipeline.

This is consistent with the repository’s GPU compute strategy (AGENT.md).

---

## 9. Validation

### 9.1 Reference data and test methodology

Validation of an IGRF implementation should use authoritative IAGA-provided synthetic test values:
- IGRF coefficient file (e.g., `igrf13coeffs.txt`) and synthetic values file (e.g., `igrf13synthetics.txt`) distributed by NOAA/NCEI (Alken et al., 2021; IAGA distribution referenced in AGENT.md).

A minimal but robust validation plan:
1. Download the coefficient file from the official URL (see AGENT.md authoritative sources).
2. Download the synthetic test file from the official URL (AGENT.md).
3. For a small set of test points (3–5), compare computed $(B_r,B_\theta,B_\phi)$ or $(B_x,B_y,B_z)$ against the synthetic values at specified epochs.
4. Require agreement within the tolerance specified by the IAGA test file documentation (Alken et al., 2021; IAGA test file notes).

**Hard constraint compliance.** This document does not provide numerical test vectors because they must be taken from the authoritative files, not guessed.

### 9.2 Cross-validation with coordinate transforms

Because this repository ultimately uses GSM, validation should also include:
- compute $\mathbf{B}_{\text{GEO}}$ from IGRF,
- rotate to GSM using the repository’s transform implementation,
- compare against a trusted reference implementation that performs the same transform (Hapgood, 1992; Russell, 1971).

This isolates errors due to:
- IGRF harmonic evaluation,
- time interpolation of coefficients,
- GEO↔GSM rotation matrices.

### 9.3 Physical sanity checks

Even without external reference values, basic checks should hold (Winch et al., 2005):
1. At large $r$, $\|\mathbf{B}\|$ decays approximately as $r^{-3}$ dominated by the dipole term ($n=1$).
2. The field is approximately dipolar near Earth when truncating to $n=1$.
3. Symmetry properties: for a pure axial dipole ($m=0$ only), $B_\phi=0$ everywhere (from Eq. (15) since $m=0$ terms vanish).  
**Source:** Winch et al. (2005), interpretation of low-degree terms and component behavior.

---

## 10. Limitations and scope boundaries

1. **Internal-only model.** IGRF represents the internal field; it does not include magnetospheric or ionospheric currents. In this repository, those are modeled by Tsyganenko external fields and other modules (Tsyganenko, 1989, 1995, 2005; see `docs/theory/tsyganenko_models.md`).
2. **Validity range.** IGRF is defined for specific time ranges and updated periodically. Users must ensure the requested time $t$ lies within the model’s validity interval (Alken et al., 2021).
3. **Normalization sensitivity.** Using the wrong Legendre normalization or coefficient convention yields incorrect fields. Always match Schmidt quasi-normalization as specified by IGRF documentation (Alken et al., 2021; Winch et al., 2005).
4. **Polar numerical issues.** Near $\theta=0,\pi$, special care is required for $B_\phi$ and for Legendre evaluation (Winch et al., 2005).
5. **Earth shape.** IGRF is geocentric and does not directly account for ellipsoidal Earth geometry. If geodetic coordinates are required, additional transforms are needed (Winch et al., 2005 discusses coordinate considerations).

---

## 11. Bibliography

This document’s equations and algorithmic guidance are based on the following sources:

- **Alken, P., et al. (2021).** *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, **73**, 49. (IGRF-13 definition, coefficients, time dependence, truncation degree).  
- **Winch, D. E., Ivers, D. J., Turner, J. P. R., & Stening, R. J. (2005).** *Geomagnetism and Schmidt quasi-normalization.* Geophysical Journal International, **160**, 735–743. (Schmidt quasi-normalized Legendre functions, recursion, numerical stability, spherical harmonic field computation).  
- **Hapgood, M. A. (1992).** *Space physics coordinate transformations: A user guide.* Planetary and Space Science. (Coordinate transforms between GEO/GSE/GSM and time dependence).  
- **Russell, C. T. (1971).** *Geophysical coordinate transformations.* (GSM definition and dipole tilt conventions).  
- **Tsyganenko, N. A. (1989).** *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, **37**(1), 5–20. (Context: external field modeling; not used directly in IGRF equations).  
- **Tsyganenko, N. A. (1995).** *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, **100**(A4), 5599–5612. (Context: external field modeling; coupling with internal field).  
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, **110**, A03208. (Context: external field modeling; coupling with internal field).

---
**Cross-references in this repository**
- External field theory: `docs/theory/tsyganenko_models.md`
- Coordinate transforms: see `src/coords/` and associated theory/implementation docs (Hapgood, 1992; Russell, 1971)
- IGRF implementation: `src/igrf/` (downloader/parser/evaluator)
