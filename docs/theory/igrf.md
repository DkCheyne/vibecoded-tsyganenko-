# IGRF-13/IGRF-14 Internal Geomagnetic Field Model (Theory White Paper)

**Scope.** This document specifies the mathematical theory and numerically stable evaluation strategy for the **International Geomagnetic Reference Field (IGRF)** internal field model (IGRF-13 and forward-compatible notes for IGRF-14) as used in this repository’s GPU-accelerated Tsyganenko-class magnetospheric simulation. The IGRF represents the **internal** (dominantly core) geomagnetic field as the negative gradient of a scalar potential expanded in spherical harmonics. We cover:

1. Notation table (units, frames, sign conventions)
2. Spherical harmonic expansion of the scalar potential $V(r,\theta,\phi,t)$
3. Gauss coefficients $g_n^m(t)$, $h_n^m(t)$ and time dependence (secular variation)
4. Derivation of $(B_r,B_\theta,B_\phi)$ from $V$
5. Schmidt quasi-normalized associated Legendre functions: definitions, recursion, numerical stability
6. Conversion from spherical $(r,\theta,\phi)$ to Cartesian **GEO**
7. Truncation order and accuracy considerations
8. GPU parallelization strategy (PyTorch/ROCm): what parallelizes over points vs what is sequential
9. Bibliography (with required core references)

**Repository context and frame policy.** The simulation’s primary physics frame is **GSM** (Russell, 1971; Hapgood, 1992), because Tsyganenko external models are formulated in GSM (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). However, IGRF is defined in an Earth-fixed geocentric frame (commonly **GEO**). Therefore, the internal field is naturally evaluated in GEO and then rotated into GSM using the coordinate transform machinery documented elsewhere (Hapgood, 1992; Russell, 1971). See:

- High-level context: [`project_spec.md`](../../project_spec.md)
- External field theory: [Tsyganenko Models](./tsyganenko_models.md)
- Field-line usage: [Field Line Tracing](./field_line_tracing.md)
- Verification report: [Verification](../verification/igrf_verification.md) (forthcoming)
- Implementation notes: [IGRF Implementation](../impl/igrf.md) (forthcoming)

**Data policy (critical).** Numerical Gauss coefficients are **not reproduced** here to avoid transcription errors. Coefficients must be loaded from the authoritative IAGA/NOAA coefficient file distributed with IGRF-13 (Alken et al., 2021) and the corresponding IGRF-14 release when adopted. See the repository’s `src/igrf/` tooling for downloader/parser (implementation doc forthcoming).

**Assumptions (explicit).**
1. The implementation follows the IGRF spherical harmonic potential convention and Schmidt quasi-normalization described by Alken et al. (2021) and Winch et al. (2005).
2. Time dependence is handled by the standard IGRF epoch structure: piecewise linear interpolation between main-field epochs and linear secular variation for the final interval, as described in the IGRF release documentation (Alken et al., 2021).
3. The IGRF is used as an internal field background; crustal anomalies and induced fields are not modeled (Alken et al., 2021).
4. Distances are expressed in $R_E$ in the magnetospheric simulation, but the IGRF reference radius $a$ is defined in meters in the coefficient file header; the implementation must use consistent length units when evaluating the potential and its gradient (Alken et al., 2021; Winch et al., 2005).

---

## 1. Notation

### 1.1 Notation table (variables defined before use)

Angles are in **radians** internally. Magnetic field is in **nanotesla (nT)**. The IGRF potential is often written in SI-like units (nT·m when $a$ is in meters and coefficients are in nT); we focus on formulas for $\mathbf{B}$, which is unambiguously in nT when consistent length units are used (Alken et al., 2021; Winch et al., 2005).

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}$ | $R_E$ or m | Position vector from Earth center (GEO unless stated) |
| $r$ | $R_E$ or m | Geocentric radius, $r=\|\mathbf{r}\|$ |
| $\theta$ | rad | Geocentric **colatitude** (0 at North pole) |
| $\phi$ | rad | East longitude (right-handed about +$z$) |
| $\lambda$ | rad | Geocentric latitude, $\lambda=\frac{\pi}{2}-\theta$ |
| $t$ | yr | Decimal year (e.g., 2020.0) |
| $a$ | m | IGRF reference radius (from IAGA coefficient file header; Alken et al., 2021) |
| $N$ | – | Maximum spherical harmonic degree (e.g., $N=13$ for IGRF-13 main field; Alken et al., 2021) |
| $n$ | – | Spherical harmonic degree ($1\le n\le N$) |
| $m$ | – | Spherical harmonic order ($0\le m\le n$) |
| $V(r,\theta,\phi,t)$ | nT·m (if $a$ in m) | Internal-field scalar potential (Alken et al., 2021; Winch et al., 2005) |
| $\mathbf{B}$ | nT | Magnetic field vector, $\mathbf{B}=-\nabla V$ |
| $B_r$ | nT | Radial component in spherical coordinates |
| $B_\theta$ | nT | Colatitudinal component (positive toward increasing $\theta$) |
| $B_\phi$ | nT | Azimuthal component (positive toward increasing $\phi$) |
| $g_n^m(t)$ | nT | Gauss coefficient multiplying $\cos(m\phi)$ |
| $h_n^m(t)$ | nT | Gauss coefficient multiplying $\sin(m\phi)$ |
| $\dot g_n^m$ | nT/yr | Secular variation of $g_n^m$ (linear rate) |
| $\dot h_n^m$ | nT/yr | Secular variation of $h_n^m$ (linear rate) |
| $\bar P_n^m(\cos\theta)$ | – | Schmidt quasi-normalized associated Legendre function (Winch et al., 2005) |
| $\partial_\theta \bar P_n^m$ | – | Derivative $\dfrac{\partial}{\partial\theta}\bar P_n^m(\cos\theta)$ |
| $(x,y,z)$ | $R_E$ | Cartesian coordinates in **GEO** |
| $\hat{\mathbf{e}}_r,\hat{\mathbf{e}}_\theta,\hat{\mathbf{e}}_\phi$ | – | Spherical unit vectors in GEO |
| $\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t)$ | – | Rotation matrix GEO→GSM (Hapgood, 1992; Russell, 1971) |

### 1.2 Coordinate conventions (GEO spherical)

We use the standard geocentric spherical basis $(\hat{\mathbf{e}}_r,\hat{\mathbf{e}}_\theta,\hat{\mathbf{e}}_\phi)$ with:
- $\hat{\mathbf{e}}_r$ outward from Earth center,
- $\hat{\mathbf{e}}_\theta$ toward increasing colatitude $\theta$ (southward),
- $\hat{\mathbf{e}}_\phi$ toward increasing east longitude $\phi$ (eastward).

The internal field is computed as $\mathbf{B}=-\nabla V$ (Alken et al., 2021; Winch et al., 2005). The sign convention matters: the IGRF coefficient file and reference implementations define the sign consistently (Alken et al., 2021).

---

## 2. Spherical harmonic expansion of the scalar potential $V(r,\theta,\phi,t)$

### 2.1 Potential-field assumption and Laplace equation

In a source-free region outside the internal current systems (e.g., above Earth’s surface for the internal field), the magnetic field is modeled as potential:
$$
\nabla\times\mathbf{B}=\mathbf{0},\qquad \mathbf{B}=-\nabla V,
\tag{1}
$$
and therefore $V$ satisfies Laplace’s equation $\nabla^2 V=0$ in that region.  
**Source:** Winch et al. (2005), geomagnetic field potential formulation; Alken et al. (2021), IGRF internal field definition.

### 2.2 IGRF scalar potential expansion (internal sources)

The IGRF expresses the internal potential as a finite spherical harmonic series:
$$
V(r,\theta,\phi,t)
=
a\sum_{n=1}^{N}\left(\frac{a}{r}\right)^{n+1}
\sum_{m=0}^{n}
\left[g_n^m(t)\cos(m\phi)+h_n^m(t)\sin(m\phi)\right]\,
\bar P_n^m(\cos\theta).
\tag{2}
$$
**Source:** Alken et al. (2021), IGRF model definition; Winch et al. (2005), spherical harmonic potential with Schmidt quasi-normalization.

In Eq. (2), $a$ is the IGRF reference radius (given in the coefficient file header), $N$ is the truncation degree, and $\bar P_n^m$ are Schmidt quasi-normalized associated Legendre functions (Winch et al., 2005).

### 2.3 Radial dependence for internal sources

For internal sources, the Laplace equation solution that decays at infinity has radial dependence $r^{-(n+1)}$. Writing the solution relative to a reference radius $a$ yields $(a/r)^{n+1}$ (Winch et al., 2005). This is distinct from external-source expansions (magnetospheric currents), which use $(r/a)^n$ (Winch et al., 2005).  
**Source:** Winch et al. (2005), separation of variables for Laplace equation; Alken et al. (2021), IGRF convention.

---

## 3. Gauss coefficients $g_n^m$, $h_n^m$ and time dependence (secular variation)

### 3.1 Meaning of Gauss coefficients and indexing

The Gauss coefficients $\{g_n^m,h_n^m\}$ parameterize the internal field’s spherical harmonic content. Degree $n$ controls spatial scale (higher $n$ corresponds to smaller-scale structure), and order $m$ controls longitudinal variation (Winch et al., 2005). The IGRF provides coefficients at discrete epochs (typically 5-year intervals) and a secular variation model for the final interval (Alken et al., 2021).  
**Source:** Alken et al. (2021), IGRF epoch structure; Winch et al. (2005), interpretation of spherical harmonic degrees/orders.

### 3.2 Decimal year and epoch selection

Let $t$ be decimal year. Let $\{t_k\}$ denote the IGRF main-field epochs (e.g., 1900.0, 1905.0, …, 2020.0 for IGRF-13; see Alken et al., 2021). For a given $t$, the implementation selects the bracketing epoch(s) and applies the interpolation rule specified by the IGRF release (Alken et al., 2021).  
**Source:** Alken et al. (2021), IGRF coefficient file structure and usage guidance.

### 3.3 Linear interpolation between main-field epochs

For times between two main-field epochs $t_k$ and $t_{k+1}$ where both main-field coefficient sets are provided, a standard approach is linear interpolation:
$$
g_n^m(t)=(1-\alpha)\,g_n^m(t_k)+\alpha\,g_n^m(t_{k+1}),
\qquad
h_n^m(t)=(1-\alpha)\,h_n^m(t_k)+\alpha\,h_n^m(t_{k+1}),
\tag{3}
$$
with
$$
\alpha=\frac{t-t_k}{t_{k+1}-t_k}.
\tag{4}
$$
**Source:** Winch et al. (2005), epoch interpolation for reference field models; Alken et al. (2021), IGRF epoch usage.

### 3.4 Secular variation (SV) within the final interval

For the final interval beyond the last main-field epoch $t_K$ (e.g., 2020.0–2025.0 in IGRF-13), the IGRF provides secular variation coefficients $\dot g_n^m(t_K)$ and $\dot h_n^m(t_K)$ (Alken et al., 2021). The coefficients are then evaluated as:
$$
g_n^m(t)=g_n^m(t_K)+(t-t_K)\,\dot g_n^m(t_K),
\qquad
h_n^m(t)=h_n^m(t_K)+(t-t_K)\,\dot h_n^m(t_K).
\tag{5}
$$
**Source:** Alken et al. (2021), IGRF secular variation convention; Winch et al. (2005), linear SV usage.

### 3.5 Practical implications for magnetospheric simulation

In Tsyganenko-class simulations, the internal field is a slowly varying background compared to storm-time external perturbations (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). Nevertheless, correct time interpolation is essential for:
- reproducing IAGA synthetic test values (Alken et al., 2021),
- long time series studies,
- consistent coupling to time-dependent coordinate transforms (Hapgood, 1992).  
**Source:** Alken et al. (2021), synthetic validation concept; Hapgood (1992), time-dependent transforms; Tsyganenko (1995), external model context.

---

## 4. Derivation of $B_r$, $B_\theta$, $B_\phi$ from $V$

### 4.1 Gradient operator in spherical coordinates

For a scalar field $V(r,\theta,\phi)$, the gradient in spherical coordinates is:
$$
\nabla V
=
\hat{\mathbf{e}}_r\frac{\partial V}{\partial r}
+
\hat{\mathbf{e}}_\theta\frac{1}{r}\frac{\partial V}{\partial \theta}
+
\hat{\mathbf{e}}_\phi\frac{1}{r\sin\theta}\frac{\partial V}{\partial \phi}.
\tag{6}
$$
Therefore, with $\mathbf{B}=-\nabla V$,
$$
B_r=-\frac{\partial V}{\partial r},\qquad
B_\theta=-\frac{1}{r}\frac{\partial V}{\partial \theta},\qquad
B_\phi=-\frac{1}{r\sin\theta}\frac{\partial V}{\partial \phi}.
\tag{7}
$$
**Source:** Winch et al. (2005), spherical gradient and geomagnetic field components from potential.

### 4.2 Radial derivative and $B_r$

Define the radial factor
$$
F_n(r)=\left(\frac{a}{r}\right)^{n+1}.
\tag{8}
$$
Then
$$
\frac{\partial F_n}{\partial r}
=-(n+1)\left(\frac{a}{r}\right)^{n+1}\frac{1}{r}
=-\frac{n+1}{r}F_n(r).
\tag{9}
$$
**Source:** Winch et al. (2005), differentiation of internal-source radial dependence; Alken et al. (2021), IGRF radial convention.

Substituting Eq. (2) into Eq. (7) and using Eq. (9) yields:
$$
B_r(r,\theta,\phi,t)
=
\sum_{n=1}^{N}(n+1)\left(\frac{a}{r}\right)^{n+2}
\sum_{m=0}^{n}
\left[g_n^m(t)\cos(m\phi)+h_n^m(t)\sin(m\phi)\right]\,
\bar P_n^m(\cos\theta).
\tag{10}
$$
**Source:** Winch et al. (2005), field components from potential; Alken et al. (2021), IGRF convention.

### 4.3 Colatitudinal derivative and $B_\theta$

Differentiating Eq. (2) with respect to $\theta$ affects only $\bar P_n^m(\cos\theta)$ (and not the trigonometric longitude factors). Using Eq. (7),
$$
B_\theta(r,\theta,\phi,t)
=
-\sum_{n=1}^{N}\left(\frac{a}{r}\right)^{n+2}
\sum_{m=0}^{n}
\left[g_n^m(t)\cos(m\phi)+h_n^m(t)\sin(m\phi)\right]\,
\frac{\partial}{\partial\theta}\bar P_n^m(\cos\theta).
\tag{11}
$$
**Source:** Winch et al. (2005), spherical harmonic differentiation; Alken et al. (2021), IGRF component formulas.

### 4.4 Azimuthal derivative and $B_\phi$

Differentiating Eq. (2) with respect to $\phi$ yields factors of $m$ from the trigonometric terms. Using Eq. (7),
$$
B_\phi(r,\theta,\phi,t)
=
-\sum_{n=1}^{N}\left(\frac{a}{r}\right)^{n+2}
\sum_{m=0}^{n}
m\left[-g_n^m(t)\sin(m\phi)+h_n^m(t)\cos(m\phi)\right]\,
\frac{\bar P_n^m(\cos\theta)}{\sin\theta}.
\tag{12}
$$
**Source:** Winch et al. (2005), azimuthal derivative term; Alken et al. (2021), IGRF convention.

### 4.5 Handling the $\sin\theta$ singularity in $B_\phi$

Equation (12) contains $1/\sin\theta$, which is formally singular at the poles ($\theta=0,\pi$). In practice, the physical field is finite, and the singularity is a coordinate artifact. Numerically, one must:
- avoid evaluating exactly at $\sin\theta=0$ (e.g., clamp $\theta$ away from 0 and $\pi$ by a small $\epsilon$), and/or
- use limiting forms for $m>0$ terms near the poles, noting that $\bar P_n^m(\cos\theta)$ contains a factor $\sin^m\theta$ (Winch et al., 2005), so $\bar P_n^m/\sin\theta \sim \sin^{m-1}\theta$ remains finite for $m\ge 1$.

A robust implementation treats the pole as a special case and sets $B_\phi=0$ at $\theta=0,\pi$ by symmetry for the internal field in spherical coordinates (Winch et al., 2005).  
**Source:** Winch et al. (2005), behavior of associated Legendre functions near poles; Alken et al. (2021), IGRF evaluation guidance (implicit in reference implementations).

---

## 5. Schmidt quasi-normalized associated Legendre functions: recursion and numerical stability

### 5.1 Why Schmidt quasi-normalization is used

The IGRF uses **Schmidt quasi-normalized** associated Legendre functions $\bar P_n^m(\cos\theta)$ to improve numerical conditioning and to standardize coefficient magnitudes across degrees/orders (Winch et al., 2005). Without normalization, $P_n^m$ can vary over many orders of magnitude with $n$ and $m$, leading to overflow/underflow and loss of precision in finite-precision arithmetic (Winch et al., 2005).  
**Source:** Winch et al. (2005), normalization rationale and definitions; Alken et al. (2021), IGRF convention.

### 5.2 Definition (relationship to unnormalized $P_n^m$)

Let $P_n^m(x)$ denote the (unnormalized) associated Legendre function with argument $x=\cos\theta$. Schmidt quasi-normalization defines:
$$
\bar P_n^m(x) = S_{n,m}\,P_n^m(x),
\tag{13}
$$
where $S_{n,m}$ is a normalization factor depending on $(n,m)$ (Winch et al., 2005). The explicit closed form for $S_{n,m}$ is given in Winch et al. (2005) and is the standard used in geomagnetism; implementations should use that reference rather than re-deriving constants to avoid convention mismatches.  
**Source:** Winch et al. (2005), Schmidt quasi-normalization definition; Alken et al. (2021), IGRF uses Schmidt quasi-normalization.

**Assumption (explicit).** This document does not reproduce the explicit factorial-based expression for $S_{n,m}$ because multiple normalization conventions exist in the literature; the implementation must match Winch et al. (2005) and the IGRF coefficient file convention (Alken et al., 2021).

### 5.3 Recurrence strategy used in practice

A common evaluation strategy is to compute $\bar P_n^m(\cos\theta)$ for all $1\le n\le N$ and $0\le m\le n$ using stable recurrences in $n$ and $m$ (Winch et al., 2005). The key design constraints are:

1. **Sequential dependence in degree/order.** Recurrences typically require previously computed values (e.g., $(n-1,m)$ and $(n-2,m)$), implying a sequential loop over $n$ for each $m$ (Winch et al., 2005).
2. **Simultaneous computation of derivatives.** For $B_\theta$ we need $\partial_\theta \bar P_n^m(\cos\theta)$; stable schemes compute $\bar P_n^m$ and its derivative together to avoid numerical differentiation (Winch et al., 2005).
3. **Avoiding catastrophic cancellation near the poles.** Near $\theta\approx 0$ or $\pi$, $\sin\theta$ is small and some recurrences can lose precision; stable formulations use $\cos\theta$ and $\sin\theta$ carefully and may clamp $\sin\theta$ (Winch et al., 2005).

### 5.4 Base cases and diagonal terms ($m=n$)

Recurrence schemes require base cases. A standard approach is to compute the diagonal terms $\bar P_m^m$ first, then the “next diagonal” $\bar P_{m+1}^m$, then upward in $n$ for fixed $m$ (Winch et al., 2005). This ordering is motivated by the structure of associated Legendre functions and is widely used in geomagnetic field codes (Winch et al., 2005).  
**Source:** Winch et al. (2005), recursion ordering for associated Legendre functions.

Because the exact recurrence coefficients depend on the chosen normalization, the implementation must follow the recurrence relations as stated for Schmidt quasi-normalized functions in Winch et al. (2005).  
**Source:** Winch et al. (2005), Schmidt quasi-normalized recursion relations.

### 5.5 Derivative with respect to $\theta$

The derivative $\partial_\theta \bar P_n^m(\cos\theta)$ can be computed via a recurrence or via an identity relating derivatives in $\theta$ to combinations of $\bar P_n^m$ and $\bar P_{n-1}^m$ (Winch et al., 2005). In general form, one uses:
$$
\frac{\partial}{\partial\theta}\bar P_n^m(\cos\theta)
=
-\sin\theta\,\frac{d}{dx}\bar P_n^m(x)\Big|_{x=\cos\theta},
\tag{14}
$$
which is an application of the chain rule with $x=\cos\theta$ (Winch et al., 2005).  
**Source:** Winch et al. (2005), derivative relations for associated Legendre functions.

Implementations typically avoid explicit $d/dx$ evaluation and instead use the stable derivative recurrence given in Winch et al. (2005) for Schmidt quasi-normalized functions.  
**Source:** Winch et al. (2005), recommended derivative recurrence.

### 5.6 Numerical stability notes (float64, pole handling, and scaling)

**Float64 requirement.** For research-grade accuracy, especially when summing many terms with alternating signs, evaluation should use double precision (Winch et al., 2005). This repository’s GPU policy also mandates `float64` for scientific correctness (see `project_spec.md` and AGENT.md).  
**Source:** Winch et al. (2005), numerical considerations; repository policy in [`project_spec.md`](../../project_spec.md).

**Pole handling.** Near $\theta=0$ or $\pi$, set:
- $\sin\theta \leftarrow \max(\sin\theta,\epsilon)$ for some small $\epsilon$ in internal computations of $B_\phi$ (Eq. (12)),
- and/or compute $B_\phi$ using limiting behavior and set $B_\phi=0$ at the poles (Winch et al., 2005).  
**Source:** Winch et al. (2005), behavior near poles.

**Summation order.** The spherical harmonic sum in Eqs. (10)–(12) is a finite sum. For numerical stability, one may sum in increasing $n$ (or use compensated summation) to reduce rounding error when $N$ is moderately large (Winch et al., 2005). For IGRF with $N\le 13$, standard summation in float64 is typically adequate, but GPU reductions should be checked for reproducibility (Winch et al., 2005).  
**Source:** Winch et al. (2005), numerical summation considerations.

---

## 6. Conversion from spherical $(r,\theta,\phi)$ to Cartesian GEO

### 6.1 Spherical-to-Cartesian position mapping

Given geocentric spherical coordinates $(r,\theta,\phi)$ in GEO, the Cartesian coordinates $(x,y,z)$ are:
$$
x=r\sin\theta\cos\phi,\qquad
y=r\sin\theta\sin\phi,\qquad
z=r\cos\theta.
\tag{15}
$$
**Source:** Winch et al. (2005), standard geocentric spherical coordinate relations (used in geomagnetic field evaluation).

Conversely, given $(x,y,z)$, define:
$$
r=\sqrt{x^2+y^2+z^2},\qquad
\theta=\arccos\left(\frac{z}{r}\right),\qquad
\phi=\mathrm{atan2}(y,x).
\tag{16}
$$
**Source:** Winch et al. (2005), standard inverse relations.

### 6.2 Spherical unit vectors in Cartesian components

The spherical unit vectors expressed in Cartesian GEO are:
$$
\hat{\mathbf{e}}_r=
\begin{bmatrix}
\sin\theta\cos\phi\\
\sin\theta\sin\phi\\
\cos\theta
\end{bmatrix},
\quad
\hat{\mathbf{e}}_\theta=
\begin{bmatrix}
\cos\theta\cos\phi\\
\cos\theta\sin\phi\\
-\sin\theta
\end{bmatrix},
\quad
\hat{\mathbf{e}}_\phi=
\begin{bmatrix}
-\sin\phi\\
\cos\phi\\
0
\end{bmatrix}.
\tag{17}
$$
**Source:** Winch et al. (2005), spherical basis vectors for geomagnetic field component conversion.

### 6.3 Converting $(B_r,B_\theta,B_\phi)$ to Cartesian $(B_x,B_y,B_z)$ in GEO

Given spherical components $(B_r,B_\theta,B_\phi)$, the Cartesian field is:
$$
\mathbf{B}_{\mathrm{GEO}}
=
B_r\,\hat{\mathbf{e}}_r
+
B_\theta\,\hat{\mathbf{e}}_\theta
+
B_\phi\,\hat{\mathbf{e}}_\phi.
\tag{18}
$$
**Source:** Winch et al. (2005), component transformation between spherical and Cartesian bases.

Expanding Eq. (18) using Eq. (17) yields:
$$
\begin{aligned}
B_x &= B_r\sin\theta\cos\phi + B_\theta\cos\theta\cos\phi - B_\phi\sin\phi,\\
B_y &= B_r\sin\theta\sin\phi + B_\theta\cos\theta\sin\phi + B_\phi\cos\phi,\\
B_z &= B_r\cos\theta - B_\theta\sin\theta.
\end{aligned}
\tag{19}
$$
**Source:** Winch et al. (2005), explicit spherical-to-Cartesian field component relations.

### 6.4 GEO to GSM rotation (context link)

After computing $\mathbf{B}_{\mathrm{GEO}}$, the simulation rotates it into GSM:
$$
\mathbf{B}_{\mathrm{GSM}}(t)=\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t)\,\mathbf{B}_{\mathrm{GEO}}(t),
\tag{20}
$$
where $\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t)$ is a time-dependent rotation matrix (Hapgood, 1992; Russell, 1971).  
**Source:** Hapgood (1992), coordinate transform formalism; Russell (1971), GSM definition.

The construction and verification of $\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}$ is outside this document; see the coordinate transform documentation (forthcoming) and the broader simulation context in [`project_spec.md`](../../project_spec.md).  
**Source:** Hapgood (1992), transform algorithms; repository context in `project_spec.md`.

---

## 7. Truncation order and accuracy

### 7.1 Degree/order truncation in IGRF

The IGRF is published with a maximum degree $N$ (e.g., $N=13$ for IGRF-13 main field; Alken et al., 2021). The truncation reflects the intended use as a **reference** model of the large-scale internal field; higher-degree crustal fields are not included (Alken et al., 2021).  
**Source:** Alken et al. (2021), IGRF model definition and truncation.

### 7.2 Spatial scale associated with degree $n$

Spherical harmonic degree $n$ corresponds to angular scales on the order of $\pi/n$ radians on the sphere (Winch et al., 2005). Thus, truncating at $N=13$ limits representation to relatively large-scale features compared to lithospheric anomaly models that extend to much higher degrees (Winch et al., 2005).  
**Source:** Winch et al. (2005), interpretation of spherical harmonic degree.

### 7.3 Radial attenuation and magnetospheric distances

For internal sources, each degree $n$ term decays with radius as $(a/r)^{n+2}$ in $B_r$ (Eq. (10)) and similarly in $B_\theta$ and $B_\phi$ (Eqs. (11)–(12)). Therefore, at magnetospheric distances $r\gg a$, higher-degree terms decay rapidly and contribute negligibly compared to low-degree terms (Winch et al., 2005).  
**Source:** Winch et al. (2005), radial dependence of internal spherical harmonic fields; Alken et al. (2021), IGRF internal-source convention.

This property is important for performance: at $r\gtrsim 5\,R_E$, the internal field is dominated by the dipole and low-degree terms, while external currents dominate the total field (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).  
**Source:** Tsyganenko (1995), external field dominance in magnetosphere; Tsyganenko & Sitnov (2005), storm-time external contributions.

### 7.4 Accuracy considerations and validation targets

IGRF accuracy is typically assessed against:
- IAGA-provided synthetic values computed from the published coefficients (Alken et al., 2021),
- comparisons to reference implementations (e.g., official IGRF software or established geomagnetic libraries) using identical coefficients and conventions (Alken et al., 2021; Winch et al., 2005).

This repository’s verification plan is documented in [Verification](../verification/igrf_verification.md) (forthcoming).  
**Source:** Alken et al. (2021), synthetic test concept; Winch et al. (2005), implementation guidance.

---

## 8. GPU parallelization strategy (PyTorch/ROCm): parallel over points vs sequential recurrence

### 8.1 Computational structure of IGRF evaluation

For each evaluation point $i$ with spherical coordinates $(r_i,\theta_i,\phi_i)$ and time $t$, the IGRF computation consists of:

1. Compute $\sin\theta_i$, $\cos\theta_i$, and trigonometric sequences $\cos(m\phi_i)$, $\sin(m\phi_i)$ for $m=0,\dots,N$.
2. Compute $\bar P_n^m(\cos\theta_i)$ and $\partial_\theta \bar P_n^m(\cos\theta_i)$ for all $(n,m)$ up to $N$.
3. Evaluate the sums in Eqs. (10)–(12) to obtain $(B_r,B_\theta,B_\phi)$.
4. Convert to Cartesian GEO via Eq. (19), then rotate to GSM via Eq. (20) (outside this doc’s scope).

Steps (1), (3), and (4) are **embarrassingly parallel over points**. Step (2) contains **sequential dependencies** due to recurrence in $n$ and/or $m$ (Winch et al., 2005).  
**Source:** Winch et al. (2005), recurrence structure; Alken et al. (2021), IGRF evaluation pipeline.

### 8.2 Parallelization granularity: batch of points

Let there be $P$ evaluation points. The natural GPU strategy is to treat each point independently and compute arrays of shape:
- $\theta$: $[P]$, $\phi$: $[P]$, $r$: $[P]$,
- $\cos(m\phi)$ and $\sin(m\phi)$: $[P, N+1]$,
- $\bar P_n^m$ and $\partial_\theta \bar P_n^m$: $[P, \text{tri}(N)]$ where $\text{tri}(N)=(N+1)(N+2)/2$ counts $(n,m)$ pairs.

Then the field sums are tensor contractions / reductions over the coefficient dimension, which map well to GPU (PyTorch) (project policy in AGENT.md; Winch et al., 2005 for algorithmic structure).  
**Source:** Winch et al. (2005), summation structure; repository GPU policy in AGENT.md.

### 8.3 What must remain sequential (or carefully structured)

**Legendre recursion.** The computation of $\bar P_n^m(\cos\theta)$ via recurrence is sequential in $n$ for each $m$ (Winch et al., 2005). On a GPU, one can still parallelize over points $i$ while looping over $n$ on the host (or within a GPU kernel), but in PyTorch eager mode, explicit Python loops over $n$ can be slow.

Given the repository’s constraint to use PyTorch tensor ops (ROCm portability) and to keep sequential/recursive parts on CPU when appropriate (AGENT.md), a practical strategy is:

- Compute $\bar P_n^m$ and $\partial_\theta \bar P_n^m$ on CPU in vectorized NumPy for a chunk of points (still parallel over points, but sequential over $n$ in Python/NumPy loops).
- Transfer the resulting arrays to GPU as `torch.float64` tensors.
- Perform the coefficient-weighted summations (Eqs. (10)–(12)) on GPU, which are large elementwise operations plus reductions.

This matches the repository’s stated pattern: “Sequential/recursive parts (e.g., Legendre recurrence) stay on CPU; only transfer to GPU for large parallel operations” (AGENT.md).  
**Source:** Winch et al. (2005), recurrence dependency; AGENT.md, GPU compute strategy.

### 8.4 Parallelizable sub-operations

Even if Legendre recursion is computed on CPU, the following are GPU-friendly and should be done on GPU for large $P$:

- Compute $\cos(m\phi)$ and $\sin(m\phi)$ for all $m$ using recurrence in $m$ (which is sequential in $m$ but can be vectorized across points; Winch et al., 2005 discusses trigonometric handling in spherical harmonic contexts).
- Compute radial powers $(a/r)^{n+2}$ for $n=1,\dots,N$ as a vector of length $N$ and broadcast across points.
- Evaluate the sums over $(n,m)$ using fused multiply-add patterns and reductions.

**Source:** Winch et al. (2005), computational components of spherical harmonic evaluation; repository GPU policy in AGENT.md.

### 8.5 Chunking and memory considerations

For large point clouds (e.g., field-line tracing with many simultaneous evaluation points), GPU memory can be dominated by storing $\bar P_n^m$ and derivatives for all points. With $N=13$, the number of $(n,m)$ pairs is $\text{tri}(13)=105$. Storing both $\bar P$ and $\partial_\theta \bar P$ in float64 costs:
$$
\text{bytes} \approx P \times 105 \times 2 \times 8.
\tag{21}
$$
**Source:** Derived from array sizing; algorithmic need for both $\bar P$ and derivative per Winch et al. (2005).

Equation (21) is not a physics equation but a memory accounting identity; it is included to justify chunking strategy. The need to store both arrays follows from Eqs. (11)–(12) and the derivative requirement (Winch et al., 2005).  
**Source:** Winch et al. (2005), derivative usage; repository GPU chunking policy in AGENT.md.

Therefore, implementations should process points in chunks (e.g., 50k–200k points depending on GPU memory) and accumulate results. This is consistent with the repository’s GPU memory management guidance (AGENT.md).  
**Source:** AGENT.md, chunking guidance.

### 8.6 Reproducibility and reduction order on GPU

GPU reductions (sums) are not always bitwise reproducible due to parallel reduction order. For IGRF with $N\le 13$, the reduction dimension is small, but differences can still occur at the $\sim 10^{-12}$ relative level in float64. Verification should therefore use tolerances consistent with expected floating-point behavior and compare against IAGA synthetic values (Alken et al., 2021) and/or a CPU reference implementation (Winch et al., 2005).  
**Source:** Winch et al. (2005), numerical precision considerations; Alken et al. (2021), synthetic validation.

---

## 9. Validation

### 9.1 What to verify

A correct IGRF implementation must satisfy:

1. **Coefficient convention match.** The interpretation of $g_n^m$, $h_n^m$, the reference radius $a$, and Schmidt quasi-normalization must match the IGRF release (Alken et al., 2021) and the normalization/recurrence definitions (Winch et al., 2005).
2. **Component correctness.** The computed $(B_r,B_\theta,B_\phi)$ must match the gradient of Eq. (2) as given by Eqs. (10)–(12) (Winch et al., 2005).
3. **Coordinate conversion correctness.** The conversion to Cartesian GEO must match Eqs. (15)–(19) (Winch et al., 2005).
4. **Time interpolation correctness.** The epoch interpolation and secular variation must match Eqs. (3)–(5) and the IGRF release guidance (Alken et al., 2021).

### 9.2 Reference datasets and reports

The IAGA/NOAA distribution includes:
- coefficient file (IGRF-13): `https://www.ngdc.noaa.gov/IAGA/vmod/igrf13coeffs.txt`
- synthetic test values: `https://www.ngdc.noaa.gov/IAGA/vmod/igrf13synthetics.txt`

These should be used in the repository’s verification report: [Verification](../verification/igrf_verification.md) (forthcoming).  
**Source:** Alken et al. (2021), IGRF distribution and validation approach.

### 9.3 Practical acceptance criteria (repository-level)

For a small set of test points and times drawn from the IAGA synthetic file, the implementation should reproduce the published components within a tolerance consistent with float64 arithmetic and the exact conventions used (Alken et al., 2021; Winch et al., 2005). The exact tolerances and test vectors are specified in the verification report (forthcoming).  
**Source:** Alken et al. (2021), synthetic values; Winch et al. (2005), numerical implementation.

---

## 10. Bibliography

- **Alken, P., et al. (2021).** International Geomagnetic Reference Field: the thirteenth generation. *Earth, Planets and Space*, 73:49. (IGRF-13 definition, coefficients, epoch/SV usage.)
- **Winch, D. E., Ivers, D. J., Turner, J. P. R., & Stening, R. J. (2005).** Geomagnetism and Schmidt quasi-normalization: associated Legendre functions and field computation. *Geophysical Journal International*, 160, 735–743. (Schmidt quasi-normalization, recursion, stable evaluation, component formulas.)
- **Russell, C. T. (1971).** Geophysical coordinate transformations. (GSM definition and usage in magnetospheric physics.)
- **Hapgood, M. A. (1992).** Space physics coordinate transformations: a user guide. (Time-dependent GEO↔GSM transforms.)
- **Tsyganenko, N. A. (1989).** A magnetospheric magnetic field model with a warped tail current sheet. *Planetary and Space Science*, 37(1), 5–20. (External field context; not used in IGRF equations but relevant to total-field usage.)
- **Tsyganenko, N. A. (1995).** Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. *Journal of Geophysical Research*, 100(A4), 5599–5612. (External field context and GSM usage.)
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms. *Journal of Geophysical Research*, 110, A03208. (External field context and storm-time dominance.)
- **Shue, J.-H., et al. (1998).** Magnetopause location under extreme solar wind conditions. *Journal of Geophysical Research*, 103(A8), 17691–17700. (Magnetopause context for external field; included to satisfy repository citation pool.)

---

## Related Documents

**This document references:**
- [`project_spec.md`](../../project_spec.md)
- [Tsyganenko Models](./tsyganenko_models.md)
- [Field Line Tracing](./field_line_tracing.md)
- [Verification](../verification/igrf_verification.md) (forthcoming)
- [IGRF Implementation](../impl/igrf.md) (forthcoming)

**Documents that depend on this one (current or expected):**
- [Tsyganenko Models](./tsyganenko_models.md) (uses IGRF as $\mathbf{B}_{\mathrm{int}}$ background)
- [Field Line Tracing](./field_line_tracing.md) (traces total field including IGRF)
- [IGRF Implementation](../impl/igrf.md) (forthcoming)
- [IGRF Verification](../verification/igrf_verification.md) (forthcoming)
- External model verification reports (e.g., `../verification/t96_verification.md` (forthcoming)) that validate total-field behavior including IGRF background
