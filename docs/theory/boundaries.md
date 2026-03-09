# Magnetopause and Bow Shock Boundaries for Tsyganenko-Class Field Simulations (Theory White Paper)

**Scope.** This document specifies the boundary-surface theory used by this repository’s GPU-accelerated Tsyganenko magnetospheric field simulation for (i) magnetopause geometry, (ii) bow shock geometry, and (iii) field-line topology classification (open vs. closed) using boundary-aware termination logic. The intended audience is graduate-level space physics researchers and engineers implementing or validating field-line tracing and topology diagnostics.

**Coordinate and unit policy.** Unless explicitly stated, all vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Distances are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), dynamic pressure is in nanopascals (nPa), and angles are in radians internally (degrees may appear only in tables). This document treats the magnetopause and bow shock as axisymmetric surfaces parameterized by the solar zenith angle $\theta$ measured from the $+\hat{\mathbf{x}}$ GSM axis.

**Repository cross-references.**
- Field-line ODE and numerical integration: `docs/theory/field_line_tracing.md`.
- External field model context (T96/TS04) and use of Shue magnetopause: `docs/theory/tsyganenko_models.md`.
- Coordinate frames and transforms: see the coordinate theory documents in `docs/theory/` (Hapgood, 1992; Russell, 1971).

**Assumptions (explicit).**
1. The magnetopause is represented by the Shue et al. (1998) empirical surface, axisymmetric about the GSM $x$ axis, with parameters $(r_0,\alpha)$ determined from upstream solar wind dynamic pressure $P_{\mathrm{dyn}}$ and IMF $B_z^{\mathrm{IMF}}$ (GSM) (Shue et al., 1998, Eq. (1) and parameterization equations).
2. The bow shock is represented by the Fairfield (1971) empirical surface (Fairfield, 1971, bow shock fit equations). Because multiple equivalent parameterizations exist in the literature, this document describes the functional form and scaling logic and points to the original paper for the authoritative coefficients.
3. Boundary surfaces are used primarily for **field-line tracing termination** and **topology classification**, not as self-consistent MHD discontinuities. Empirical Tsyganenko-class fields are not guaranteed to satisfy exact MHD jump conditions at these surfaces (Tsyganenko, 1995; Tsyganenko and Sitnov, 2005).

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates |
| $r$ | $R_E$ | Geocentric distance, $r=\|\mathbf{r}\|$ |
| $\theta$ | rad | Solar zenith angle from $+\hat{\mathbf{x}}$ in GSM, $\theta=\arccos(x/r)$ (Russell, 1971; Hapgood, 1992) |
| $\phi$ | rad | Azimuth about $x$ axis, $\phi=\mathrm{atan2}(z,y)$ |
| $R_{\mathrm{mp}}(\theta)$ | $R_E$ | Magnetopause radius as a function of $\theta$ (Shue et al., 1998, Eq. (1)) |
| $r_0$ | $R_E$ | Subsolar magnetopause standoff distance (Shue et al., 1998, parameterization equations) |
| $\alpha$ | – | Magnetopause flaring parameter (Shue et al., 1998, parameterization equations) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure (input) |
| $B_z^{\mathrm{IMF}}$ | nT | IMF $B_z$ component in GSM (input) |
| $R_{\mathrm{bs}}(\theta)$ | $R_E$ | Bow shock radius as a function of $\theta$ (Fairfield, 1971, bow shock fit equations) |
| $R_{\mathrm{bs},0}$ | $R_E$ | Bow shock subsolar standoff distance (Fairfield, 1971) |
| $\hat{\mathbf{n}}$ | – | Outward unit normal to a boundary surface |
| $B_n$ | nT | Normal magnetic field component at a surface, $B_n=\mathbf{B}\cdot\hat{\mathbf{n}}$ |
| $\mathbf{B}(\mathbf{r})$ | nT | Total magnetic field (IGRF + external model) |
| $s$ | $R_E$ | Field-line parameter (arc-length-like) used in tracing (see `docs/theory/field_line_tracing.md`) |
| $\mathbf{r}(s)$ | $R_E$ | Field line curve |
| $r_{\max}$ | $R_E$ | Outer termination radius used by tracer (implementation parameter) |

### 1.2 GSM geometry reminder

GSM is defined such that $\hat{\mathbf{x}}$ points from Earth to Sun, $\hat{\mathbf{z}}$ lies in the plane containing the dipole axis and $\hat{\mathbf{x}}$ and points northward, and $\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}$ completes a right-handed system (Russell, 1971; Hapgood, 1992). The solar zenith angle $\theta$ used in Shue-type surfaces is measured from $+\hat{\mathbf{x}}$ (dayside) toward the nightside ($\theta\to\pi$).

---

## 2. Magnetopause: pressure balance concept and Shue et al. (1998) surface

### 2.1 Physical motivation: pressure balance and standoff distance scaling

The dayside magnetopause location is often motivated by a pressure balance between the solar wind and the magnetospheric field/plasma. In its simplest form, one equates the upstream solar wind dynamic pressure $P_{\mathrm{dyn}}$ to the magnetic pressure of the compressed dayside field at the subsolar point. A schematic balance can be written as
$$
P_{\mathrm{dyn}} \sim \frac{B_{\mathrm{mp}}^2}{2\mu_0},
\tag{1}
$$
**Source:** Pressure-balance motivation is standard in magnetopause modeling; the empirical parameterization used here is Shue et al. (1998), who incorporate $P_{\mathrm{dyn}}$ dependence into $r_0$ (Shue et al., 1998, parameterization equations following their Eq. (1)).

Equation (1) is not used directly to compute the boundary in this repository; instead, it motivates why the subsolar standoff distance $r_0$ decreases with increasing $P_{\mathrm{dyn}}$ and why IMF $B_z^{\mathrm{IMF}}$ modifies the boundary via reconnection-driven erosion (Shue et al., 1998, discussion and parameterization).

### 2.2 Shue et al. (1998) magnetopause shape

Shue et al. (1998) propose an axisymmetric magnetopause surface in spherical coordinates about the GSM $x$ axis:
$$
R_{\mathrm{mp}}(\theta) = r_0 \left(\frac{2}{1+\cos\theta}\right)^{\alpha}.
\tag{2}
$$
**Source:** Shue et al. (1998), JGR, 103(A8), 17691–17700, Eq. (1).

Here:
- $R_{\mathrm{mp}}(\theta)$ is the radial distance from Earth center to the magnetopause along direction $\theta$,
- $r_0$ is the subsolar standoff distance ($\theta=0$ gives $R_{\mathrm{mp}}(0)=r_0$),
- $\alpha$ controls the tail flaring; larger $\alpha$ produces a more flared tail (Shue et al., 1998, Eq. (1) and associated discussion).

**Geometric note.** The factor $\left(\frac{2}{1+\cos\theta}\right)^\alpha$ diverges as $\theta\to\pi$ (since $1+\cos\theta\to 0$), reflecting that the Shue surface is intended to represent an open tail extending far downtail rather than a closed surface. In numerical use, one typically caps the surface at a maximum downtail extent or uses it only up to some $\theta_{\max}<\pi$ (Shue et al., 1998, model usage context).

### 2.3 Parameterization of $r_0(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ and $\alpha(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$

Shue et al. (1998) provide empirical formulas for $r_0$ and $\alpha$ as functions of solar wind dynamic pressure $P_{\mathrm{dyn}}$ and IMF $B_z^{\mathrm{IMF}}$ (GSM). In this repository, **the functional dependence must follow Shue et al. (1998)** exactly.

We denote these parameterizations abstractly as
$$
r_0 = r_0\!\left(P_{\mathrm{dyn}}, B_z^{\mathrm{IMF}}\right),
\qquad
\alpha = \alpha\!\left(P_{\mathrm{dyn}}, B_z^{\mathrm{IMF}}\right).
\tag{3}
$$
**Source:** Shue et al. (1998), parameterization equations for $r_0$ and $\alpha$ (given in the text following Eq. (1) and/or in their equation set).

**Important implementation policy (no guessed constants).** This document does not reproduce the numerical coefficients in the $r_0$ and $\alpha$ formulas because transcription errors are common and would silently corrupt boundary placement. The authoritative coefficients must be taken from Shue et al. (1998), JGR 103(A8):17691, and cross-checked against a trusted implementation (e.g., GEOPACK/Tsyganenko boundary routines where applicable). If the repository includes a boundary module, it should cite Shue et al. (1998) and include a verification test against published example values from that paper.

### 2.4 Converting the Shue surface to an implicit function for inside/outside tests

For field-line termination and topology classification, it is convenient to evaluate whether a point $\mathbf{r}$ lies inside the magnetopause. Define $\theta(\mathbf{r})=\arccos(x/r)$ and compute the model radius $R_{\mathrm{mp}}(\theta)$. Then define the signed “radial residual”
$$
F_{\mathrm{mp}}(\mathbf{r}) = r - R_{\mathrm{mp}}(\theta(\mathbf{r})).
\tag{4}
$$
**Source:** This is a standard implicitization of a parametric surface; the underlying surface is Shue et al. (1998), Eq. (1).

With this convention:
- $F_{\mathrm{mp}}(\mathbf{r})<0$ indicates the point is **inside** the magnetopause,
- $F_{\mathrm{mp}}(\mathbf{r})=0$ indicates the point is on the surface,
- $F_{\mathrm{mp}}(\mathbf{r})>0$ indicates the point is **outside** (in the magnetosheath/solar wind).

This inside/outside test is the primary operation used by the tracer termination logic (Section 7).

---

## 3. Magnetopause normal field $B_n$ and why it matters for open/closed topology

### 3.1 Boundary condition concept: tangency and shielding currents

In idealized magnetopause models, the magnetopause is treated as a tangential discontinuity where the normal component of the magnetic field is constrained by boundary conditions. A common idealization is that the magnetopause current system (Chapman–Ferraro shielding currents) adjusts so that the magnetospheric field is approximately tangent to the magnetopause, i.e.,
$$
B_n \equiv \mathbf{B}\cdot\hat{\mathbf{n}} \approx 0 \quad \text{on the magnetopause}.
\tag{5}
$$
**Source:** The use of magnetopause shielding currents is central to Tsyganenko (1995), who constructs fields confined within a realistic magnetopause; the boundary geometry is often taken from Shue et al. (1998). The tangency condition is the conceptual boundary condition motivating shielding (Tsyganenko, 1995, confinement within magnetopause).

In empirical Tsyganenko-class models, shielding is implemented analytically so that the modeled field is confined within the chosen magnetopause surface (Tsyganenko, 1995). However, when combining multiple field sources (IGRF + external) and when evaluating outside the nominal validity region, $B_n$ may not be exactly zero numerically.

### 3.2 Computing the surface normal for an axisymmetric surface $r=R(\theta)$

For an axisymmetric surface defined in spherical coordinates about the $x$ axis by $r=R(\theta)$ (Shue et al., 1998, Eq. (1)), one can compute a normal direction from the gradient of an implicit function. Using Eq. (4), define $F(\mathbf{r})=r-R(\theta)$. Then a (non-unit) normal is
$$
\mathbf{n}(\mathbf{r}) = \nabla_{\mathbf{r}} F(\mathbf{r}),
\tag{6}
$$
**Source:** Standard differential geometry of implicit surfaces; the surface itself is Shue et al. (1998), Eq. (1).

The unit normal is
$$
\hat{\mathbf{n}}(\mathbf{r}) = \frac{\mathbf{n}(\mathbf{r})}{\|\mathbf{n}(\mathbf{r})\|}.
\tag{7}
$$
**Source:** Standard normalization; used here to define $B_n$.

**Implementation note.** In practice, many applications avoid analytic differentiation of $\theta(\mathbf{r})$ and instead compute $\hat{\mathbf{n}}$ numerically (finite differences on $F$) at the intersection point. This is often sufficient for topology diagnostics and avoids algebraic complexity, but it must be done carefully to maintain numerical stability near $\theta\approx 0$ and $\theta\approx \pi$.

### 3.3 Why $B_n$ matters for open/closed topology

Field-line topology classification (open vs. closed) depends on whether a traced line remains within the magnetopause and connects to Earth at both ends, or whether it exits the magnetopause and connects to the solar wind. The magnetopause normal field component $B_n$ is relevant because:

1. **Separatrix sensitivity.** Near the open–closed boundary (OCB), small changes in the field direction can change whether a line intersects the magnetopause. If $B_n$ is non-negligible due to model limitations or numerical error, the computed OCB can shift (Tsyganenko, 1995, limitations of empirical confinement; Shue et al., 1998, empirical boundary variability).

2. **Reconnection interpretation.** In physical magnetopause reconnection, a nonzero normal component of the magnetic field at the boundary is associated with magnetic flux transfer across the boundary. Empirical static models do not resolve reconnection physics, but topology classification often uses boundary crossing as a proxy for “open” connectivity (Shue et al., 1998, IMF $B_z$ dependence and erosion; Tsyganenko and Sitnov, 2005, storm-time dynamics context).

3. **Numerical termination robustness.** If the tracer terminates exactly at the first sign change of $F_{\mathrm{mp}}$ (Eq. (4)), then the computed intersection point depends on step size and interpolation. A diagnostic of $B_n$ at the intersection can be used to flag cases where the field is nearly tangent (small $|B_n|$) and the crossing may be a numerical artifact, versus cases where the field is strongly outward (large $|B_n|$) and the crossing is robust.

In this repository, $B_n$ is therefore treated as a **diagnostic quantity** rather than a strict boundary condition enforced by the tracer.

---

## 4. Bow shock: Fairfield (1971) model and stand-off distance scaling

### 4.1 Physical motivation: supersonic solar wind and shock formation

The solar wind is typically super-Alfvénic and supersonic upstream of Earth, so the obstacle presented by the magnetosphere produces a bow shock. The bow shock stands upstream of the magnetopause, with a standoff distance that depends on solar wind conditions and the effective size of the magnetosphere (Fairfield, 1971, observational bow shock fits).

In this repository, the bow shock is used primarily as:
- an **outer termination boundary** for field-line tracing (to prevent integrating far into the solar wind where the empirical magnetospheric field model is not intended to apply),
- a **visualization surface** for context in 3D rendering.

### 4.2 Fairfield (1971) empirical bow shock surface

Fairfield (1971) provides an empirical bow shock model fit to spacecraft observations, typically expressed as a conic section (often a paraboloid or hyperboloid-like surface) aligned with the Sun–Earth line. We denote the bow shock surface generically as
$$
R_{\mathrm{bs}}(\theta) = R_{\mathrm{bs}}(\theta; \, R_{\mathrm{bs},0}, \text{shape parameters}),
\tag{8}
$$
**Source:** Fairfield (1971), JGR, 76, 6700–6716, bow shock model equations and fitted parameters.

**No guessed coefficients.** Fairfield (1971) contains specific numerical coefficients for the best-fit bow shock shape in the coordinate system used in that paper. This document does not reproduce those coefficients. Implementations must use Fairfield (1971) directly (equation set and parameter table) or a vetted modern re-expression that explicitly cites Fairfield’s coefficients.

### 4.3 Stand-off distance scaling with solar wind dynamic pressure

A common operational approach is to scale the bow shock standoff distance with solar wind dynamic pressure, motivated by the fact that the magnetopause standoff distance decreases with increasing $P_{\mathrm{dyn}}$ (Shue et al., 1998) and the bow shock typically tracks the obstacle size. We represent this scaling abstractly as
$$
R_{\mathrm{bs},0} = \mathcal{S}\!\left(P_{\mathrm{dyn}}\right),
\tag{9}
$$
**Source:** Fairfield (1971) discusses bow shock location variability; Shue et al. (1998) provides explicit $P_{\mathrm{dyn}}$ dependence for the magnetopause, which is often used as a driver for related boundary scaling in Tsyganenko-class visualization pipelines.

**Implementation constraint.** If the repository implements a pressure-scaled Fairfield bow shock, the scaling law $\mathcal{S}$ must be documented and validated against a cited source. If no such source is implemented, the bow shock should be treated as a fixed Fairfield (1971) surface (with coefficients from the paper) and the magnetopause should carry the primary $P_{\mathrm{dyn}}$ dependence.

### 4.4 Implicit function for bow shock inside/outside tests

Analogous to Eq. (4), define an implicit residual for the bow shock:
$$
F_{\mathrm{bs}}(\mathbf{r}) = r - R_{\mathrm{bs}}(\theta(\mathbf{r})).
\tag{10}
$$
**Source:** Standard implicitization; surface definition from Fairfield (1971).

With the same sign convention:
- $F_{\mathrm{bs}}(\mathbf{r})<0$ indicates the point is **inside** the bow shock (downstream region),
- $F_{\mathrm{bs}}(\mathbf{r})>0$ indicates the point is **outside** (upstream solar wind).

For tracing, “outside the bow shock” is typically treated as “escaped to solar wind,” and integration is terminated (Section 7).

---

## 5. Open vs. closed field line classification (boundary-based)

### 5.1 Definitions used in this repository

Because this repository uses empirical static fields, “open” and “closed” are defined operationally via field-line connectivity relative to the inner boundary (Earth) and the magnetopause/bow shock surfaces.

Let a field line be traced from a seed point $\mathbf{r}_0$ in both directions $\sigma=\pm 1$ using the field-line ODE described in `docs/theory/field_line_tracing.md`. Each direction terminates at one of several boundaries.

We define:

- **Earth-terminating end:** the trace reaches an inner radius $r \le r_{\min}$ (typically $r_{\min}=1\,R_E$ or a slightly larger “ionospheric” radius used by the tracer). This corresponds to a footpoint on Earth (or ionosphere proxy).

- **Magnetopause-terminating end:** the trace crosses the magnetopause surface, i.e., $F_{\mathrm{mp}}$ changes sign from negative to positive (Eq. (4)), and the intersection is recorded.

- **Bow-shock / outer-escape end:** the trace crosses the bow shock (Eq. (10)) or exceeds a configured outer radius $r>r_{\max}$.

Using these termination outcomes, we classify:

1. **Closed field line:** both directions terminate at Earth (two Earth footpoints).
2. **Open field line:** one direction terminates at Earth and the other terminates at the magnetopause/bow shock/outer escape.
3. **Interplanetary / disconnected (numerical):** neither direction terminates at Earth within limits; both escape. This can occur for seeds outside the magnetopause or for seeds in regions where the field model is not valid.

These definitions are consistent with common usage in magnetospheric topology studies when using static field models, with the caveat that reconnection dynamics are not modeled explicitly (Tsyganenko, 1995; Tsyganenko and Sitnov, 2005).

### 5.2 Boundary crossing detection as a root-finding problem

Suppose the tracer advances from $\mathbf{r}_k$ to $\mathbf{r}_{k+1}$ along a step in $s$. A boundary crossing of the magnetopause occurs if
$$
F_{\mathrm{mp}}(\mathbf{r}_k) < 0 \quad \text{and} \quad F_{\mathrm{mp}}(\mathbf{r}_{k+1}) > 0,
\tag{11}
$$
**Source:** Standard sign-change bracketing for implicit surfaces; $F_{\mathrm{mp}}$ defined from Shue et al. (1998), Eq. (1).

Given a bracket, one can approximate the intersection point by linear interpolation in $s$ (or in Cartesian coordinates) as
$$
\mathbf{r}_\ast \approx \mathbf{r}_k + \lambda(\mathbf{r}_{k+1}-\mathbf{r}_k),
\qquad
\lambda = \frac{-F_{\mathrm{mp}}(\mathbf{r}_k)}{F_{\mathrm{mp}}(\mathbf{r}_{k+1})-F_{\mathrm{mp}}(\mathbf{r}_k)}.
\tag{12}
$$
**Source:** Standard secant/linear interpolation for root bracketing; boundary function from Shue et al. (1998).

The same logic applies to the bow shock using $F_{\mathrm{bs}}$ (Fairfield, 1971).

**Numerical limitation.** Linear interpolation assumes $F$ varies approximately linearly over the step. For large steps or highly curved surfaces, this can introduce intersection error. Adaptive step size (as in RK45) reduces this error (Dormand and Prince, 1980; see `docs/theory/field_line_tracing.md`), but boundary-aware step refinement may still be needed for high-precision footpoint mapping.

### 5.3 Practical topology caveats under southward IMF

Under strongly southward IMF ($B_z^{\mathrm{IMF}}<0$), Shue et al. (1998) predicts magnetopause erosion (smaller $r_0$) and altered flaring ($\alpha$). In such conditions, the open flux region expands and the OCB moves equatorward. In an empirical static model, this manifests as more field lines crossing the magnetopause for the same seed distribution (Shue et al., 1998, IMF dependence; Tsyganenko and Sitnov, 2005, storm-time dynamics context).

However, because the field model is not time-dependent and does not include explicit reconnection physics, “open” here should be interpreted as “connects to the boundary surface under the chosen static parameter set,” not as a statement about instantaneous reconnection rate.

---

## 6. Implementation notes: how boundaries are used in the tracer

### 6.1 Boundary evaluation pipeline (conceptual)

At each integration step for each active field line, the tracer evaluates:
1. The magnetic field $\mathbf{B}(\mathbf{r})$ (IGRF + external model).
2. The next position $\mathbf{r}_{k+1}$ using the RK method (see `docs/theory/field_line_tracing.md`).
3. Termination predicates based on:
   - inner radius $r\le r_{\min}$,
   - magnetopause crossing via $F_{\mathrm{mp}}$ (Eq. (4)),
   - bow shock crossing via $F_{\mathrm{bs}}$ (Eq. (10)),
   - maximum steps or maximum arc length.

This logic is designed to be GPU-friendly: boundary functions $F_{\mathrm{mp}}$ and $F_{\mathrm{bs}}$ are scalar computations per point and can be evaluated in parallel.

### 6.2 Termination ordering and ambiguity resolution

Because multiple termination conditions can be satisfied in a single step (e.g., a large step could cross both magnetopause and bow shock), the tracer should apply a consistent ordering. A typical ordering is:

1. **Earth hit** ($r\le r_{\min}$): terminate and record footpoint.
2. **Magnetopause crossing**: terminate and record magnetopause intersection.
3. **Bow shock crossing / outer escape**: terminate and record escape.

This ordering reflects the physical nesting (Earth inside magnetopause inside bow shock) under typical conditions (Shue et al., 1998; Fairfield, 1971). If the seed is outside the magnetopause initially, the tracer may immediately classify as “escaped/open” depending on the use case.

### 6.3 Boundary parameter updates in time-dependent driving

In real-time operation, upstream parameters $(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ vary with time. The boundary parameters $(r_0,\alpha)$ should be updated consistently with the field model parameters used for $\mathbf{B}(\mathbf{r})$ at that time (Shue et al., 1998; Tsyganenko, 1995). If the simulation streams time series, boundary updates should be synchronized with the solar wind parameter timestamp to avoid inconsistent topology classification.

### 6.4 Limitations and validity domain

1. **Empirical fit domain.** Shue et al. (1998) is an empirical fit to observed magnetopause crossings; its accuracy degrades outside the parameter range of the dataset used in the fit (Shue et al., 1998, data and method sections). Users should consult Shue et al. (1998) for the valid ranges of $P_{\mathrm{dyn}}$ and $B_z^{\mathrm{IMF}}$.

2. **Axisymmetry.** The Shue surface is axisymmetric and does not include explicit dawn–dusk asymmetry (e.g., IMF $B_y$ effects). For studies requiring asymmetry, more complex boundary models are needed; this repository currently documents only Shue et al. (1998).

3. **Bow shock variability.** Fairfield (1971) provides an average bow shock shape; real bow shock location depends on Mach number, IMF orientation, and other parameters not captured by a single static surface (Fairfield, 1971). Therefore, bow shock termination should be interpreted as a numerical “outer boundary” rather than a precise physical shock crossing.

4. **Model-field consistency.** Tsyganenko models include shielding currents designed to confine the field within a magnetopause (Tsyganenko, 1995), but when combined with IGRF and when evaluated near or outside the boundary, small inconsistencies can occur. Diagnostics such as $B_n$ (Eq. (5)) can help identify such cases.

---

## 7. Validation

### 7.1 Reproducibility checks for the Shue magnetopause

To validate a Shue et al. (1998) implementation, perform the following checks against the original paper:

1. **Subsolar check.** Verify that $R_{\mathrm{mp}}(0)=r_0$ exactly from Eq. (2) (Shue et al., 1998, Eq. (1)).
2. **Monotonicity check.** For fixed $(r_0,\alpha)$, verify that $R_{\mathrm{mp}}(\theta)$ increases with $\theta$ on $[0,\theta_{\max}]$ for typical $\alpha>0$ (Shue et al., 1998, qualitative shape).
3. **Parameterization spot checks.** Choose 3–5 $(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ pairs within the paper’s stated validity range and compute $(r_0,\alpha)$ using the paper’s parameterization equations. Compare to values computed by a trusted reference implementation or by hand from the paper. (Shue et al., 1998, parameterization equations and any example cases.)

**Repository policy note.** This document does not include numeric spot-check values because they must be taken directly from Shue et al. (1998) to avoid fabrication. A verification report in `docs/verification/` should include those spot checks with explicit citations to the paper’s equation numbers and any tables.

### 7.2 Reproducibility checks for the Fairfield bow shock

To validate a Fairfield (1971) bow shock implementation:

1. Implement the bow shock equation set exactly as given in Fairfield (1971) and verify that the plotted surface matches the paper’s figures (Fairfield, 1971, figures and parameter table).
2. If a pressure scaling is applied, document the scaling law and validate it against a cited source; otherwise, keep the Fairfield surface fixed and treat it as an average boundary (Fairfield, 1971).

### 7.3 Topology classification sanity checks

Using a fixed parameter set (e.g., moderate $P_{\mathrm{dyn}}$ and weakly northward IMF), seed field lines on the dayside and nightside and verify:

- Seeds well inside the magnetosphere produce predominantly closed lines (both ends hit Earth).
- Seeds in the lobes/tail at high $|z|$ and large negative $x$ produce open/escaping lines.
- Seeds outside the magnetopause immediately classify as escaped/open.

These are qualitative checks; quantitative validation requires comparison to published topology maps or to a trusted reference code using the same field model and boundary definitions (Tsyganenko, 1995; Shue et al., 1998).

---

## 8. Bibliography

- Fairfield, D. H. (1971). *Average and unusual locations of the Earth's magnetopause and bow shock.* Journal of Geophysical Research, **76**, 6700–6716. (Bow shock and boundary fits; see Fairfield (1971) equation set and parameter table.)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, **40**(5), 711–717. (Coordinate transform conventions used for GSM.)
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, **2**, 184–196. (Definition of GSM and dipole tilt geometry.)
- Shue, J.-H., Chao, J. K., Fu, H. C., Russell, C. T., Song, P., Khurana, K. K., & Singer, H. J. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, **103**(A8), 17691–17700. (Magnetopause surface $R_{\mathrm{mp}}(\theta)$ and parameterization of $r_0$ and $\alpha$; see Shue et al. (1998), Eq. (1) and subsequent parameterization equations.)
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, **100**(A4), 5599–5612. (Shielding currents and confinement concept motivating $B_n\approx 0$.)
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, **110**, A03208. (Context for storm-time topology changes and empirical model limitations.)
