# Tsyganenko T96 External Magnetic Field Model (Theory White Paper)

**Scope.** This document provides a research-grade, implementation-oriented theory description of the **Tsyganenko (1995)** “T96” empirical external magnetic field model, intended for GPU-accelerated evaluation in **GSM** coordinates. The emphasis is on (i) the modular decomposition into current systems, (ii) the mathematical structure of each module, (iii) the solar-wind/geomagnetic parameterization, and (iv) the magnetopause boundary specification via **Shue et al. (1998)**.

**Repository context.** This theory document supports the external-field evaluator in `src/tsyganenko/` and is used by the field-line tracer described in [Field Line Tracing](./field_line_tracing.md). High-level system context is in [`project_spec.md`](../../project_spec.md). Internal-field theory is in [IGRF Theory](./igrf.md). A corresponding verification report is expected at [Verification](../verification/t96_verification.md) (forthcoming).

**Hard constraint (coefficients).** Numerical coefficients and basis-function constants used in T96 are **not reproduced here** to avoid transcription errors. They must be taken from the authoritative Fortran distribution and/or GEOPACK sources:
- Tsyganenko modeling page (Fortran sources): https://geo.phys.spbu.ru/~tsyganenko/modeling.html

Where the original papers provide explicit formulae but not all coefficients, this document states **where** the coefficients are defined (paper table / Fortran parameter block) rather than guessing values.

**Assumptions (explicit).**
1. The implementation follows the canonical T96 Fortran routines distributed by Tsyganenko (see link above), including the same basis fields, shielding procedure, and parameter scalings (Tsyganenko, 1995; Tsyganenko, 2002).
2. The magnetopause boundary used for visualization and for “inside/outside” logic is the Shue et al. (1998) surface; T96 itself uses a “realistic magnetopause” confinement concept and is commonly paired with Shue et al. (1998) in modern pipelines (Shue et al., 1998; Tsyganenko, 2002).
3. All vectors are evaluated in **GSM** (Russell, 1971; Hapgood, 1992). Distances are in $R_E$, magnetic field in nT, dynamic pressure in nPa, and angles in radians internally.
4. This white paper focuses on the **mathematical structure** of T96. For exact numeric constants, basis-function definitions, and coefficient arrays, the authoritative reference is the Fortran source distribution (Tsyganenko modeling page) and the original papers (Tsyganenko, 1995; Tsyganenko, 2002).

---

## 1. Notation

### 1.1 Notation table (symbols defined before use)

All vectors are in GSM unless explicitly stated. Distances are in $R_E$, magnetic field in nT, dynamic pressure in nPa, and angles in radians.

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position vector in GSM Cartesian coordinates |
| $r$ | $R_E$ | Radial distance, $r=\|\mathbf{r}\|$ |
| $\theta$ | rad | Solar zenith angle from +$x$ axis, $\theta=\arccos(x/r)$ (used for magnetopause) |
| $\phi$ | rad | Azimuth about +$x$ axis in the $y$–$z$ plane; convention must match implementation |
| $\psi$ | rad | Geodipole tilt angle in GSM (Russell, 1971; Hapgood, 1992) |
| $\mathbf{B}$ | nT | Total magnetic field used by the simulation |
| $\mathbf{B}_{\mathrm{int}}$ | nT | Internal field (IGRF or dipole), see [IGRF Theory](./igrf.md) |
| $\mathbf{B}_{\mathrm{ext}}$ | nT | External field (magnetospheric currents) |
| $\mathbf{B}_{\mathrm{T96}}$ | nT | External field predicted by T96 (Tsyganenko, 1995) |
| $\mathbf{B}_{\mathrm{RC}}$ | nT | Ring current contribution (symmetric + partial) |
| $\mathbf{B}_{\mathrm{TAIL}}$ | nT | Cross-tail current sheet contribution |
| $\mathbf{B}_{\mathrm{FAC}}$ | nT | Region 1 field-aligned current (Birkeland) contribution |
| $\mathbf{B}_{\mathrm{IMF}}$ | nT | Interconnection / IMF penetration contribution |
| $\mathbf{B}_{\mathrm{CF}}$ | nT | Chapman–Ferraro / magnetopause shielding contribution |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure (input) |
| $B_y^{\mathrm{IMF}}, B_z^{\mathrm{IMF}}$ | nT | IMF components in GSM (input) |
| $\mathrm{Dst}$ | nT | Dst index (input; proxy for ring current intensity) |
| $\mathbf{p}$ | – | Input parameter vector $\mathbf{p}=(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi)$ |
| $a_k(\mathbf{p})$ | – | Scalar amplitude of basis field $k$ (depends on inputs) |
| $\mathbf{f}_k(\mathbf{r};\psi)$ | nT | Spatial basis field $k$ evaluated at $\mathbf{r}$ with tilt $\psi$ |
| $K$ | – | Number of basis fields in the model superposition |
| $S$ | – | Magnetopause surface (boundary) |
| $F(\mathbf{r})$ | – | Implicit magnetopause function with $S=\{\mathbf{r}:F(\mathbf{r})=0\}$ |
| $\hat{\mathbf{n}}$ | – | Outward unit normal to $S$ |
| $\mathbf{B}_\perp$ | nT | Normal component at $S$: $\mathbf{B}_\perp=(\mathbf{B}\cdot\hat{\mathbf{n}})\hat{\mathbf{n}}$ |
| $\mathbf{B}_\parallel$ | nT | Tangential component at $S$: $\mathbf{B}_\parallel=\mathbf{B}-\mathbf{B}_\perp$ |
| $r_0$ | $R_E$ | Subsolar magnetopause standoff distance (Shue et al., 1998) |
| $\alpha$ | – | Magnetopause flaring parameter (Shue et al., 1998) |
| $R_{\mathrm{mp}}(\theta)$ | $R_E$ | Magnetopause radius as a function of $\theta$ (Shue et al., 1998) |

### 1.2 Coordinate-frame policy (GSM primary)

GSM is defined such that $\hat{\mathbf{x}}$ points from Earth to Sun, $\hat{\mathbf{z}}$ lies in the plane containing the dipole axis and $\hat{\mathbf{x}}$ and points northward, and $\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}$ completes the right-handed triad (Russell, 1971; Hapgood, 1992). T96 is formulated and distributed for GSM evaluation (Tsyganenko, 1995; Tsyganenko, 2002).

---

## 2. Introduction: Why empirical models, and what T96 captures

### 2.1 Motivation: empirical parameterizations for fast, robust field evaluation

The magnetospheric magnetic field is produced by a coupled system of currents driven by solar wind forcing and internal plasma dynamics. First-principles global MHD models can reproduce many features but are computationally expensive and sensitive to boundary conditions and closure assumptions (contextual discussion in Tsyganenko, 2002). Empirical models instead fit parametric representations of current systems to large spacecraft magnetometer datasets, yielding fast evaluation suitable for:
- real-time visualization and monitoring,
- large ensembles of field-line traces (see [Field Line Tracing](./field_line_tracing.md)),
- inverse problems and data assimilation pipelines where repeated evaluation is required.

T96 (Tsyganenko, 1995) is a key “second-generation” Tsyganenko model that explicitly incorporates:
- solar wind dynamic pressure dependence (magnetopause compression/expansion),
- IMF $B_y$ and $B_z$ dependence (asymmetries and coupling),
- geomagnetic activity dependence via Dst (ring current strength),
- dipole tilt dependence (seasonal/diurnal warping).

### 2.2 Decomposition of the total field used in this repository

The simulation uses a superposition of internal and external fields:
$$
\mathbf{B}(\mathbf{r})=\mathbf{B}_{\mathrm{int}}(\mathbf{r})+\mathbf{B}_{\mathrm{T96}}(\mathbf{r};P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi).
\tag{1}
$$
**Source:** Tsyganenko (1995), model concept of external field confined by magnetopause; Tsyganenko (2002), model-family context and usage; Alken et al. (2021), internal field definition.

In Eq. (1), $\mathbf{B}_{\mathrm{int}}$ is typically IGRF-13 (Alken et al., 2021; see [IGRF Theory](./igrf.md)), and $\mathbf{B}_{\mathrm{T96}}$ is the sum of external current-system modules described below (Tsyganenko, 1995).

---

## 3. Current systems in T96 (physical modules)

T96 decomposes the external field into contributions associated with distinct current systems. In conceptual form:
$$
\mathbf{B}_{\mathrm{T96}}(\mathbf{r})=
\mathbf{B}_{\mathrm{RC}}(\mathbf{r})+
\mathbf{B}_{\mathrm{TAIL}}(\mathbf{r})+
\mathbf{B}_{\mathrm{FAC}}(\mathbf{r})+
\mathbf{B}_{\mathrm{IMF}}(\mathbf{r})+
\mathbf{B}_{\mathrm{CF}}(\mathbf{r}).
\tag{2}
$$
**Source:** Tsyganenko (1995), model decomposition into current systems and shielding; Tsyganenko (2002), summary of Tsyganenko model components.

> **Implementation note (shielding vs additive CF).** In the T96 Fortran distribution, “shielding” is often implemented by constructing *shielded versions* of each source field (or by adding dedicated shielding fields) so that boundary conditions at the magnetopause are satisfied (Tsyganenko, 1995). Equation (2) is therefore a conceptual decomposition; the code-level decomposition may be “unshielded source + shielding correction” per module. The authoritative structure is the Fortran source (Tsyganenko modeling page).

Below we summarize the physical meaning of each module and then provide the mathematical formulation used in T96.

### 3.1 Ring current (RC): symmetric + partial

The ring current is a westward current carried by trapped particles in the inner magnetosphere, producing a global depression of the surface field quantified by Dst. T96 includes both a symmetric component and an asymmetric (partial) component (Tsyganenko, 1995). The RC module is parameterized primarily by $\mathrm{Dst}$, with additional dependence on $P_{\mathrm{dyn}}$ and $\psi$ through scaling and geometry (Tsyganenko, 1995; Tsyganenko, 2002).

### 3.2 Cross-tail current sheet (TAIL)

The cross-tail current flows dawn-to-dusk in the plasma sheet and produces the stretched tail field. T96 includes a finite-thickness current sheet and incorporates warping with dipole tilt (Tsyganenko, 1995). The conceptual basis for a warped tail current sheet appears in earlier work (Tsyganenko, 1989), while T96 provides a pressure- and activity-dependent parameterization (Tsyganenko, 1995).

### 3.3 Magnetopause Chapman–Ferraro currents (CF) and shielding

Chapman–Ferraro currents flow on the magnetopause and shield the internal and magnetospheric currents so that the net field satisfies boundary conditions at the magnetopause. T96 is explicitly “confined within a realistic magnetopause” (Tsyganenko, 1995), meaning the model includes a shielding procedure to enforce appropriate boundary behavior. In practice, this is implemented via additional basis fields whose coefficients are chosen to cancel the normal component of the field at the boundary (Tsyganenko, 1995; see Fortran source for the exact basis and coefficient computation).

### 3.4 Region 1 field-aligned currents (FAC)

Region 1 Birkeland currents connect the magnetopause to the ionosphere and produce large-scale perturbations, especially on the dayside and in the auroral zone. T96 includes a Region 1 FAC system with IMF dependence (Tsyganenko, 1995). Later models (e.g., Tsyganenko, 2002; Tsyganenko & Sitnov, 2005) refine FAC representations, but T96 includes a baseline parameterization.

### 3.5 Interconnection field / IMF penetration

The interconnection field represents the penetration of IMF-related fields into the magnetosphere due to reconnection and coupling. In T96, this contribution depends on IMF $B_y^{\mathrm{IMF}}$ and $B_z^{\mathrm{IMF}}$ and is also subject to shielding (Tsyganenko, 1995; Tsyganenko, 2002). The exact functional form and coefficients are defined in the Fortran source.

---

## 4. Mathematical formulation: basis-field superposition and shielding

### 4.1 Basis-field representation of the external field

T96 is constructed as a linear combination of pre-defined spatial basis fields (“unit-amplitude” fields) multiplied by amplitudes that depend on solar wind and geomagnetic inputs. In abstract form:
$$
\mathbf{B}_{\mathrm{T96}}(\mathbf{r};\mathbf{p})
=
\sum_{k=1}^{K} a_k(\mathbf{p})\,\mathbf{f}_k(\mathbf{r};\psi),
\tag{3}
$$
where:
- $\mathbf{p}=(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi)$ is the input parameter vector,
- $a_k(\mathbf{p})$ are scalar amplitudes,
- $\mathbf{f}_k(\mathbf{r};\psi)$ are basis fields that encode the geometry and tilt dependence,
- $K$ is the number of basis fields used in the model.

**Source:** Tsyganenko (1995), linear superposition of modules with parameter-dependent amplitudes; Tsyganenko (2002), general structure of Tsyganenko models. The explicit list of basis fields and their coefficients is in the T96 Fortran source (Tsyganenko modeling page).

Equation (3) is the key to GPU acceleration: for a batch of positions $\{\mathbf{r}_i\}$, one evaluates each $\mathbf{f}_k(\mathbf{r}_i;\psi)$ and then forms a weighted sum with $a_k(\mathbf{p})$.

### 4.2 Magnetopause boundary condition and shielding concept

Let the magnetopause be a surface $S$ defined by $F(\mathbf{r})=0$ with outward unit normal $\hat{\mathbf{n}}=\nabla F/\|\nabla F\|$. A common confinement condition is that the total field has no normal component at the boundary (perfect tangential field):
$$
\mathbf{B}(\mathbf{r})\cdot \hat{\mathbf{n}}(\mathbf{r}) = 0,\qquad \mathbf{r}\in S.
\tag{4}
$$
**Source:** Tsyganenko (1995), confinement within a magnetopause via shielding fields; Tsyganenko (2002), discussion of shielding in Tsyganenko models.

T96 enforces Eq. (4) approximately by adding shielding fields to each source contribution. In a generic linear setting, write an “unshielded” source field $\mathbf{B}^{(0)}$ and a shielding correction $\mathbf{B}^{(\mathrm{sh})}$:
$$
\mathbf{B}^{(\mathrm{shielded})}(\mathbf{r})=\mathbf{B}^{(0)}(\mathbf{r})+\mathbf{B}^{(\mathrm{sh})}(\mathbf{r}),
\tag{5}
$$
**Source:** Tsyganenko (1995), shielding-field construction; Tsyganenko (2002), model structure.

and choose $\mathbf{B}^{(\mathrm{sh})}$ so that the boundary condition is satisfied:
$$
\left[\mathbf{B}^{(0)}(\mathbf{r})+\mathbf{B}^{(\mathrm{sh})}(\mathbf{r})\right]\cdot \hat{\mathbf{n}}(\mathbf{r})\approx 0,\qquad \mathbf{r}\in S.
\tag{6}
$$
**Source:** Tsyganenko (1995), shielding procedure; Tsyganenko (2002), shielding discussion.

> **Nontrivial detail (basis choice).** The functional form of $\mathbf{B}^{(\mathrm{sh})}$ is not arbitrary: T96 uses a specific set of shielding basis fields and a specific fitting/constraint procedure. Those basis fields and their coefficients are defined in the Fortran source distribution and in Tsyganenko (1995) (see the paper’s model description and the code’s parameter blocks). This document does not reproduce those coefficients.

### 4.3 Module-level decomposition consistent with shielding

A practical way to express the T96 field consistent with the Fortran structure is:
$$
\mathbf{B}_{\mathrm{T96}}(\mathbf{r};\mathbf{p})
=
\sum_{m\in\{\mathrm{RC},\mathrm{TAIL},\mathrm{FAC},\mathrm{IMF}\}}
\left[
\mathbf{B}^{(0)}_{m}(\mathbf{r};\mathbf{p})
+
\mathbf{B}^{(\mathrm{sh})}_{m}(\mathbf{r};\mathbf{p})
\right],
\tag{7}
$$
**Source:** Tsyganenko (1995), module-wise shielding; Tsyganenko (2002), overview of Tsyganenko model composition.

Equation (7) emphasizes that “Chapman–Ferraro” effects are not necessarily a single additive term $\mathbf{B}_{\mathrm{CF}}$; rather, shielding is distributed across modules. The conceptual decomposition in Eq. (2) remains useful for physical interpretation.

---

## 5. Mathematical formulation of each current system module (T96)

This section describes the mathematical *structure* of each module as used in T96. Because the exact basis functions and coefficients are extensive and are most reliably obtained from the Fortran distribution, we present the formulation at the level of (i) basis-field superposition, (ii) parameter-dependent amplitudes, and (iii) coordinate/tilt scalings. Where the original papers provide explicit equations, we cite them; where the paper defers to code-level constants, we cite the Fortran source location.

### 5.1 Ring current module: symmetric + partial components

T96 represents the ring current field as a superposition of a symmetric ring current and an asymmetric (partial) ring current, each with its own shielding correction. In the basis-field language:
$$
\mathbf{B}_{\mathrm{RC}}(\mathbf{r};\mathbf{p})
=
a_{\mathrm{SRC}}(\mathbf{p})\,\mathbf{f}_{\mathrm{SRC}}(\mathbf{r};\psi)
+
a_{\mathrm{PRC}}(\mathbf{p})\,\mathbf{f}_{\mathrm{PRC}}(\mathbf{r};\psi),
\tag{8}
$$
**Source:** Tsyganenko (1995), ring current decomposition (symmetric + partial) and parameterization; Tsyganenko (2002), summary of ring current modules in Tsyganenko models. Exact basis definitions and constants: T96 Fortran source (Tsyganenko modeling page).

The amplitudes $a_{\mathrm{SRC}}$ and $a_{\mathrm{PRC}}$ are functions of geomagnetic activity and solar wind conditions. In T96, Dst is the primary proxy for ring current intensity, so the amplitude functions are of the general form:
$$
a_{\mathrm{SRC}}(\mathbf{p}) = \mathcal{A}_{\mathrm{SRC}}(\mathrm{Dst},P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}}),
\qquad
a_{\mathrm{PRC}}(\mathbf{p}) = \mathcal{A}_{\mathrm{PRC}}(\mathrm{Dst},P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}}),
\tag{9}
$$
**Source:** Tsyganenko (1995), dependence of ring current terms on Dst and solar wind; Tsyganenko (2002), parameterization overview. Exact functional forms and coefficients: T96 Fortran source (Tsyganenko modeling page).

> **Implementation note (do not guess coefficients).** The explicit formulas for $\mathcal{A}_{\mathrm{SRC}}$ and $\mathcal{A}_{\mathrm{PRC}}$ (including any offsets, saturations, and pressure scalings) must be taken from the Fortran routine implementing T96 (often distributed as `T96_01` or similar) and/or the parameter tables in Tsyganenko (1995). This document does not reproduce numeric constants.

### 5.2 Cross-tail current sheet module

The tail current module in T96 is designed to reproduce the stretched nightside field and its dependence on dipole tilt and activity. In basis form:
$$
\mathbf{B}_{\mathrm{TAIL}}(\mathbf{r};\mathbf{p})
=
a_{\mathrm{TAIL}}(\mathbf{p})\,\mathbf{f}_{\mathrm{TAIL}}(\mathbf{r};\psi)
+
\sum_{j} a_{\mathrm{TAIL},j}(\mathbf{p})\,\mathbf{f}_{\mathrm{TAIL},j}^{(\mathrm{sh})}(\mathbf{r};\psi),
\tag{10}
$$
**Source:** Tsyganenko (1995), tail current with shielding; Tsyganenko (1989), warped tail current sheet concept; Tsyganenko (2002), tail module overview. Exact basis definitions and constants: T96 Fortran source (Tsyganenko modeling page).

The tail current sheet is “warped” with dipole tilt. A generic way to express warping is to introduce a transformed coordinate $z^\prime$ that measures distance from the current sheet midplane:
$$
z^\prime = z - z_{\mathrm{cs}}(x,y;\psi),
\tag{11}
$$
**Source:** Tsyganenko (1989), warped current sheet formulation (concept and functional dependence); Tsyganenko (1995), inclusion of tilt-dependent warping in T96. Exact $z_{\mathrm{cs}}$ form and coefficients: T96 Fortran source (Tsyganenko modeling page).

In Eq. (11), $z_{\mathrm{cs}}(x,y;\psi)$ is the current sheet displacement (warp) as a function of position and tilt. The tail basis field $\mathbf{f}_{\mathrm{TAIL}}$ is then constructed from analytic expressions for the magnetic field of a finite-thickness current sheet expressed in terms of $z^\prime$ and other scale parameters (Tsyganenko, 1995; Tsyganenko, 1989). The explicit analytic expressions and scale lengths are given in the T96 paper and code; this document does not reproduce them.

### 5.3 Magnetopause Chapman–Ferraro currents and shielding fields

In T96, magnetopause confinement is achieved by shielding each source field so that the normal component at the magnetopause is (approximately) canceled (Tsyganenko, 1995). In the basis-field language, for each module $m$:
$$
\mathbf{B}_{m}^{(\mathrm{shielded})}(\mathbf{r};\mathbf{p})
=
\mathbf{B}_{m}^{(0)}(\mathbf{r};\mathbf{p})
+
\sum_{j=1}^{J_m} c_{m,j}(\mathbf{p})\,\mathbf{g}_{m,j}(\mathbf{r}),
\tag{12}
$$
**Source:** Tsyganenko (1995), shielding fields as linear combinations of auxiliary basis functions; Tsyganenko (2002), shielding overview. Exact $\mathbf{g}_{m,j}$ and $c_{m,j}$: T96 Fortran source (Tsyganenko modeling page).

The coefficients $c_{m,j}(\mathbf{p})$ are chosen so that Eq. (6) holds in a least-squares or collocation sense on the magnetopause surface (Tsyganenko, 1995). In abstract linear-algebra form, if one enforces the boundary condition at a set of $N$ surface points $\{\mathbf{r}_i\}_{i=1}^N\subset S$, then:
$$
\left(\mathbf{B}_{m}^{(0)}(\mathbf{r}_i;\mathbf{p})+\sum_{j=1}^{J_m} c_{m,j}(\mathbf{p})\,\mathbf{g}_{m,j}(\mathbf{r}_i)\right)\cdot \hat{\mathbf{n}}(\mathbf{r}_i)\approx 0,\qquad i=1,\dots,N.
\tag{13}
$$
**Source:** Tsyganenko (1995), shielding coefficient determination by enforcing boundary conditions; Tsyganenko (2002), discussion of confinement.

Equation (13) yields a linear system for $\{c_{m,j}\}$ at fixed $\mathbf{p}$. In practice, T96 uses a pre-derived analytic or semi-analytic procedure embedded in the Fortran code rather than solving a large system at runtime; the exact method is part of the model definition (Tsyganenko, 1995; Fortran source).

### 5.4 Region 1 field-aligned current (FAC) module

T96 includes a Region 1 FAC system parameterized by solar wind and IMF conditions (Tsyganenko, 1995). In basis form:
$$
\mathbf{B}_{\mathrm{FAC}}(\mathbf{r};\mathbf{p})
=
a_{\mathrm{FAC}}(\mathbf{p})\,\mathbf{f}_{\mathrm{FAC}}(\mathbf{r};\psi)
+
\sum_{j} a_{\mathrm{FAC},j}(\mathbf{p})\,\mathbf{f}_{\mathrm{FAC},j}^{(\mathrm{sh})}(\mathbf{r};\psi).
\tag{14}
$$
**Source:** Tsyganenko (1995), inclusion of Region 1 FAC and shielding; Tsyganenko (2002), FAC module overview. Exact basis definitions and constants: T96 Fortran source (Tsyganenko modeling page).

The amplitude $a_{\mathrm{FAC}}(\mathbf{p})$ depends on IMF and solar wind driving. In T96, IMF $B_y^{\mathrm{IMF}}$ and $B_z^{\mathrm{IMF}}$ are explicit inputs, so the amplitude is of the general form:
$$
a_{\mathrm{FAC}}(\mathbf{p})=\mathcal{A}_{\mathrm{FAC}}(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst}),
\tag{15}
$$
**Source:** Tsyganenko (1995), FAC dependence on IMF and activity; Tsyganenko (2002), parameterization overview. Exact functional form and coefficients: T96 Fortran source (Tsyganenko modeling page).

### 5.5 Interconnection field / IMF penetration module

T96 includes an “interconnection” field representing IMF penetration into the magnetosphere (Tsyganenko, 1995). In basis form:
$$
\mathbf{B}_{\mathrm{IMF}}(\mathbf{r};\mathbf{p})
=
a_{y}(\mathbf{p})\,\mathbf{f}_{y}(\mathbf{r};\psi)
+
a_{z}(\mathbf{p})\,\mathbf{f}_{z}(\mathbf{r};\psi),
\tag{16}
$$
**Source:** Tsyganenko (1995), IMF-related penetration/interconnection field; Tsyganenko (2002), IMF penetration discussion. Exact basis definitions and constants: T96 Fortran source (Tsyganenko modeling page).

The amplitudes $a_y$ and $a_z$ are functions of IMF components and may include nonlinear dependence and/or saturation:
$$
a_y(\mathbf{p})=\mathcal{A}_y(B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},P_{\mathrm{dyn}}),
\qquad
a_z(\mathbf{p})=\mathcal{A}_z(B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},P_{\mathrm{dyn}}).
\tag{17}
$$
**Source:** Tsyganenko (1995), IMF dependence; Tsyganenko (2002), overview. Exact functional forms and coefficients: T96 Fortran source (Tsyganenko modeling page).

> **Physical interpretation.** The basis fields $\mathbf{f}_y$ and $\mathbf{f}_z$ represent the magnetospheric response to IMF $B_y$ and $B_z$ forcing, respectively, after shielding by magnetopause currents (Tsyganenko, 1995; Tsyganenko, 2002). In practice, these fields introduce dawn–dusk asymmetry ($B_y$) and north–south topology changes ($B_z$) that are essential for cusp and tail-lobe structure.

---

## 6. Parameterization by solar wind and geomagnetic indices

T96 uses a small set of driving parameters: solar wind dynamic pressure $P_{\mathrm{dyn}}$, IMF components $B_y^{\mathrm{IMF}}$ and $B_z^{\mathrm{IMF}}$ (in GSM), and Dst as a proxy for ring current intensity (Tsyganenko, 1995). Dipole tilt $\psi$ is computed from time and Earth orientation (Russell, 1971; Hapgood, 1992) and enters the geometry of several basis fields (Tsyganenko, 1995; Tsyganenko, 2002).

### 6.1 Input vector and amplitude mapping

Define the input vector:
$$
\mathbf{p}=(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi).
\tag{18}
$$
**Source:** Tsyganenko (1995), list of driving parameters; Tsyganenko (2002), model input conventions.

The model maps $\mathbf{p}$ to a set of amplitudes $\{a_k\}$:
$$
\mathbf{a}(\mathbf{p})=\left(a_1(\mathbf{p}),\dots,a_K(\mathbf{p})\right),
\tag{19}
$$
**Source:** Tsyganenko (1995), parameter-dependent amplitudes; Tsyganenko (2002), model structure.

and then evaluates the field via Eq. (3). In code, this separation is typically implemented as:
1. compute amplitudes from inputs,
2. evaluate basis fields at positions,
3. sum weighted contributions.

This separation is also advantageous for GPU evaluation because amplitudes are scalars (or small vectors) while basis fields are evaluated over large arrays of positions.

### 6.2 Dynamic pressure scaling and magnetopause compression

Solar wind dynamic pressure controls the size of the magnetosphere and the strength of magnetopause currents. In T96, $P_{\mathrm{dyn}}$ enters both:
- the magnetopause boundary (via $r_0$ and $\alpha$ in Shue et al., 1998; see Section 7),
- amplitude scalings and/or spatial scale lengths of basis fields (Tsyganenko, 1995).

A generic pressure scaling used in magnetospheric modeling is a power-law dependence of a length scale $L$ on $P_{\mathrm{dyn}}$:
$$
L(P_{\mathrm{dyn}})=L_0\left(\frac{P_{\mathrm{dyn}}}{P_0}\right)^{-\gamma},
\tag{20}
$$
**Source:** Shue et al. (1998), pressure dependence of magnetopause standoff distance; Tsyganenko (1995), pressure dependence in confinement and scaling. (Do not assume $\gamma$ or $P_0$ numerically here; use Shue et al. (1998) and the T96 Fortran source.)

Equation (20) is presented here as a structural motif: T96 and Shue et al. (1998) both encode the physical fact that increased $P_{\mathrm{dyn}}$ compresses the magnetosphere (smaller length scales, stronger shielding). The exact exponents and reference values are model-specific and must be taken from the cited sources.

### 6.3 IMF dependence: $B_y$ and $B_z$ coupling

IMF $B_y^{\mathrm{IMF}}$ introduces a dawn–dusk asymmetry in the magnetosphere, while IMF $B_z^{\mathrm{IMF}}$ controls dayside reconnection and tail loading/unloading. T96 includes explicit dependence on both components (Tsyganenko, 1995). In the amplitude mapping, this appears as:
- $B_y^{\mathrm{IMF}}$ controlling the interconnection field and FAC asymmetries,
- $B_z^{\mathrm{IMF}}$ controlling the interconnection field strength and possibly tail/FAC amplitudes.

A common structural feature in empirical models is a piecewise or saturating dependence on $B_z^{\mathrm{IMF}}$ to represent nonlinear coupling (Tsyganenko, 1995; Tsyganenko, 2002). Because the exact functional form is part of the T96 definition, it must be taken from the Fortran source and/or the explicit equations in Tsyganenko (1995).

### 6.4 Dst dependence: ring current intensity proxy

Dst is used as a proxy for the strength of the ring current and associated global depression of the field. In T96, Dst enters primarily through the ring current amplitudes (Tsyganenko, 1995). In abstract form:
$$
a_{\mathrm{SRC}}(\mathbf{p})\approx \mathcal{A}_{\mathrm{SRC}}(\mathrm{Dst})\quad\text{and}\quad
a_{\mathrm{PRC}}(\mathbf{p})\approx \mathcal{A}_{\mathrm{PRC}}(\mathrm{Dst}),
\tag{21}
$$
**Source:** Tsyganenko (1995), Dst-driven ring current parameterization; Tsyganenko (2002), ring current usage.

Equation (21) is intentionally approximate: T96 may include additional dependence on $P_{\mathrm{dyn}}$ and IMF in these amplitudes. The exact mapping is defined in the Fortran source.

---

## 7. Shue et al. (1998) magnetopause model (boundary surface)

T96 is “confined within a realistic magnetopause” (Tsyganenko, 1995). In modern usage, the Shue et al. (1998) magnetopause model is widely used as a practical boundary surface for:
- visualization of the magnetopause,
- determining whether a point is inside/outside the magnetosphere,
- selecting boundary points for shielding logic in some pipelines.

This section documents the Shue et al. (1998) surface in a form suitable for implementation.

### 7.1 Magnetopause radius as a function of solar zenith angle

Shue et al. (1998) parameterize the magnetopause as an axisymmetric surface about the Sun–Earth line, with radial distance from Earth center given by:
$$
R_{\mathrm{mp}}(\theta)=r_0\left(\frac{2}{1+\cos\theta}\right)^{\alpha},
\tag{22}
$$
**Source:** Shue et al. (1998), Eq. (1) (magnetopause shape model).

In Eq. (22):
- $\theta$ is the solar zenith angle measured from the +$x$ GSM axis (Sunward direction),
- $r_0$ is the subsolar standoff distance,
- $\alpha$ controls tail flaring.

Shue et al. (1998) provide empirical formulas for $r_0$ and $\alpha$ as functions of $P_{\mathrm{dyn}}$ and IMF $B_z$ (in GSM). **This document does not reproduce those coefficients**; use Shue et al. (1998) (equations and tables) or a vetted implementation.

### 7.2 Subsolar standoff distance and flaring parameter dependence

Shue et al. (1998) specify $r_0=r_0(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ and $\alpha=\alpha(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ (Shue et al., 1998). In abstract form:
$$
r_0 = \mathcal{R}(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}}),
\qquad
\alpha = \mathcal{F}(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}}).
\tag{23}
$$
**Source:** Shue et al. (1998), Eq. set for $r_0$ and $\alpha$ (see Shue et al., 1998 for exact equation numbers and coefficients).

> **Coefficient policy.** The numeric coefficients in $\mathcal{R}$ and $\mathcal{F}$ must be taken directly from Shue et al. (1998) (JGR 103(A8):17691) and cross-checked against the Fortran/IDL implementations commonly distributed in the community. Do not guess or retype from memory.

### 7.3 Implicit surface function and inside/outside test

For a point $\mathbf{r}$, define $\theta=\arccos(x/r)$ and compute $R_{\mathrm{mp}}(\theta)$ from Eq. (22). Then the point is inside the magnetopause if:
$$
r \le R_{\mathrm{mp}}(\theta),
\tag{24}
$$
**Source:** Shue et al. (1998), geometric interpretation of the surface; standard usage in magnetospheric modeling.

Equivalently, define an implicit function:
$$
F(\mathbf{r}) = r - R_{\mathrm{mp}}(\theta),
\tag{25}
$$
**Source:** Shue et al. (1998), surface definition; implicit-surface construction is standard.

Then $F(\mathbf{r})\le 0$ indicates inside, and $F(\mathbf{r})>0$ indicates outside.

### 7.4 Surface normal (for boundary conditions and diagnostics)

If one needs the outward unit normal $\hat{\mathbf{n}}$ for boundary-condition diagnostics (e.g., evaluating $\mathbf{B}\cdot\hat{\mathbf{n}}$), one can compute:
$$
\hat{\mathbf{n}}(\mathbf{r})=\frac{\nabla F(\mathbf{r})}{\|\nabla F(\mathbf{r})\|},\qquad \mathbf{r}\in S,
\tag{26}
$$
**Source:** Standard implicit-surface geometry; used in the context of magnetopause boundary conditions in Tsyganenko (1995).

Here $F$ is defined by Eq. (25). The explicit expression for $\nabla F$ requires derivatives of $R_{\mathrm{mp}}(\theta)$ with respect to $\theta$ and derivatives of $\theta$ with respect to $(x,y,z)$. Because this is implementation-sensitive and easy to get wrong, many pipelines avoid explicit normals unless needed. If implemented, it should be validated numerically by finite differences on Eq. (25).

---

## 8. Limitations and comparison to T89 and TS04/TS05 families

### 8.1 Validity domain and empirical nature

T96 is an empirical model fit to spacecraft data over a finite range of solar wind and geomagnetic conditions (Tsyganenko, 1995; Tsyganenko, 2002). Therefore:
- Extrapolation beyond the fit domain (extreme storms, unusual IMF orientations, very high $P_{\mathrm{dyn}}$) may produce unphysical fields.
- The model is quasi-static: it maps instantaneous (or time-averaged) inputs to a static field configuration and does not represent time-dependent dynamics such as substorm onset, reconnection transients, or wave activity (Tsyganenko, 2002).

These limitations matter for GPU-accelerated visualization because high throughput can encourage use outside the model’s intended domain; users should interpret results accordingly.

### 8.2 Comparison to T89 (Tsyganenko, 1989)

T89 (Tsyganenko, 1989) is an earlier empirical model that parameterizes the field primarily by geomagnetic activity (often via $K_p$) and includes a warped tail current sheet. Compared to T89, T96:
- introduces explicit solar wind dynamic pressure dependence and IMF dependence (Tsyganenko, 1995),
- includes a more explicit magnetopause confinement/shielding concept (Tsyganenko, 1995),
- uses Dst as a key driver for ring current intensity (Tsyganenko, 1995).

Thus, T96 is generally preferred when solar wind inputs are available and when magnetopause compression effects are important.

### 8.3 Comparison to Tsyganenko (2002) and storm-time models (TS04/TS05)

Tsyganenko (2002) describes later model developments (e.g., T01/T02 family) that incorporate additional physics and improved parameterizations, including more sophisticated treatment of IMF coupling and current systems. The storm-time models TS04/TS05 (Tsyganenko & Sitnov, 2005) further incorporate time history and dynamic evolution during storms.

Relative to these later models, T96:
- uses a smaller set of instantaneous inputs and does not incorporate explicit time history (Tsyganenko, 2002; Tsyganenko & Sitnov, 2005),
- has fewer degrees of freedom and may underrepresent complex storm-time current systems,
- remains computationally efficient and robust for real-time applications.

For this repository, T96 is a baseline external model suitable for GPU acceleration and interactive visualization; TS04/TS05 may be added for storm-time realism at the cost of more complex input handling and validation.

---

## 9. Implementation notes (GPU-oriented, without inventing APIs)

### 9.1 Separation of amplitude computation and basis evaluation

Equation (3) suggests a two-stage evaluation:
1. compute amplitudes $\mathbf{a}(\mathbf{p})$ from inputs,
2. evaluate basis fields $\mathbf{f}_k(\mathbf{r};\psi)$ for all positions,
3. sum $\sum_k a_k \mathbf{f}_k$.

This is well-suited to GPU execution because step (2) is embarrassingly parallel over positions, and step (3) is a vectorized weighted sum. The authoritative basis-field definitions are in the Fortran source; a faithful GPU port should match those formulas exactly.

### 9.2 Shielding and boundary handling

Because shielding is integral to T96 (Tsyganenko, 1995), a correct implementation must reproduce the shielding procedure used in the Fortran code. A common pitfall is to implement only the “source” fields and omit shielding, which can yield large unphysical normal components at the magnetopause and incorrect dayside fields (Tsyganenko, 1995; Tsyganenko, 2002).

A practical validation diagnostic is to evaluate $\mathbf{B}\cdot\hat{\mathbf{n}}$ on the Shue et al. (1998) surface and verify it is small compared to $|\mathbf{B}|$ over a representative set of boundary points (see Section 10).

---

## 10. Validation (how to verify correctness)

This section describes validation strategies consistent with repository policy: do not fabricate coefficients or reference values; instead, compare against authoritative implementations.

### 10.1 Reference implementation comparison (primary)

**Goal.** Confirm that the repository’s T96 evaluator reproduces the canonical Fortran output.

**Method.**
1. Obtain the official Fortran source from https://geo.phys.spbu.ru/~tsyganenko/modeling.html (Tsyganenko modeling page).
2. Build a small driver that evaluates T96 at a set of GSM points for fixed inputs $(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi)$.
3. Evaluate the repository implementation at the same points and compare component-wise differences.

**Acceptance criterion.** Differences should be within floating-point and implementation tolerances (typically $\ll 1$ nT for well-conditioned points), but the exact tolerance should be set after inspecting numerical conditioning and matching coordinate conventions (Tsyganenko, 1995; Tsyganenko, 2002).

### 10.2 Magnetopause boundary condition diagnostic (secondary)

**Goal.** Verify shielding behavior qualitatively/quantitatively.

**Method.**
1. Sample points $\mathbf{r}_i$ on the Shue et al. (1998) magnetopause surface (Eq. (22)).
2. Compute an approximate outward normal $\hat{\mathbf{n}}(\mathbf{r}_i)$ using Eq. (26) (or a numerical normal from finite differences of Eq. (25)).
3. Evaluate $\eta_i = \dfrac{|\mathbf{B}(\mathbf{r}_i)\cdot\hat{\mathbf{n}}(\mathbf{r}_i)|}{\|\mathbf{B}(\mathbf{r}_i)\|}$.

**Expected behavior.** $\eta_i$ should be small across most of the surface if shielding is implemented correctly (Tsyganenko, 1995). The acceptable threshold depends on the exact shielding method and on whether the Shue surface matches the boundary used internally by T96; interpret this as a diagnostic rather than a strict pass/fail unless the same boundary is used.

### 10.3 Cross-check with field-line topology

Use the field-line tracer described in [Field Line Tracing](./field_line_tracing.md) to trace lines from dayside and nightside seed points and verify qualitative topology:
- dayside closed field lines inside the magnetopause,
- tail stretching and lobe structure on the nightside,
- IMF $B_z<0$ producing more open topology than $B_z>0$ (qualitative).

This is not a substitute for numeric verification but can catch gross sign and coordinate errors (Russell, 1971; Hapgood, 1992; Tsyganenko, 2002).

---

## 11. Bibliography

- **Alken, P., Thébault, E., Beggan, C. D., Amit, H., Aubert, J., Baerenzung, J., Bondar, T., Brown, W., Califf, S., Chambodut, A., Chulliat, A., Cox, G. A., Finlay, C. C., Fournier, A., Gillet, N., Grayver, A., Hammer, M. D., Holschneider, M., Huder, L., … Zvereva, T. (2021).** International Geomagnetic Reference Field: the thirteenth generation. *Earth, Planets and Space*, 73, 49. https://doi.org/10.1186/s40623-020-01288-x

- **Hapgood, M. A. (1992).** Space physics coordinate transformations: A user guide. *Planetary and Space Science*, 40(5), 711–717. https://doi.org/10.1016/0032-0633(92)90012-D

- **Russell, C. T. (1971).** Geophysical coordinate transformations. *Cosmic Electrodynamics*, 2, 184–196.

- **Shue, J.-H., Chao, J. K., Fu, H. C., Russell, C. T., Song, P., Khurana, K. K., & Singer, H. J. (1998).** Magnetopause location under extreme solar wind conditions. *Journal of Geophysical Research: Space Physics*, 103(A8), 17691–17700. https://doi.org/10.1029/98JA01103

- **Tsyganenko, N. A. (1989).** A magnetospheric magnetic field model with a warped tail current sheet. *Planetary and Space Science*, 37(1), 5–20. https://doi.org/10.1016/0032-0633(89)90066-4

- **Tsyganenko, N. A. (1995).** Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. *Journal of Geophysical Research: Space Physics*, 100(A4), 5599–5612. https://doi.org/10.1029/94JA03193

- **Tsyganenko, N. A. (2002).** A model of the near magnetosphere with a dawn-dusk asymmetry 1. Mathematical structure. *Journal of Geophysical Research: Space Physics*, 107(A8), 1179. https://doi.org/10.1029/2001JA000219

- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms. *Journal of Geophysical Research: Space Physics*, 110, A03208. https://doi.org/10.1029/2004JA010798

---

## Related Documents

**This document references:**
- [Project Specification](../../project_spec.md)
- [IGRF Theory](./igrf.md)
- [Field Line Tracing](./field_line_tracing.md)
- [Verification](../verification/t96_verification.md) (forthcoming)

**Documents that depend on this one (current or expected):**
- `docs/impl/t96_gpu_implementation.md` (forthcoming) — implementation details for `src/tsyganenko/`
- `docs/verification/t96_verification.md` (forthcoming) — numeric comparison against Fortran reference
- [Field Line Tracing](./field_line_tracing.md) — uses T96 as a field evaluator backend
