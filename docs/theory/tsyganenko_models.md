# Tsyganenko T96 External Magnetic Field Model (Theory White Paper)

**Scope.** This document provides a research-grade, implementation-oriented theory description of the **Tsyganenko (1995)** “T96” empirical external magnetic field model, intended for GPU-accelerated evaluation in **GSM** coordinates. The emphasis is on (i) the modular decomposition into current systems, (ii) the mathematical structure of each module, (iii) the solar-wind/geomagnetic parameterization, and (iv) the magnetopause boundary specification via **Shue et al. (1998)**.

**Repository context.** This theory document supports the external-field evaluator in `src/tsyganenko/` and is used by the field-line tracer described in [Field Line Tracing](./field_line_tracing.md). High-level system context is in [`project_spec.md`](../../project_spec.md). Internal-field theory is in [IGRF Theory](./igrf.md). A corresponding verification report is expected at [Verification](../verification/t96_verification.md) (forthcoming). Implementation notes are expected at [T96 Implementation](../impl/t96.md) (forthcoming).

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
| $\varphi$ | rad | Azimuth about +$x$ axis in the $y$–$z$ plane, $\varphi=\mathrm{atan2}(z,y)$ (used for magnetopause) |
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
| $\mathbf{B}_\parallel$ | nT | Tangential component at $S$: $\mathbf{B}_\parallel=\mathbf{{B}}-\mathbf{B}_\perp$ |
| $r_0$ | $R_E$ | Subsolar magnetopause standoff distance (Shue et al., 1998) |
| $\alpha$ | – | Magnetopause flaring parameter (Shue et al., 1998) |
| $R_{\mathrm{mp}}(\theta)$ | $R_E$ | Magnetopause radius as a function of $\theta$ (Shue et al., 1998) |
| $\mu_0$ | N/A | Vacuum permeability (appears only in conceptual current–field relations; not used numerically in T96) |

### 1.2 Coordinate-frame policy (GSM primary)

GSM is defined such that $\hat{\mathbf{x}}$ points from Earth to Sun, $\hat{\mathbf{z}}$ lies in the plane containing the dipole axis and $\hat{\mathbf{x}}$ and points northward, and $\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}$ completes the right-handed triad (Russell, 1971; Hapgood, 1992). T96 is formulated and distributed for GSM evaluation (Tsyganenko, 1995; Tsyganenko, 2002).

---

## 2. Introduction: Why empirical models, and what T96 captures

### 2.1 Motivation: empirical parameterizations for fast, robust field evaluation

The magnetospheric magnetic field is produced by a coupled system of currents driven by solar wind forcing and internal plasma dynamics. First-principles global MHD models can reproduce many features but are computationally expensive and sensitive to boundary conditions and closure assumptions (contextual discussion in Tsyganenko, 2002). Empirical models instead fit parametric representations of current systems to large spacecraft magnetometer datasets, yielding fast evaluation suitable for:
- real-time visualization and monitoring,
- large ensembles of field-line traces (see [Field Line Tracing](./field_line_tracing.md)),
- inverse problems and parameter scans where repeated evaluation is required.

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
- $a_k(\mathbf{p})$ are scalar amplitudes (dimensionless in the “unit field” convention),
- $\mathbf{f}_k$ are basis fields in nT for unit amplitude.

**Source:** Tsyganenko (1995), linear superposition of basis fields with parameter-dependent amplitudes; Tsyganenko (2002), general Tsyganenko model architecture.

Equation (3) is the key to GPU acceleration: for a batch of positions $\{\mathbf{r}_i\}$, the basis fields can be evaluated in parallel, and the amplitudes $a_k$ are computed once per time step (or per parameter update) and broadcast across the batch.

### 4.2 Shielding as a boundary condition at the magnetopause

T96 enforces confinement within a magnetopause by ensuring that the total field satisfies an appropriate boundary condition at the magnetopause surface $S$ (Tsyganenko, 1995). A common statement of the confinement requirement is that the normal component of the *disturbance* field vanishes at $S$ (equivalently, the magnetopause currents cancel the normal component of the internal + magnetospheric source fields at the boundary). In abstract form:
$$
\mathbf{B}_{\mathrm{tot}}(\mathbf{r})\cdot \hat{\mathbf{n}}(\mathbf{r}) = 0,
\qquad \mathbf{r}\in S,
\tag{4}
$$
where $\hat{\mathbf{n}}$ is the outward unit normal to $S$.

**Source:** Tsyganenko (1995), confinement within a realistic magnetopause via shielding; see Tsyganenko (1995) discussion of boundary conditions and shielding fields (equation numbering in the paper should be consulted directly for the exact boundary statement used).

**Important limitation (equation specificity).** The exact boundary condition used in T96 (e.g., whether Eq. (4) applies to the total field, the external field, or the disturbance field relative to a reference) is specified in Tsyganenko (1995) and implemented in the Fortran code. This document uses Eq. (4) as the conceptual statement of “no normal flux through the magnetopause,” but implementers must follow the Fortran routine logic for the precise quantity being shielded (Tsyganenko, 1995; Tsyganenko modeling page).

### 4.3 Shielded source fields and linearity

Because the model is linear in the basis fields, shielding can be applied by replacing each unshielded source basis field $\mathbf{f}_k^{(0)}$ with a shielded version:
$$
\mathbf{f}_k(\mathbf{r};\psi)=\mathbf{f}_k^{(0)}(\mathbf{r};\psi)+\mathbf{f}_k^{(\mathrm{sh})}(\mathbf{r};\psi),
\tag{5}
$$
where $\mathbf{f}_k^{(\mathrm{sh})}$ is a shielding correction field chosen so that the boundary condition is satisfied when the full superposition is formed.

**Source:** Tsyganenko (1995), shielding fields added to source fields; Tsyganenko (2002), shielding concept across Tsyganenko models.

In the Fortran distribution, the shielding fields are typically represented by additional basis functions with coefficients computed from the magnetopause shape and/or pre-fit parameters (Tsyganenko, 1995; Fortran source at Tsyganenko modeling page). The explicit functional forms and coefficient arrays are not reproduced here; see the Fortran parameter blocks and subroutines.

---

## 5. Module-by-module formulation (ring current, tail, FAC, interconnection, magnetopause)

This section describes the mathematical structure of each module. Because T96 is distributed as a set of Fortran routines with embedded coefficient arrays, the most reliable “equation-level” specification is the combination of:
- Tsyganenko (1995) paper (conceptual and some explicit formulae),
- Tsyganenko (2002) review paper (model-family context and clarifications),
- the authoritative Fortran source (exact coefficients and basis definitions).

Per repository policy, we do **not** guess coefficients. Where an equation requires coefficients not explicitly printed in the papers, we cite the Fortran source location.

### 5.1 Ring current module $\mathbf{B}_{\mathrm{RC}}$

#### 5.1.1 Decomposition into symmetric and partial components

T96 represents the ring current as a sum of a symmetric ring current (SRC) and a partial ring current (PRC) contribution:
$$
\mathbf{B}_{\mathrm{RC}}(\mathbf{r};\mathbf{p})
=
A_{\mathrm{SRC}}(\mathbf{p})\,\mathbf{f}_{\mathrm{SRC}}(\mathbf{r};\psi)
+
A_{\mathrm{PRC}}(\mathbf{p})\,\mathbf{f}_{\mathrm{PRC}}(\mathbf{r};\psi).
\tag{6}
$$
**Source:** Tsyganenko (1995), ring current representation including symmetric and partial components; Tsyganenko (2002), summary of ring current modules in Tsyganenko models.

Here $\mathbf{f}_{\mathrm{SRC}}$ and $\mathbf{f}_{\mathrm{PRC}}$ are unit-amplitude basis fields (including shielding), and $A_{\mathrm{SRC}}$, $A_{\mathrm{PRC}}$ are amplitudes parameterized by $\mathrm{Dst}$ and other inputs (Tsyganenko, 1995).

#### 5.1.2 Dst dependence (amplitude scaling)

T96 uses Dst as a proxy for ring current intensity. In the abstract amplitude form:
$$
A_{\mathrm{SRC}}(\mathbf{p}) = \mathcal{G}_{\mathrm{SRC}}(\mathrm{Dst},P_{\mathrm{dyn}}),
\qquad
A_{\mathrm{PRC}}(\mathbf{p}) = \mathcal{G}_{\mathrm{PRC}}(\mathrm{Dst},P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}}),
\tag{7}
$$
where $\mathcal{G}_{\mathrm{SRC}}$ and $\mathcal{G}_{\mathrm{PRC}}$ are scalar functions defined by Tsyganenko (1995) and implemented in the Fortran code.

**Source:** Tsyganenko (1995), parameterization of ring current intensity by Dst and solar wind conditions; Fortran source at Tsyganenko modeling page for exact functional forms and coefficients.

**Implementation note.** In GPU code, Eq. (7) is evaluated once per parameter update to produce scalar amplitudes, then applied to all points in the batch.

### 5.2 Cross-tail current sheet module $\mathbf{B}_{\mathrm{TAIL}}$

#### 5.2.1 Tail field as a superposition of sheet-current basis fields

T96 represents the tail current system using one or more basis fields corresponding to a finite-thickness current sheet with warping/twisting controlled by dipole tilt and activity (Tsyganenko, 1995; Tsyganenko, 1989). In abstract form:
$$
\mathbf{B}_{\mathrm{TAIL}}(\mathbf{r};\mathbf{p})
=
\sum_{j=1}^{J_{\mathrm{tail}}} A_{\mathrm{tail},j}(\mathbf{p})\,\mathbf{f}_{\mathrm{tail},j}(\mathbf{r};\psi).
\tag{8}
$$
**Source:** Tsyganenko (1995), tail current representation in T96; Tsyganenko (1989), warped tail current sheet concept; Tsyganenko (2002), model-family summary.

The number of tail basis fields $J_{\mathrm{tail}}$ and their explicit forms are defined in the Fortran source (Tsyganenko modeling page). The paper provides the physical description and some analytic structure, but the full coefficient set is code-defined.

#### 5.2.2 Tail warping with dipole tilt

A key feature is the dependence of the tail current sheet geometry on dipole tilt $\psi$ (Tsyganenko, 1989; Tsyganenko, 1995). In general, this is implemented by replacing $z$ with a warped coordinate $z^\prime$:
$$
z^\prime = z - z_{\mathrm{cs}}(x,y;\psi),
\tag{9}
$$
where $z_{\mathrm{cs}}$ is the current sheet displacement (warping function).

**Source:** Tsyganenko (1989), warped current sheet formulation; Tsyganenko (1995), incorporation of tilt effects in T96 tail module.

**Hard constraint (no guessed form).** The explicit functional form of $z_{\mathrm{cs}}(x,y;\psi)$ and any additional twisting terms used in T96 must be taken from Tsyganenko (1989) and/or the T96 Fortran implementation. This document does not reproduce a specific $z_{\mathrm{cs}}$ formula because multiple variants exist across Tsyganenko models and transcription errors would be scientifically harmful (Tsyganenko, 1989; Tsyganenko, 1995; Fortran source at Tsyganenko modeling page).

### 5.3 Region 1 field-aligned current module $\mathbf{B}_{\mathrm{FAC}}$

T96 includes a Region 1 FAC system parameterized by solar wind and IMF conditions (Tsyganenko, 1995). In basis-field form:
$$
\mathbf{B}_{\mathrm{FAC}}(\mathbf{r};\mathbf{p})
=
\sum_{m=1}^{M_{\mathrm{FAC}}} A_{\mathrm{FAC},m}(\mathbf{p})\,\mathbf{f}_{\mathrm{FAC},m}(\mathbf{r};\psi).
\tag{10}
$$
**Source:** Tsyganenko (1995), inclusion of Region 1 FAC system; Tsyganenko (2002), FAC modules in Tsyganenko models.

The FAC basis fields $\mathbf{f}_{\mathrm{FAC},m}$ are constructed to represent large-scale Birkeland current patterns and their shielding. The exact basis definitions and coefficients are in the Fortran source (Tsyganenko modeling page).

### 5.4 Interconnection / IMF penetration module $\mathbf{B}_{\mathrm{IMF}}$

T96 includes an “interconnection field” representing IMF-related penetration into the magnetosphere (Tsyganenko, 1995; Tsyganenko, 2002). In basis-field form:
$$
\mathbf{B}_{\mathrm{IMF}}(\mathbf{r};\mathbf{p})
=
A_{y}(\mathbf{p})\,\mathbf{f}_{y}(\mathbf{r};\psi)
+
A_{z}(\mathbf{p})\,\mathbf{f}_{z}(\mathbf{r};\psi),
\tag{11}
$$
where $A_y$ and $A_z$ are amplitudes driven by $B_y^{\mathrm{IMF}}$ and $B_z^{\mathrm{IMF}}$ (and possibly other inputs), and $\mathbf{f}_y$, $\mathbf{f}_z$ are corresponding shielded basis fields.

**Source:** Tsyganenko (1995), IMF penetration/interconnection component; Tsyganenko (2002), discussion of IMF-related terms in Tsyganenko models; Fortran source at Tsyganenko modeling page for exact amplitude functions and coefficients.

### 5.5 Magnetopause Chapman–Ferraro / shielding module $\mathbf{B}_{\mathrm{CF}}$

In T96, the magnetopause currents are not typically evaluated as a standalone “Chapman–Ferraro field” from an explicit surface current density. Instead, their effect is represented through shielding fields that enforce the boundary condition (Tsyganenko, 1995). Conceptually, one may write:
$$
\mathbf{B}_{\mathrm{CF}}(\mathbf{r};\mathbf{p})
=
\sum_{q=1}^{Q} A_{\mathrm{sh},q}(\mathbf{p})\,\mathbf{f}_{\mathrm{sh},q}(\mathbf{r};\psi),
\tag{12}
$$
where $\mathbf{f}_{\mathrm{sh},q}$ are shielding basis fields and $A_{\mathrm{sh},q}$ are coefficients chosen (or pre-fit) to cancel the normal component at the magnetopause.

**Source:** Tsyganenko (1995), shielding fields and confinement; Tsyganenko (2002), shielding concept; Fortran source at Tsyganenko modeling page for the exact shielding basis and coefficients.

**Implementation note.** In code, shielding is often “baked into” each module’s basis fields (Eq. (5)) rather than computed as a separate sum (Eq. (12)). Both views are equivalent by linearity.

---

## 6. Parameterization by solar wind and geomagnetic inputs

T96 uses a small set of driving parameters: $P_{\mathrm{dyn}}$, $B_y^{\mathrm{IMF}}$, $B_z^{\mathrm{IMF}}$, and $\mathrm{Dst}$, plus the dipole tilt $\psi$ computed from time and Earth’s dipole orientation (Russell, 1971; Hapgood, 1992). This section describes how these parameters enter the model at a structural level.

### 6.1 Input vector and amplitude functions

Define the input vector:
$$
\mathbf{p}=(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst},\psi).
\tag{13}
$$
**Source:** Tsyganenko (1995), T96 input parameter set; Tsyganenko (2002), summary of T96 drivers; Russell (1971) and Hapgood (1992) for $\psi$ definition in GSM.

Then the model is:
$$
\mathbf{B}_{\mathrm{T96}}(\mathbf{r};\mathbf{p})
=
\sum_{k=1}^{K} a_k(\mathbf{p})\,\mathbf{f}_k(\mathbf{r};\psi).
\tag{14}
$$
**Source:** Tsyganenko (1995), linear combination of basis fields with parameter-dependent amplitudes.

Equation (14) makes explicit the separation between:
- **geometry** (basis fields $\mathbf{f}_k$ depending on $\mathbf{r}$ and $\psi$),
- **driving** (amplitudes $a_k$ depending on solar wind and geomagnetic indices).

### 6.2 Dynamic pressure $P_{\mathrm{dyn}}$ and magnetopause scaling

Solar wind dynamic pressure controls magnetopause compression/expansion and therefore the overall scale of the confined magnetosphere (Tsyganenko, 1995; Shue et al., 1998). In T96, $P_{\mathrm{dyn}}$ enters in two coupled ways:
1. Through the magnetopause shape parameters (e.g., $r_0$ in Shue et al. (1998); see Section 7).
2. Through amplitude scalings $a_k(\mathbf{p})$ that represent pressure-dependent intensification of current systems and shielding (Tsyganenko, 1995).

A generic scaling relation used in magnetopause models is a power-law dependence of standoff distance on pressure:
$$
r_0 \propto P_{\mathrm{dyn}}^{-1/6},
\tag{15}
$$
**Source:** Shue et al. (1998), pressure dependence of magnetopause standoff distance (see Shue et al., 1998, Eq. for $r_0(P_{\mathrm{dyn}},B_z)$; Eq. (15) here is the conceptual scaling; the exact fitted expression is given in Shue et al. (1998) and must be used in implementation).

**Hard constraint (no guessed coefficients).** The proportionality constant and the exact exponent and functional dependence used in Shue et al. (1998) must be taken from Shue et al. (1998), Eq. (??) and/or Table (see Shue et al., 1998, JGR 103(A8):17691), not from memory. The implementation should follow the published fit exactly.

### 6.3 IMF $B_y^{\mathrm{IMF}}$ and $B_z^{\mathrm{IMF}}$

IMF components in GSM drive asymmetries and coupling-related fields (Tsyganenko, 1995; Tsyganenko, 2002). In T96:
- $B_y^{\mathrm{IMF}}$ primarily drives dawn–dusk asymmetry and twisting (through interconnection and FAC terms).
- $B_z^{\mathrm{IMF}}$ primarily controls dayside reconnection coupling and magnetopause erosion/expansion (also through interconnection and FAC terms, and through magnetopause shape in Shue et al. (1998)).

Structurally, this is represented by amplitude functions:
$$
a_k(\mathbf{p}) = \mathcal{A}_k\!\left(P_{\mathrm{dyn}},B_y^{\mathrm{IMF}},B_z^{\mathrm{IMF}},\mathrm{Dst}\right),
\tag{16}
$$
with $\psi$ entering the basis fields $\mathbf{f}_k(\mathbf{r};\psi)$.

**Source:** Tsyganenko (1995), parameter dependence of T96 amplitudes; Tsyganenko (2002), summary of IMF dependence.

**Hard constraint (no guessed functional forms).** The explicit forms of $\mathcal{A}_k$ (including any saturation, piecewise behavior, or nonlinear combinations) are defined in Tsyganenko (1995) and in the Fortran code. This document does not reproduce them numerically; see the Fortran source at Tsyganenko modeling page.

### 6.4 Dst index and ring current intensity

Dst is used as a proxy for the symmetric ring current strength and related inner-magnetosphere currents (Tsyganenko, 1995; Tsyganenko, 2002). In T96, Dst enters primarily through the ring current amplitudes (Eq. (7)) and may also influence tail and shielding parameters (Tsyganenko, 1995).

A conceptual linear dependence is often used in empirical models:
$$
A_{\mathrm{SRC}} \sim c_0 + c_1\,\mathrm{Dst},
\tag{17}
$$
**Source:** Tsyganenko (1995), Dst-driven ring current scaling (exact coefficients and any nonlinearities are given in Tsyganenko (1995) and Fortran source; Eq. (17) is a conceptual form only).

**Hard constraint.** Do not implement Eq. (17) as written; it is not the published T96 formula. Use the exact expressions from Tsyganenko (1995) and the Fortran code.

### 6.5 Dipole tilt $\psi$ and seasonal/diurnal geometry

Dipole tilt $\psi$ is computed from time and Earth’s dipole orientation in the Sun–Earth geometry (Russell, 1971; Hapgood, 1992). In T96, $\psi$ affects:
- tail current sheet warping (Eq. (9)),
- FAC geometry,
- shielding field geometry.

In the basis-field representation, this is captured by the explicit dependence $\mathbf{f}_k(\mathbf{r};\psi)$ in Eq. (14).

**Source:** Tsyganenko (1995), tilt dependence in T96; Tsyganenko (1989), tilt-driven tail warping; Russell (1971) and Hapgood (1992) for coordinate/tilt definitions.

---

## 7. Shue et al. (1998) magnetopause model (boundary surface)

T96 is “confined within a realistic magnetopause” (Tsyganenko, 1995). In modern usage, the magnetopause surface is often represented by the Shue et al. (1998) empirical model, which provides a simple analytic form for the magnetopause radius as a function of solar zenith angle $\theta$ and solar wind conditions (Shue et al., 1998). This section documents the Shue model because it is used in this repository for boundary logic and visualization, and because it is commonly paired with T96 in analysis pipelines (Tsyganenko, 2002).

### 7.1 Magnetopause surface in spherical form

Shue et al. (1998) represent the magnetopause as:
$$
R_{\mathrm{mp}}(\theta) = r_0 \left(\frac{2}{1+\cos\theta}\right)^{\alpha},
\tag{18}
$$
where:
- $\theta=\arccos(x/r)$ is the solar zenith angle in GSM,
- $r_0$ is the subsolar standoff distance,
- $\alpha$ is a flaring parameter controlling tail shape.

**Source:** Shue et al. (1998), Eq. (1) (magnetopause functional form).

Equation (18) defines the surface $S$ by the condition $r=R_{\mathrm{mp}}(\theta)$, i.e.,
$$
F(\mathbf{r}) = r - R_{\mathrm{mp}}(\theta) = 0.
\tag{19}
$$
**Source:** Shue et al. (1998), surface definition implied by Eq. (1); standard implicit-surface representation.

### 7.2 Parameterization of $r_0$ and $\alpha$ by $P_{\mathrm{dyn}}$ and $B_z^{\mathrm{IMF}}$

Shue et al. (1998) provide fitted expressions for $r_0(P_{\mathrm{dyn}},B_z)$ and $\alpha(P_{\mathrm{dyn}},B_z)$ (Shue et al., 1998). These expressions are central to correct boundary placement.

**Hard constraint (no guessed coefficients).** The exact formulas and coefficients for $r_0$ and $\alpha$ must be taken from Shue et al. (1998), Eq. (2)–(4) (or the relevant equation numbers in the paper), and cross-checked against the Fortran/GEOPACK implementations where available. This document does not reproduce the numeric coefficients.

To make the dependency explicit without guessing numbers, we write:
$$
r_0 = \mathcal{R}_0\!\left(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}}\right),
\qquad
\alpha = \mathcal{A}\!\left(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}}\right),
\tag{20}
$$
**Source:** Shue et al. (1998), fitted parameterization of $r_0$ and $\alpha$.

### 7.3 Surface normal for boundary conditions and inside/outside tests

For an implicit surface $F(\mathbf{r})=0$, the (unnormalized) normal vector is $\nabla F$. Using Eq. (19),
$$
\nabla F(\mathbf{r}) = \nabla r - \frac{dR_{\mathrm{mp}}}{d\theta}\,\nabla \theta.
\tag{21}
$$
**Source:** Shue et al. (1998), magnetopause defined by $r=R(\theta)$; standard differential geometry of implicit surfaces.

The unit normal is:
$$
\hat{\mathbf{n}}(\mathbf{r}) = \frac{\nabla F(\mathbf{r})}{\|\nabla F(\mathbf{r})\|}.
\tag{22}
$$
**Source:** Standard implicit-surface normal definition; used conceptually in Tsyganenko (1995) shielding discussion.

**Implementation note.** Many applications only require an inside/outside test:
$$
\text{inside magnetopause} \iff r \le R_{\mathrm{mp}}(\theta),
\tag{23}
$$
**Source:** Shue et al. (1998), surface definition; standard usage.

For shielding boundary conditions, the full normal may be needed; however, T96 shielding is implemented internally via pre-defined shielding fields rather than by explicitly enforcing Eq. (4) at runtime (Tsyganenko, 1995; Fortran source).

---

## 8. Limitations and comparison to T89 and TS04/TS05-class models

### 8.1 Validity domain and empirical nature

T96 is an empirical model fit to spacecraft magnetometer data under a range of solar wind and geomagnetic conditions (Tsyganenko, 1995). As such:
- It is not a self-consistent solution of Maxwell + MHD equations.
- It represents an average response conditioned on input parameters, not event-specific dynamics.
- It is most reliable within the parameter ranges used in the fit (see Tsyganenko (1995) for dataset and range; Tsyganenko (2002) for broader context).

**Source:** Tsyganenko (1995), empirical fitting methodology and confinement concept; Tsyganenko (2002), review of empirical model limitations.

### 8.2 Magnetopause model coupling and boundary sensitivity

Using Shue et al. (1998) for the magnetopause introduces sensitivity to:
- the accuracy of $P_{\mathrm{dyn}}$ and IMF $B_z$ inputs,
- the applicability of the Shue fit to extreme conditions,
- coordinate consistency (GSM vs other frames).

**Source:** Shue et al. (1998), empirical magnetopause fit; Hapgood (1992) and Russell (1971) for coordinate definitions; Tsyganenko (2002) for model coupling context.

### 8.3 Comparison to T89 (Tsyganenko, 1989)

T89 (Tsyganenko, 1989) is an earlier model that parameterizes the external field primarily by Kp and includes a warped tail current sheet. Compared to T89:
- T96 uses solar wind dynamic pressure and IMF components explicitly (Tsyganenko, 1995).
- T96 includes a more explicit magnetopause confinement/shielding concept (Tsyganenko, 1995).
- T89 is simpler and sometimes used when only Kp is available, but it lacks the explicit $P_{\mathrm{dyn}}$, $B_y$, $B_z$ dependence central to T96 (Tsyganenko, 1989; Tsyganenko, 2002).

**Source:** Tsyganenko (1989), T89 formulation; Tsyganenko (1995), T96 improvements; Tsyganenko (2002), comparative discussion.

### 8.4 Comparison to TS04/TS05 (Tsyganenko & Sitnov, 2005; Tsyganenko, 2002)

Later Tsyganenko models (e.g., TS04/TS05) incorporate time history and storm-time dynamics more explicitly, including separate current systems and parameterizations driven by solar wind coupling functions and time-integrated inputs (Tsyganenko & Sitnov, 2005; Tsyganenko, 2002). Relative to T96:
- TS04/TS05 are designed to capture storm-time evolution and partial ring current dynamics more realistically (Tsyganenko & Sitnov, 2005).
- T96 is computationally simpler and uses instantaneous inputs, making it attractive for real-time visualization and GPU batch evaluation (Tsyganenko, 1995; Tsyganenko, 2002).
- For strong storms, T96 may underrepresent extreme tail stretching or FAC intensification compared to TS04/TS05 (Tsyganenko & Sitnov, 2005; Tsyganenko, 2002).

**Source:** Tsyganenko (2002), review of model evolution; Tsyganenko & Sitnov (2005), storm-time model design.

---

## 9. Implementation notes (GPU-oriented, without inventing coefficients)

### 9.1 Separation of “scalar amplitudes” and “spatial basis fields”

Equation (14) suggests a two-stage evaluation:
1. Compute amplitudes $a_k(\mathbf{p})$ from the current solar wind / geomagnetic inputs.
2. Evaluate basis fields $\mathbf{f}_k(\mathbf{r};\psi)$ for all positions $\mathbf{r}$ in a batch and form the weighted sum.

This is well-suited to PyTorch/ROCm: amplitudes are small CPU-side scalars, while basis evaluation is vectorized over large tensors.

**Source:** Tsyganenko (1995), linear basis-field structure; project GPU strategy in [`project_spec.md`](../../project_spec.md).

### 9.2 Coefficient provenance and reproducibility

For scientific reproducibility, the implementation must:
- record the exact Fortran source version used (file names, revision date if present),
- avoid retyping coefficient arrays,
- include a downloader or vendored copy of the Fortran source under appropriate licensing (repository policy decision; see `project_spec.md`).

**Source:** Tsyganenko modeling page (authoritative code distribution); repository scientific data rule in `AGENT.md`.

### 9.3 Coordinate transforms and tilt angle

T96 requires GSM coordinates and dipole tilt $\psi$ consistent with GEOPACK conventions (Hapgood, 1992; Russell, 1971; Tsyganenko, 2002). The repository’s coordinate transform module should be validated independently (see verification docs in `docs/verification/`).

**Cross-reference:** [IGRF Theory](./igrf.md) (internal field computed in GEO then rotated); [Field Line Tracing](./field_line_tracing.md) (uses GSM field evaluator).

---

## 10. Validation

This theory document is validated in the repository by:
1. **Numerical regression tests** comparing the Python/CUDA/PyTorch implementation against the authoritative Fortran T96 outputs at a small set of test points and parameter sets (to be documented in [Verification](../verification/t96_verification.md) (forthcoming)).
2. **Cross-model sanity checks**: qualitative topology (dayside compression with increasing $P_{\mathrm{dyn}}$, tail stretching with negative $B_z$) compared across T89/T96/TS04 where available (Tsyganenko, 1989; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005).
3. **Boundary consistency checks**: ensure that the magnetopause surface from Shue et al. (1998) behaves correctly with $P_{\mathrm{dyn}}$ and $B_z$ and that “inside/outside” logic is consistent with Eq. (23) (Shue et al., 1998).

**How to verify (practical).**
- Download the Fortran T96 source from https://geo.phys.spbu.ru/~tsyganenko/modeling.html and compile a reference executable that evaluates $\mathbf{B}_{\mathrm{T96}}$ at specified points.
- Run the repository’s verification script (to be provided in `docs/verification/t96_verification.md`) to compare outputs in nT at identical GSM positions and identical inputs $(P_{\mathrm{dyn}},B_y,B_z,\mathrm{Dst},\psi)$.

**Source:** Tsyganenko (1995), authoritative model definition; Shue et al. (1998), magnetopause surface; repository verification policy in `AGENT.md`.

---

## 11. Bibliography

- **Alken, P., et al. (2021).** International Geomagnetic Reference Field: the thirteenth generation. *Earth, Planets and Space*, 73, 49. (IGRF internal field background used in Eq. (1); see [IGRF Theory](./igrf.md).)

- **Hapgood, M. A. (1992).** Space physics coordinate transformations: A user guide. *Planetary and Space Science*, 40(5), 711–717. (GSM definition and time-dependent transforms; used for $\psi$ and frame policy.)

- **Russell, C. T. (1971).** Geophysical coordinate transformations. *Cosmic Electrodynamics*, 2, 184–196. (GSM definition and dipole tilt geometry.)

- **Shue, J.-H., Chao, J. K., Fu, H. C., Russell, C. T., Song, P., Khurana, K. K., & Singer, H. J. (1998).** Magnetopause location under extreme solar wind conditions. *Journal of Geophysical Research: Space Physics*, 103(A8), 17691–17700. (Magnetopause surface Eq. (18) and parameterization Eq. (20).)

- **Tsyganenko, N. A. (1989).** A magnetospheric magnetic field model with a warped tail current sheet. *Planetary and Space Science*, 37(1), 5–20. (Tail warping concept referenced in Eq. (9).)

- **Tsyganenko, N. A. (1995).** Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause. *Journal of Geophysical Research: Space Physics*, 100(A4), 5599–5612. (Primary T96 model reference; basis-field superposition Eq. (3)/(14), module decomposition Eq. (2), shielding concept Eq. (4)–(5), and module structures Eq. (6)–(12).)

- **Tsyganenko, N. A. (2002).** A model of the near magnetosphere with a dawn-dusk asymmetry 1. Mathematical structure. *Journal of Geophysical Research: Space Physics*, 107(A8). (Model-family context and clarifications; used throughout for conceptual structure and comparison.)

- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms. *Journal of Geophysical Research: Space Physics*, 110, A03208. (Comparison to storm-time models in Section 8.4.)

- **Tsyganenko modeling page (Fortran sources).** https://geo.phys.spbu.ru/~tsyganenko/modeling.html (Authoritative coefficients and basis-function definitions for T96; required for implementation and verification.)

---

## Related Documents

**This document references:**
- [`project_spec.md`](../../project_spec.md)
- [IGRF Theory](./igrf.md)
- [Field Line Tracing](./field_line_tracing.md)
- [Verification](../verification/t96_verification.md) (forthcoming)
- [T96 Implementation](../impl/t96.md) (forthcoming)

**Documents that depend on this one (current or expected):**
- [Field Line Tracing](./field_line_tracing.md) (uses $\mathbf{B}_{\mathrm{T96}}$ as an input field)
- `src/tsyganenko/` implementation documentation: [T96 Implementation](../impl/t96.md) (forthcoming)
- Verification report: [Verification](../verification/t96_verification.md) (forthcoming)
- Any TS04/TS05 comparison doc: `docs/theory/ts04_models.md` (forthcoming)
