# Magnetopause and Bow Shock Boundaries for Tsyganenko-Class Magnetospheric Simulation (Theory White Paper)

**Scope.** This document specifies the boundary-surface theory used by this repository’s GPU-accelerated Tsyganenko magnetospheric field simulation to (i) visualize the magnetopause and bow shock, (ii) terminate field-line traces, and (iii) classify field-line topology (open vs. closed) in a reproducible way. The primary boundary models covered are the **Shue et al. (1998)** magnetopause and the **Fairfield (1971)** bow shock.

**Repository context.** The simulation evaluates the total magnetic field
$\mathbf{B}(\mathbf{r})=\mathbf{B}_{\mathrm{int}}(\mathbf{r})+\mathbf{B}_{\mathrm{ext}}(\mathbf{r})$
in **GSM** coordinates (Russell, 1971; Hapgood, 1992), where $\mathbf{B}_{\mathrm{int}}$ is typically IGRF (Alken et al., 2021) and $\mathbf{B}_{\mathrm{ext}}$ is a Tsyganenko external model (Tsyganenko, 1989, 1995, 2005). Boundary surfaces are used by the tracer described in [Field Line Tracing](./field_line_tracing.md) and are conceptually consistent with the confinement/shielding ideas discussed in [Tsyganenko Models](./tsyganenko_models.md). High-level system context is in [`project_spec.md`](../../project_spec.md). A corresponding verification report is expected at [Verification](../verification/boundaries_verification.md) (forthcoming). Implementation notes are expected at [Boundary Implementation](../impl/boundaries.md) (forthcoming).

**Coordinate and unit policy.** Unless explicitly stated, vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Distances are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), dynamic pressure is in nanopascals (nPa), and angles are in radians internally (degrees may appear only in tables).

**Assumptions (explicit).**
1. The magnetopause is represented by the Shue et al. (1998) empirical surface, parameterized by solar wind dynamic pressure $P_{\mathrm{dyn}}$ and IMF $B_z^{\mathrm{IMF}}$ (GSM) (Shue et al., 1998).
2. The bow shock is represented by a Fairfield (1971) empirical surface; where the original paper provides parameter values and scaling relations, those are used directly, and where this document cannot reproduce numeric constants without risk of transcription error, it points to the original source (Fairfield, 1971).
3. Boundary usage in this repository is **geometric**: boundaries are used for termination and classification, not as dynamical constraints on plasma flow (Tsyganenko, 1995; Shue et al., 1998).
4. “Open” vs. “closed” classification is defined operationally by field-line termination at an outer boundary (magnetopause or bow shock) versus returning to the inner boundary (Earth/ionosphere proxy), consistent with common usage in empirical field modeling (Tsyganenko, 1995; Shue et al., 1998).

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates (Russell, 1971; Hapgood, 1992) |
| $r$ | $R_E$ | Radial distance, $r=\|\mathbf{r}\|$ |
| $\theta$ | rad | Solar zenith angle from +$x$ axis, $\theta=\arccos(x/r)$ (Shue et al., 1998) |
| $\phi$ | rad | Azimuth about +$x$ axis in the $y$–$z$ plane, $\phi=\mathrm{atan2}(z,y)$ (Shue et al., 1998) |
| $P_{\mathrm{dyn}}$ | nPa | Solar wind dynamic pressure (input) (Shue et al., 1998) |
| $B_z^{\mathrm{IMF}}$ | nT | IMF $B_z$ component in GSM (input) (Shue et al., 1998) |
| $R_{\mathrm{mp}}(\theta)$ | $R_E$ | Magnetopause radius as a function of $\theta$ (Shue et al., 1998) |
| $r_0$ | $R_E$ | Subsolar magnetopause standoff distance parameter (Shue et al., 1998) |
| $\alpha$ | – | Magnetopause flaring parameter (Shue et al., 1998) |
| $S_{\mathrm{mp}}$ | – | Magnetopause surface (set of points) |
| $F_{\mathrm{mp}}(\mathbf{r})$ | $R_E$ | Implicit magnetopause function with $S_{\mathrm{mp}}=\{\mathbf{r}:F_{\mathrm{mp}}(\mathbf{r})=0\}$ |
| $\hat{\mathbf{n}}_{\mathrm{mp}}$ | – | Outward unit normal to magnetopause surface |
| $B_n$ | nT | Normal component of $\mathbf{B}$ at a surface: $B_n=\mathbf{B}\cdot\hat{\mathbf{n}}$ |
| $S_{\mathrm{bs}}$ | – | Bow shock surface (Fairfield, 1971) |
| $F_{\mathrm{bs}}(\mathbf{r})$ | $R_E$ | Implicit bow shock function with $S_{\mathrm{bs}}=\{\mathbf{r}:F_{\mathrm{bs}}(\mathbf{r})=0\}$ |
| $R_{\mathrm{bs}}$ | $R_E$ | Bow shock standoff distance (model-dependent) (Fairfield, 1971) |
| $r_{\min}$ | $R_E$ | Inner termination radius for tracing (Earth/ionosphere proxy) (Tsyganenko, 1995) |
| $r_{\max}$ | $R_E$ | Outer termination radius (numerical guard) (Tsyganenko, 1995) |
| $\mathbf{r}(s)$ | $R_E$ | Field line curve parameterized by $s$ (see [Field Line Tracing](./field_line_tracing.md)) |
| $\mathcal{C}$ | – | Connectivity class (open/closed) defined in §5 |

### 1.2 Frame conventions (GSM primary)

GSM is defined such that $\hat{\mathbf{x}}$ points from Earth to Sun, $\hat{\mathbf{z}}$ lies in the plane containing the dipole axis and $\hat{\mathbf{x}}$ and points northward, and $\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}$ completes the right-handed triad (Russell, 1971; Hapgood, 1992). The Shue et al. (1998) magnetopause parameterization is typically applied in a solar-wind-aligned geocentric frame consistent with GSM usage in Tsyganenko pipelines (Shue et al., 1998; Tsyganenko, 1995).

---

## 2. Magnetopause: pressure balance concept and the Shue et al. (1998) surface

### 2.1 Physical motivation: pressure balance and standoff distance

The dayside magnetopause location is often motivated by a pressure balance between the solar wind and the magnetospheric field/plasma. In its simplest conceptual form, one equates solar wind dynamic pressure $P_{\mathrm{dyn}}$ to a characteristic magnetic pressure $B^2/(2\mu_0)$ at the subsolar point, yielding a scaling of the standoff distance with $P_{\mathrm{dyn}}$ (see discussion in Shue et al., 1998, and the broader confinement concept in Tsyganenko, 1995). While the Shue et al. (1998) model is empirical rather than derived from first principles, it encodes the observed compression/expansion with $P_{\mathrm{dyn}}$ and the systematic dependence on IMF $B_z^{\mathrm{IMF}}$ (Shue et al., 1998).

In this repository, the magnetopause model serves two roles:

1. **Visualization boundary:** a surface rendered alongside field lines.
2. **Topological boundary:** a termination and classification surface for field-line tracing (see §5 and [Field Line Tracing](./field_line_tracing.md)).

### 2.2 Shue et al. (1998) magnetopause functional form

Shue et al. (1998) propose an axisymmetric magnetopause surface in a solar-zenith-angle parameterization. Let $\theta$ be the solar zenith angle measured from the +$x$ (Sunward) axis, defined by $\theta=\arccos(x/r)$ for $\mathbf{r}=(x,y,z)$ in GSM (Shue et al., 1998). The magnetopause radial distance is

$$
R_{\mathrm{mp}}(\theta) = r_0 \left(\frac{2}{1+\cos\theta}\right)^{\alpha}.
\tag{1}
$$

**Source:** Shue et al. (1998), JGR, Eq. (1) (magnetopause shape model).

In Eq. (1), $r_0$ is the subsolar standoff distance (at $\theta=0$) and $\alpha$ controls tail flaring. Both are parameterized by solar wind dynamic pressure $P_{\mathrm{dyn}}$ and IMF $B_z^{\mathrm{IMF}}$ (GSM) (Shue et al., 1998).

### 2.3 Parameterization of $r_0(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ and $\alpha(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$

Shue et al. (1998) provide empirical fits for $r_0$ and $\alpha$ as functions of $P_{\mathrm{dyn}}$ and $B_z^{\mathrm{IMF}}$. We denote these as

$$
r_0 = r_0\!\left(P_{\mathrm{dyn}}, B_z^{\mathrm{IMF}}\right),
\qquad
\alpha = \alpha\!\left(P_{\mathrm{dyn}}, B_z^{\mathrm{IMF}}\right).
\tag{2}
$$

**Source:** Shue et al. (1998), JGR, parameterization equations for $r_0$ and $\alpha$ (see Shue et al., 1998, Eqs. for $r_0$ and $\alpha$).

**Important repository policy note (numeric coefficients).** This document does **not** reproduce the numerical coefficients in the $r_0$ and $\alpha$ fits to avoid transcription errors. Implementations must take the coefficients directly from Shue et al. (1998), JGR 103(A8):17691–17700, and should cross-check against a trusted reference implementation used in the community. The paper is the authoritative source for the constants and functional form (Shue et al., 1998).

### 2.4 Implicit surface form and inside/outside test

For numerical tracing and classification, it is convenient to define an implicit function $F_{\mathrm{mp}}(\mathbf{r})$ such that the magnetopause surface is the zero level set. Using Eq. (1), define

$$
F_{\mathrm{mp}}(\mathbf{r}) = r - R_{\mathrm{mp}}(\theta),
\quad\text{with}\quad
r=\|\mathbf{r}\|,
\ \theta=\arccos(x/r).
\tag{3}
$$

**Source:** Shue et al. (1998), Eq. (1) (surface definition); standard implicit-surface construction.

Then:
- $F_{\mathrm{mp}}(\mathbf{r})<0$ indicates a point **inside** the magnetopause (magnetospheric side),
- $F_{\mathrm{mp}}(\mathbf{r})=0$ indicates a point **on** the magnetopause,
- $F_{\mathrm{mp}}(\mathbf{r})>0$ indicates a point **outside** (magnetosheath/solar wind side),

provided the outward normal is chosen consistently (Shue et al., 1998).

### 2.5 Magnetopause surface normal

The outward unit normal $\hat{\mathbf{n}}_{\mathrm{mp}}$ is required for evaluating the normal magnetic field component $B_n$ (see §3). For an implicit surface $F(\mathbf{r})=0$, a normal vector is given by $\nabla F$; thus

$$
\hat{\mathbf{n}}_{\mathrm{mp}}(\mathbf{r})
=
\frac{\nabla F_{\mathrm{mp}}(\mathbf{r})}{\|\nabla F_{\mathrm{mp}}(\mathbf{r})\|}
\quad\text{evaluated at}\quad F_{\mathrm{mp}}(\mathbf{r})=0.
\tag{4}
$$

**Source:** Standard differential geometry of implicit surfaces; applied here to Shue et al. (1998) Eq. (1) via Eq. (3).

Because $F_{\mathrm{mp}}$ depends on $\theta=\arccos(x/r)$, the gradient can be computed analytically or via stable numerical differentiation. In GPU implementations, a robust approach is to compute $\nabla F_{\mathrm{mp}}$ analytically in Cartesian coordinates to avoid finite-difference noise near the cusp-like regions where $\partial R_{\mathrm{mp}}/\partial\theta$ can be large (Shue et al., 1998). If numerical differentiation is used, step sizes must be chosen in $R_E$ units and validated (see §7).

---

## 3. Magnetopause normal field: why it matters for open/closed topology

### 3.1 Boundary condition motivation: tangency and shielding

A key physical role of magnetopause currents (Chapman–Ferraro currents) is to shield the magnetospheric field so that the net field satisfies appropriate boundary conditions at the magnetopause (Tsyganenko, 1995). In idealized terms, one expects the magnetic field to be approximately tangent to the magnetopause surface on the magnetospheric side, implying a small normal component $B_n$ (Tsyganenko, 1995). Empirical models implement this concept through shielding fields or confinement procedures (Tsyganenko, 1995; see also discussion in [Tsyganenko Models](./tsyganenko_models.md)).

Operationally, the normal component of the magnetic field at the magnetopause is

$$
B_n(\mathbf{r}) = \mathbf{B}(\mathbf{r})\cdot \hat{\mathbf{n}}_{\mathrm{mp}}(\mathbf{r}),
\quad \mathbf{r}\in S_{\mathrm{mp}}.
\tag{5}
$$

**Source:** Standard definition of normal component; physical motivation in Tsyganenko (1995) confinement/shielding concept.

### 3.2 Topological significance: open vs. closed connectivity

In a static field model, “open” field lines are those that connect from the ionosphere to the solar wind (or, operationally, exit the magnetopause/bow shock), while “closed” field lines connect to the ionosphere in both directions (Tsyganenko, 1995; Shue et al., 1998). The magnetopause normal field matters because:

1. If $B_n$ is non-negligible over a region of the boundary, field lines can cross the boundary in the model, which affects open/closed classification.
2. Even if the physical magnetopause is a tangential discontinuity, empirical models and boundary fits are approximate; thus $B_n$ provides a diagnostic of model–boundary consistency (Tsyganenko, 1995; Shue et al., 1998).

A practical diagnostic used in verification is to sample points on $S_{\mathrm{mp}}$ and compute $B_n$ via Eq. (5). Large systematic $B_n$ indicates either (i) a mismatch between the chosen boundary model and the field model inputs, or (ii) numerical issues in normal computation (Tsyganenko, 1995).

### 3.3 Normal-field sign and “outward” convention

The sign of $B_n$ depends on the choice of outward normal. With Eq. (4), outward is defined as increasing $F_{\mathrm{mp}}$ (from inside to outside). Then:
- $B_n>0$ indicates field pointing outward across the boundary,
- $B_n<0$ indicates field pointing inward.

This sign convention is essential if one uses $B_n$ to detect crossings or to define “open to solar wind” directionality (Shue et al., 1998; Tsyganenko, 1995). In this repository, open/closed classification is based on termination events (see §5), not on $B_n$ sign alone; nevertheless, $B_n$ is a valuable consistency check.

---

## 4. Bow shock: Fairfield (1971) model and stand-off distance scaling

### 4.1 Physical motivation: shock formation upstream of the magnetopause

The bow shock forms where the supersonic solar wind is decelerated and heated as it encounters the obstacle presented by the magnetosphere. The bow shock lies upstream of the magnetopause, enclosing the magnetosheath region. Empirical bow shock models provide a geometric surface used for context and for termination of trajectories that leave the magnetosphere (Fairfield, 1971).

In this repository, the bow shock is used primarily as:
1. A visualization surface (outer boundary context).
2. An optional termination surface for field-line tracing when one wishes to classify “open to solar wind” lines more conservatively than using the magnetopause alone (Fairfield, 1971; Shue et al., 1998).

### 4.2 Fairfield (1971) bow shock surface (empirical)

Fairfield (1971) provides an empirical bow shock shape based on spacecraft observations, typically expressed as a conic section (or a quadratic surface) in a solar-wind-aligned geocentric coordinate system (Fairfield, 1971). We denote the bow shock surface implicitly as

$$
F_{\mathrm{bs}}(\mathbf{r}) = 0,
\tag{6}
$$

**Source:** Fairfield (1971), JGR 76:6700, bow shock empirical surface definition (see Fairfield, 1971, equations defining the shock surface).

where $F_{\mathrm{bs}}$ is a quadratic form in $(x,y,z)$ (Fairfield, 1971). The exact coefficients and coordinate conventions must be taken from Fairfield (1971) to avoid sign/axis transcription errors.

**Important repository policy note (numeric coefficients).** This document does **not** reproduce Fairfield’s numeric coefficients. Implementations must reference Fairfield (1971), JGR 76:6700, and should include a unit test that checks the subsolar standoff distance and a few published points from the paper (Fairfield, 1971).

### 4.3 Stand-off distance scaling with solar wind conditions

Bow shock and magnetopause standoff distances both vary with solar wind dynamic pressure. Fairfield (1971) discusses the observed bow shock location and its dependence on upstream conditions; in many practical pipelines, one uses a scaling relation of the form

$$
R_{\mathrm{bs}} \propto P_{\mathrm{dyn}}^{-1/\kappa},
\tag{7}
$$

**Source:** Fairfield (1971), discussion of bow shock location variability and scaling with solar wind conditions.

where $\kappa$ is an empirically determined exponent. The value of $\kappa$ and the proportionality constant must be taken from Fairfield (1971) (and/or subsequent bow shock literature if adopted by the implementation). This repository’s documentation standard forbids guessing $\kappa$.

### 4.4 Relationship between bow shock and magnetopause in termination logic

Because the bow shock lies outside the magnetopause, a field line that crosses the bow shock has necessarily left the magnetosphere in a geometric sense. However, a field line may cross the magnetopause surface (Shue et al., 1998) without crossing the bow shock if the bow shock model is not evaluated or if the trace terminates earlier. Therefore, the repository may support multiple termination policies:

- **Magnetopause termination:** stop when $F_{\mathrm{mp}}(\mathbf{r})>0$ (Eq. (3)).
- **Bow shock termination:** stop when $F_{\mathrm{bs}}(\mathbf{r})>0$ (Eq. (6)).
- **Hybrid termination:** stop at the first crossing of either surface.

The choice affects open/closed classification (see §5) and must be recorded in outputs for reproducibility (Fairfield, 1971; Shue et al., 1998).

---

## 5. Open vs. closed field line classification (operational definition)

### 5.1 Motivation: topology as a diagnostic product

A primary scientific output of field-line tracing in empirical models is the connectivity class: whether a field line is closed (both ends connect to Earth) or open (one or both ends connect to the solar wind). This classification is used to interpret cusp access, polar cap size, and reconnection-driven topology changes as a function of IMF $B_z^{\mathrm{IMF}}$ and $P_{\mathrm{dyn}}$ (Shue et al., 1998; Tsyganenko, 1995).

Because this repository uses static empirical fields, classification is defined **operationally** by trace termination events rather than by time-dependent reconnection physics (Tsyganenko, 1995; Tsyganenko, 2005).

### 5.2 Termination events and connectivity classes

Let a field line be traced from a seed point $\mathbf{r}_0$ in both directions $\sigma\in\{+1,-1\}$ using the ODE described in [Field Line Tracing](./field_line_tracing.md). Define the following termination events:

- **Inner boundary hit:** $r \le r_{\min}$ (Earth/ionosphere proxy).
- **Magnetopause exit:** $F_{\mathrm{mp}}(\mathbf{r})>0$ (Eq. (3)).
- **Bow shock exit:** $F_{\mathrm{bs}}(\mathbf{r})>0$ (Eq. (6)).
- **Numerical escape:** $r \ge r_{\max}$ (guard against runaway integration).

Using these events, define the connectivity class $\mathcal{C}$ as:

1. **Closed:** both directions terminate at the inner boundary.
2. **Open (one-sided):** one direction terminates at the inner boundary and the other exits an outer boundary (magnetopause or bow shock).
3. **Open (two-sided / detached):** both directions exit an outer boundary without reaching the inner boundary (rare for typical magnetospheric seeds; may occur for seeds placed outside the magnetopause).
4. **Indeterminate:** termination occurs by numerical escape or max-step limit before reaching a boundary.

This operational definition is consistent with the use of boundary surfaces in empirical magnetospheric modeling (Tsyganenko, 1995; Shue et al., 1998).

### 5.3 Boundary choice and scientific interpretation

The choice of outer boundary affects the meaning of “open”:

- Using the **magnetopause** as the outer boundary classifies lines that leave the Shue et al. (1998) surface as open. This is sensitive to the Shue parameterization and to any mismatch between the field model and the boundary (Shue et al., 1998; Tsyganenko, 1995).
- Using the **bow shock** as the outer boundary is more conservative geometrically (Fairfield, 1971), but it may classify some magnetosheath-connected lines differently if the magnetopause is not enforced.

For reproducible research outputs, the repository should record which boundary was used for classification and the input parameters $(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ used to construct it (Shue et al., 1998).

---

## 6. Implementation notes: how the tracer uses boundaries for termination

### 6.1 Boundary evaluation in a GPU tracer

The tracer integrates $\mathbf{r}(s)$ using an adaptive method (see [Field Line Tracing](./field_line_tracing.md)). At each accepted step, it evaluates termination predicates. For the magnetopause, the predicate is based on Eq. (3):

$$
\text{outside\_mp}(\mathbf{r}) \equiv \left[F_{\mathrm{mp}}(\mathbf{r})>0\right].
\tag{8}
$$

**Source:** Shue et al. (1998), Eq. (1) via implicit form Eq. (3); termination logic is a standard numerical event-detection pattern.

Similarly, for the bow shock:

$$
\text{outside\_bs}(\mathbf{r}) \equiv \left[F_{\mathrm{bs}}(\mathbf{r})>0\right].
\tag{9}
$$

**Source:** Fairfield (1971), bow shock surface definition; standard implicit-surface outside test.

On GPU, these predicates must be vectorized over many active field lines. The Shue surface is computationally light (involving norms and $\arccos$), but care is required near $r\to 0$ (not physically relevant for magnetopause checks) and for numerical stability of $\theta=\arccos(x/r)$ when $x/r$ is slightly outside $[-1,1]$ due to floating-point error. A robust implementation clamps $x/r$ into $[-1,1]$ before applying $\arccos$; this is a numerical safeguard, not a physics change (Shue et al., 1998).

### 6.2 Event localization (crossing detection) vs. simple thresholding

A minimal termination scheme stops when a point first satisfies outside-ness (Eqs. (8)–(9)). For more accurate boundary intersection points, one can localize the crossing by interpolating between the last inside point $\mathbf{r}_\mathrm{in}$ and first outside point $\mathbf{r}_\mathrm{out}$ along the step segment. A simple linear interpolation in $s$ uses the scalar values of $F$:

$$
\mathbf{r}_\ast \approx \mathbf{r}_\mathrm{in} + \lambda(\mathbf{r}_\mathrm{out}-\mathbf{r}_\mathrm{in}),
\quad
\lambda = \frac{F(\mathbf{r}_\mathrm{in})}{F(\mathbf{r}_\mathrm{in})-F(\mathbf{r}_\mathrm{out})}.
\tag{10}
$$

**Source:** Standard root bracketing / secant interpolation for event localization; applied to Shue et al. (1998) Eq. (1) via implicit form Eq. (3), and to Fairfield (1971) via Eq. (6).

This improves the geometric accuracy of the termination point without requiring a full root-finding loop, which is advantageous for GPU throughput. However, it assumes $F$ varies approximately linearly along the segment; this is typically adequate when step sizes are small near boundaries (see step-size control in [Field Line Tracing](./field_line_tracing.md)).

### 6.3 Consistency with Tsyganenko confinement and shielding

Tsyganenko (1995) emphasizes confinement of the modeled field within a realistic magnetopause via shielding. When pairing a Tsyganenko field model with the Shue et al. (1998) boundary, one should not assume perfect tangency ($B_n\approx 0$) everywhere, because:
- the boundary is empirical and depends on limited inputs,
- the field model is empirical and may have different implicit boundary assumptions,
- the simulation may combine internal and external fields in ways that differ from the original fitting context (Tsyganenko, 1995; Shue et al., 1998).

Therefore, this repository treats boundaries as **geometric termination surfaces** and uses $B_n$ (Eq. (5)) as a diagnostic rather than as a strict constraint.

### 6.4 Practical termination policy used by this repository (documented behavior)

The repository’s tracer should implement a deterministic termination order, for example:

1. If $r \le r_{\min}$: terminate as **inner hit**.
2. Else if outside outer boundary (magnetopause and/or bow shock): terminate as **outer exit**.
3. Else if $r \ge r_{\max}$: terminate as **numerical escape**.
4. Else continue.

This ordering ensures that a trace that numerically steps slightly inside $r_{\min}$ near Earth is classified as inner hit even if it also satisfies an outer predicate due to numerical issues (rare but possible if the state becomes NaN). The exact policy must be stated in the implementation document [Boundary Implementation](../impl/boundaries.md) (forthcoming) and verified (see §7).

---

## 7. Validation

### 7.1 What to verify (minimum scientific checks)

A verification report for this module should include at least the following checks:

1. **Shue surface sanity checks.** For representative $(P_{\mathrm{dyn}},B_z^{\mathrm{IMF}})$ values, verify that:
   - $R_{\mathrm{mp}}(0)=r_0$ (from Eq. (1)) (Shue et al., 1998).
   - $R_{\mathrm{mp}}(\theta)$ increases with $\theta$ for typical $\alpha>0$ (Shue et al., 1998).
   - The surface is continuous for $\theta\in[0,\pi)$ (excluding the mathematical singularity at $\theta=\pi$ where $1+\cos\theta\to 0$) (Shue et al., 1998).

2. **Inside/outside consistency.** Sample points known to be inside (e.g., near Earth at $r\sim 2\,R_E$ on dayside) and outside (e.g., far sunward at $x\gg r_0$) and confirm the sign of $F_{\mathrm{mp}}$ (Eq. (3)) matches expectations (Shue et al., 1998).

3. **Normal computation stability.** Compare analytic vs. finite-difference normals (if both are implemented) at several $\theta$ values and ensure $\|\hat{\mathbf{n}}_{\mathrm{mp}}\|\approx 1$ (Eq. (4)).

4. **Bow shock standoff check.** Verify that the implemented Fairfield (1971) surface reproduces the published subsolar standoff distance and a small set of published points (Fairfield, 1971).

5. **Tracer termination reproducibility.** For a fixed seed set and fixed inputs, verify that termination labels (inner hit vs outer exit) are deterministic across CPU/GPU backends within floating-point tolerance (see [Field Line Tracing](./field_line_tracing.md)).

The verification report should be placed at [Verification](../verification/boundaries_verification.md) (forthcoming) and should cite the exact equations/figures/tables from Shue et al. (1998) and Fairfield (1971) used for numeric reference values.

### 7.2 Known limitations (documented, not hidden)

1. **Axisymmetry of Shue surface.** The Shue et al. (1998) model is axisymmetric in $\phi$ and does not represent dawn–dusk asymmetries driven by IMF $B_y^{\mathrm{IMF}}$ or dipole tilt (Shue et al., 1998). This can bias open/closed classification near the flanks.

2. **Static empirical nature.** Both Shue (1998) and Fairfield (1971) are empirical fits; they do not capture transient boundary motion or local time dependence beyond what is encoded in their parameterizations (Shue et al., 1998; Fairfield, 1971).

3. **Singularity at $\theta=\pi$.** Eq. (1) diverges as $\theta\to\pi$ because $1+\cos\theta\to 0$. In practice, the tail region is truncated at a finite $x$ extent for visualization and termination, and the tracer should not rely on evaluating Eq. (1) arbitrarily close to $\theta=\pi$ (Shue et al., 1998).

4. **Model mismatch with Tsyganenko confinement.** Tsyganenko (1995) enforces confinement via shielding in the field model itself, while Shue et al. (1998) provides an independent boundary fit. Their combination is widely used but not guaranteed to satisfy $B_n\approx 0$ everywhere (Tsyganenko, 1995; Shue et al., 1998).

---

## 8. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49.
- Fairfield, D. H. (1971). *Average and unusual locations of the Earth's magnetopause and bow shock.* Journal of Geophysical Research, 76, 6700. (Bow shock model and scaling; see equations defining the shock surface.)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717.
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196.
- Shue, J.-H., Chao, J. K., Fu, H. C., Russell, C. T., Song, P., Khurana, K. K., & Singer, H. J. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700.
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20.
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612.
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208.

---

## Related Documents

**This document references:**
- [Project Specification](../../project_spec.md)
- [Field Line Tracing](./field_line_tracing.md)
- [Tsyganenko Models](./tsyganenko_models.md)
- [IGRF Theory](./igrf.md)
- [Verification](../verification/boundaries_verification.md) (forthcoming)
- [Boundary Implementation](../impl/boundaries.md) (forthcoming)

**Documents that depend on this one (expected):**
- [Field Line Tracing](./field_line_tracing.md) (termination + classification semantics)
- [Tsyganenko Models](./tsyganenko_models.md) (boundary consistency diagnostics, $B_n$ discussion)
- [Web Visualization](../impl/web_visualization.md) (forthcoming; rendering magnetopause/bow shock surfaces)
- [Boundary Verification](../verification/boundaries_verification.md) (forthcoming)
