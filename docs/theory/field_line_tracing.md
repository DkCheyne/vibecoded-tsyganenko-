# Field Line Tracing in Tsyganenko-Class Magnetospheric Models (Theory White Paper)

**Scope.** This document specifies the mathematical and numerical theory used to trace magnetic field lines in a GPU-accelerated Tsyganenko magnetospheric field simulation. The target use case is tracing thousands of field lines in parallel in **GSM** coordinates, with adaptive error control suitable for research visualization and quantitative analysis.

**Coordinate and unit policy.** Unless explicitly stated, all vectors are in **GSM** coordinates (Russell, 1971; Hapgood, 1992). Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in tables). The field-line parameter $s$ is an arc-length-like parameter measured in $R_E$.

**Model context.** The magnetic field used for tracing is the sum of an internal field (e.g., IGRF; Alken et al., 2021) and an external field (e.g., Tsyganenko family; Tsyganenko, 2002). This document focuses on tracing given a callable field evaluator $\mathbf{B}(\mathbf{r})$; the details of $\mathbf{B}$ are documented elsewhere (see [IGRF Theory](./igrf.md) and [Tsyganenko Models](./tsyganenko_models.md)). High-level system context is in [`project_spec.md`](../../project_spec.md). A corresponding verification report is expected at [Verification](../verification/field_line_tracing_verification.md) (forthcoming). Implementation notes are expected at [Tracer Implementation](../impl/tracer.md) (forthcoming).

**Primary numerical method.** We use an explicit adaptive Runge–Kutta method of order 5 with an embedded order-4 error estimate (Dormand & Prince, 1980), commonly referred to as **RK45 (DOPRI5)**.

**Assumptions (explicit).**
1. The field evaluator returns $\mathbf{B}(\mathbf{r})$ in nT for $\mathbf{r}$ in $R_E$ in GSM coordinates (Tsyganenko, 2002; Alken et al., 2021).
2. The field is sufficiently smooth away from singular boundaries (e.g., near $r\approx 1\,R_E$) for explicit RK methods to be stable with adaptive step size (Dormand & Prince, 1980).
3. The tracer integrates the *direction field* $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ rather than $\mathbf{B}$ itself, so the parameter $s$ is geometric (distance-like) rather than physical time (Tsyganenko, 2002; Dormand & Prince, 1980).
4. When we discuss “ionospheric” termination, we mean a **spherical inner boundary** at $r=r_{\min}$ in geocentric coordinates, not a full altitude-dependent ionospheric model (Tsyganenko, 2002).

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{r}=(x,y,z)$ | $R_E$ | Position in GSM Cartesian coordinates |
| $r$ | $R_E$ | Radial distance, $r=\|\mathbf{r}\|$ |
| $\mathbf{B}(\mathbf{r})$ | nT | Magnetic field vector at position $\mathbf{r}$ (total internal + external) |
| $B$ | nT | Field magnitude, $B=\|\mathbf{B}\|$ |
| $\hat{\mathbf{B}}(\mathbf{r})$ | – | Unit field direction, $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ |
| $s$ | $R_E$ | Field-line parameter (arc-length-like) |
| $\mathbf{r}(s)$ | $R_E$ | Field line curve parameterized by $s$ |
| $\sigma$ | – | Trace direction, $\sigma\in\{+1,-1\}$ |
| $h$ | $R_E$ | Integration step size in $s$ |
| $\mathbf{k}_i$ | $R_E$ | Runge–Kutta stage increments (vector-valued) |
| $\mathbf{r}_{n}$ | $R_E$ | Numerical approximation to $\mathbf{r}(s_n)$ |
| $\mathbf{r}_{n+1}$ | $R_E$ | Numerical approximation to $\mathbf{r}(s_n+h)$ |
| $\mathbf{r}_{n+1}^{(5)}$ | $R_E$ | 5th-order RK estimate (accepted solution) |
| $\mathbf{r}_{n+1}^{(4)}$ | $R_E$ | Embedded 4th-order RK estimate (error estimator) |
| $\mathbf{e}_{n+1}$ | $R_E$ | Local truncation error estimate, $\mathbf{e}_{n+1}=\mathbf{r}_{n+1}^{(5)}-\mathbf{r}_{n+1}^{(4)}$ |
| $\|\cdot\|$ | – | Euclidean norm in $\mathbb{R}^3$ |
| $\mathrm{atol}$ | $R_E$ | Absolute tolerance for position error control |
| $\mathrm{rtol}$ | – | Relative tolerance for position error control |
| $\mathrm{err}$ | – | Scalar normalized error metric for step acceptance |
| $p$ | – | Order of embedded estimator (for DOPRI5, $p=4$) |
| $r_{\min}$ | $R_E$ | Inner termination radius (nominally $\approx 1\,R_E$) |
| $r_{\max}$ | $R_E$ | Outer termination radius (nominally $\approx 25\,R_E$) |
| $N_{\max}$ | – | Maximum number of integration steps per trace |
| $B_{\min}$ | nT | Minimum allowed field magnitude for normalization (implementation guard) |
| $\psi$ | rad | Dipole tilt angle (used by field model; Russell, 1971; Hapgood, 1992) |
| $\lambda$ | rad | Geocentric latitude, $\lambda=\arctan2(z,\sqrt{x^2+y^2})$ |
| $\phi$ | rad | GSM longitude, $\phi=\arctan2(y,x)$ |
| $L$ | $R_E$ | Dipole $L$-shell parameter (used only in validation examples) |

### 1.2 Frame and sign conventions

GSM is defined such that:
- $\hat{\mathbf{x}}$ points from Earth to Sun,
- $\hat{\mathbf{z}}$ lies in the plane containing Earth’s dipole axis and $\hat{\mathbf{x}}$ and points northward,
- $\hat{\mathbf{y}}=\hat{\mathbf{z}}\times\hat{\mathbf{x}}$ completes the right-handed triad (Russell, 1971; Hapgood, 1992).

Field line tracing is performed in GSM because Tsyganenko external models are formulated and distributed in GSM (Tsyganenko, 2002), and because magnetopause parameterizations used with Tsyganenko models are typically expressed in solar-wind-aligned frames consistent with GSM usage (Shue et al., 1998).

---

## 2. The field line equation $\dfrac{d\mathbf{r}}{ds}=\hat{\mathbf{B}}$ and its geometric meaning

### 2.1 Field lines as integral curves

A magnetic field line is defined as a curve $\mathbf{r}(s)$ whose tangent vector is everywhere parallel to the magnetic field $\mathbf{B}(\mathbf{r})$. This is expressed by the differential equation
$$
\frac{d\mathbf{r}}{ds} = \hat{\mathbf{B}}(\mathbf{r}) = \frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}.
\tag{1}
$$
**Source:** Tsyganenko (2002), field line usage in magnetospheric modeling; Dormand & Prince (1980), general ODE integration framework (applied here to Eq. (1)).

Equation (1) uses the *unit* field direction $\hat{\mathbf{B}}$ rather than $\mathbf{B}$ itself. This choice makes the parameter $s$ approximately the arc length along the curve in units of $R_E$, because
$$
\left\|\frac{d\mathbf{r}}{ds}\right\| = \|\hat{\mathbf{B}}\| = 1.
\tag{2}
$$
**Source:** Tsyganenko (2002), standard field-line parameterization by arc length; Dormand & Prince (1980), ODE norm interpretation.

Thus, for sufficiently small steps, $\|\mathbf{r}(s+h)-\mathbf{r}(s)\|\approx h$.

### 2.2 Direction ambiguity and bidirectional tracing

Because Eq. (1) uses $\hat{\mathbf{B}}$, reversing the sign yields the same geometric curve traced in the opposite direction:
$$
\frac{d\mathbf{r}}{ds} = -\hat{\mathbf{B}}(\mathbf{r}).
\tag{3}
$$
**Source:** Tsyganenko (2002), field lines as unoriented curves; Dormand & Prince (1980), ODE sign reversal property.

In practice, a tracer often integrates both directions from a seed point $\mathbf{r}_0$ to obtain the full line segment between termination boundaries. We denote the forward direction by $\sigma=+1$ and backward by $\sigma=-1$:
$$
\frac{d\mathbf{r}}{ds} = \sigma\,\hat{\mathbf{B}}(\mathbf{r}), \qquad \sigma\in\{+1,-1\}.
\tag{4}
$$
**Source:** Tsyganenko (2002), bidirectional tracing practice; Dormand & Prince (1980), ODE formulation.

### 2.3 Geometric meaning: tangent field and reparameterization invariance

Let $\gamma$ be a curve in $\mathbb{R}^3$ with a generic parameter $u$ and tangent $d\mathbf{r}/du$. The condition “tangent parallel to $\mathbf{B}$” can be written as
$$
\frac{d\mathbf{r}}{du} = \alpha(u)\,\mathbf{B}(\mathbf{r}(u)),
\tag{5}
$$
for some scalar function $\alpha(u)$ (Tsyganenko, 2002, field line definition; Dormand & Prince, 1980, ODE scaling). Choosing $\alpha(u)=1/\|\mathbf{B}\|$ yields Eq. (1) and makes the parameter distance-like. This reparameterization is numerically advantageous because it avoids extremely small steps in strong-field regions and extremely large steps in weak-field regions when the goal is geometric sampling of the curve (Tsyganenko, 2002).

### 2.4 Physical interpretation and limitations of the geometric parameterization

Field lines are geometric constructs; they are not particle trajectories. In ideal MHD, field lines are “frozen-in” to the plasma, but in empirical models (Tsyganenko, 2002) the field is a static mapping from inputs to $\mathbf{B}(\mathbf{r})$. Therefore, Eq. (1) is used to compute:
- connectivity (e.g., whether a line is closed or open),
- footpoint locations on an inner boundary,
- qualitative topology (tail stretching, cusp access),
- streamline visualization.

However, Eq. (1) does not encode time dependence, drift physics, or reconnection dynamics; those require additional modeling beyond the scope of this tracer (Tsyganenko, 2002; Tsyganenko & Sitnov, 2005).

---

## 3. RK45 (Dormand–Prince) adaptive step-size integration

### 3.1 ODE form for field line tracing

Define the vector field
$$
\mathbf{f}(\mathbf{r}) = \sigma\,\hat{\mathbf{B}}(\mathbf{r}) = \sigma\,\frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}.
\tag{6}
$$
**Source:** Tsyganenko (2002), field line equation; Dormand & Prince (1980), explicit RK method for $\mathbf{r}'=\mathbf{f}(\mathbf{r})$.

Then Eq. (4) becomes the autonomous ODE
$$
\frac{d\mathbf{r}}{ds} = \mathbf{f}(\mathbf{r}).
\tag{7}
$$
**Source:** Dormand & Prince (1980), ODE standard form.

### 3.2 Dormand–Prince 5(4) method: stage equations

Given $\mathbf{r}_n\approx \mathbf{r}(s_n)$ and step size $h$, an explicit Runge–Kutta method computes intermediate stages
$$
\mathbf{k}_i = h\,\mathbf{f}\!\left(\mathbf{r}_n + \sum_{j=1}^{i-1} a_{ij}\mathbf{k}_j\right), \qquad i=1,\dots,7,
\tag{8}
$$
and then forms the next-step estimate
$$
\mathbf{r}_{n+1}^{(5)} = \mathbf{r}_n + \sum_{i=1}^{7} b_i\,\mathbf{k}_i.
\tag{9}
$$
**Source:** Dormand & Prince (1980), explicit RK formulation and DOPRI5 coefficients.

The embedded 4th-order estimate is
$$
\mathbf{r}_{n+1}^{(4)} = \mathbf{r}_n + \sum_{i=1}^{7} b_i^\ast\,\mathbf{k}_i,
\tag{10}
$$
and the local error estimate is
$$
\mathbf{e}_{n+1} = \mathbf{r}_{n+1}^{(5)} - \mathbf{r}_{n+1}^{(4)}.
\tag{11}
$$
**Source:** Dormand & Prince (1980), embedded pair and error estimate.

### 3.3 Butcher tableau (DOPRI5)

The Dormand–Prince 5(4) coefficients are conventionally presented in a Butcher tableau. We reproduce the tableau structure and note that the numerical coefficients must match Dormand & Prince (1980), J. Comput. Appl. Math., 6, 19–26, where the DOPRI5 pair is defined.

For stages $i=1,\dots,7$, define $c_i$ and $a_{ij}$ such that the stage abscissae satisfy $c_i=\sum_{j<i} a_{ij}$. The tableau is:

$$
\begin{array}{c|cccccc}
c_1=0 \\
c_2 & a_{21} \\
c_3 & a_{31} & a_{32} \\
c_4 & a_{41} & a_{42} & a_{43} \\
c_5 & a_{51} & a_{52} & a_{53} & a_{54} \\
c_6 & a_{61} & a_{62} & a_{63} & a_{64} & a_{65} \\
c_7 & a_{71} & a_{72} & a_{73} & a_{74} & a_{75} & a_{76} \\
\hline
 & b_1 & b_2 & b_3 & b_4 & b_5 & b_6 & b_7 \\
 & b_1^\ast & b_2^\ast & b_3^\ast & b_4^\ast & b_5^\ast & b_6^\ast & b_7^\ast \\
\end{array}
\tag{12}
$$

**Source:** Dormand & Prince (1980), DOPRI5 Butcher tableau.

**Repository policy note (coefficients).** This document does **not** inline the numeric values of $(a_{ij},b_i,b_i^\ast,c_i)$ because transcription errors are common and would silently corrupt scientific results. The authoritative coefficients are in Dormand & Prince (1980). Implementations should cross-check against a trusted numerical library or the original paper.

### 3.4 Embedded error estimate and step acceptance/rejection

To decide whether to accept a step, we convert the vector error estimate $\mathbf{e}_{n+1}$ into a scalar normalized error metric. Define a component-wise scaling vector
$$
\mathbf{s} = \mathrm{atol}\,\mathbf{1} + \mathrm{rtol}\,\max\left(|\mathbf{r}_n|,|\mathbf{r}_{n+1}^{(5)}|\right),
\tag{13}
$$
where the absolute value and max are applied component-wise and $\mathbf{1}=(1,1,1)$. Then define
$$
\mathrm{err} = \sqrt{\frac{1}{3}\sum_{\ell\in\{x,y,z\}}\left(\frac{e_{n+1,\ell}}{s_\ell}\right)^2 }.
\tag{14}
$$
**Source:** Dormand & Prince (1980), embedded error control strategy for adaptive RK pairs (normalized error); see also standard practice in RK45 implementations derived from Dormand & Prince (1980).

A step is **accepted** if $\mathrm{err}\le 1$ and **rejected** otherwise. Upon rejection, the step is retried with a smaller $h$ (Dormand & Prince, 1980).

### 3.5 Step-size update law

Let $p$ be the order of the embedded estimator used for error control. For DOPRI5, the accepted solution is order 5, and the embedded estimate is order 4; the local error behaves as $\|\mathbf{e}\|=O(h^{p+1})$ with $p=4$ (Dormand & Prince, 1980). A standard step-size controller is
$$
h_{\text{new}} = h \cdot \mathrm{safety}\cdot \mathrm{err}^{-1/(p+1)},
\tag{15}
$$
with $\mathrm{safety}\in(0,1)$ (Dormand & Prince, 1980). In practice, $h_{\text{new}}$ is also clamped to a growth/shrink range to avoid oscillatory behavior:
$$
h_{\text{new}} = h \cdot \mathrm{clip}\!\left(\mathrm{safety}\cdot \mathrm{err}^{-1/(p+1)},\, f_{\min},\, f_{\max}\right).
\tag{16}
$$
**Source:** Dormand & Prince (1980), adaptive step-size control for embedded RK pairs.

**Implementation note (units).** Because $h$ is in $R_E$ (distance-like), the tolerances $\mathrm{atol}$ and $\mathrm{rtol}$ in Eq. (13) should be chosen to reflect desired geometric accuracy (e.g., sub-kilometer to tens-of-kilometers equivalent in $R_E$), not time accuracy (Tsyganenko, 2002).

### 3.6 Dense output (optional) and geometric sampling

Dormand–Prince methods are often paired with a “dense output” interpolant that provides $\mathbf{r}(s)$ within a step without additional field evaluations (Dormand & Prince, 1980). Dense output is useful when the visualization requires approximately uniform arc-length sampling even when adaptive steps vary. If dense output is used, the interpolant coefficients must be taken from Dormand & Prince (1980) to preserve the method’s order.

**Repository policy note.** If dense output is implemented, its coefficients should be sourced directly from Dormand & Prince (1980) and verified against a reference implementation; this document does not reproduce those coefficients to avoid transcription errors.

---

## 4. Error control strategy: per-step vs accumulated

### 4.1 Local (per-step) error control

The RK45 controller described by Eqs. (13)–(16) is a **local truncation error** controller: it attempts to keep the estimated error of each accepted step below the tolerance envelope (Dormand & Prince, 1980). The accepted solution $\mathbf{r}_{n+1}^{(5)}$ is then used as the initial condition for the next step.

For field line tracing, local control is typically sufficient for:
- stable integration through regions of varying curvature,
- avoiding overshoot of boundaries (inner/outer termination),
- producing visually smooth lines with controlled geometric deviation.

This is consistent with the use of empirical magnetospheric fields as smooth vector fields for geometric integration (Tsyganenko, 2002).

### 4.2 Global (accumulated) error and why it matters

Even if each step satisfies $\mathrm{err}\le 1$, the **global error** after many steps can accumulate. For an order-$q$ method, global error typically scales like $O(h^q)$ under smoothness assumptions (Dormand & Prince, 1980). In long traces (e.g., from dayside to far tail), the number of steps can be large, and accumulated error can shift:
- the computed footpoint latitude/longitude on the inner boundary,
- the classification of a line as “closed” vs “open” if the termination is sensitive.

In magnetospheric applications, this matters because topology boundaries (e.g., separatrix-like regions near cusps) can be sensitive to small perturbations (Tsyganenko, 2002).

### 4.3 Practical strategy: local control + diagnostic global checks

A pragmatic approach for this repository is:
1. Use local control (Eqs. (13)–(16)) as the primary mechanism (Dormand & Prince, 1980).
2. Add **diagnostic global checks** that are physically motivated and inexpensive:
   - **Reversibility check:** trace forward from seed to termination, then trace backward from the termination point with $\sigma\to -\sigma$ and compare to the original path (geometric consistency; Dormand & Prince, 1980).
   - **Dipole invariants in validation mode:** in a pure dipole field, the $L$-shell should be constant along a line (see Section 8; standard dipole field-line property used widely in geomagnetism; see Alken et al., 2021 for internal field context and Tsyganenko, 2002 for magnetospheric usage).

These checks do not replace rigorous global error bounds, but they provide actionable verification signals for implementation and GPU parallelization correctness.

### 4.4 Tolerance selection in $R_E$ units

Because the state variable is position in $R_E$, the tolerances in Eq. (13) should be interpreted as geometric tolerances. A typical choice is:
- $\mathrm{atol}$: sets an absolute spatial error floor (in $R_E$),
- $\mathrm{rtol}$: scales error with the magnitude of $\mathbf{r}$.

**Limitation (no numeric recommendation here).** This document does not prescribe numeric values for $\mathrm{atol}$ and $\mathrm{rtol}$ because appropriate values depend on the intended use (interactive visualization vs quantitative footpoint mapping) and on the field model’s smoothness and evaluation noise. Users should calibrate tolerances against the verification tests in Section 8 and the corresponding report [Verification](../verification/field_line_tracing_verification.md) (forthcoming), following the general adaptive RK guidance in Dormand & Prince (1980).

---

## 5. Termination criteria

Field line tracing is an initial value problem with **event-like termination** when the trajectory intersects a boundary or exceeds a domain. In this repository, termination is defined by three primary criteria.

### 5.1 Inner boundary: “ionosphere” at $r=r_{\min}$

Define the inner boundary as the sphere
$$
r(\mathbf{r}) = \|\mathbf{r}\| = r_{\min}.
\tag{17}
$$
**Source:** Tsyganenko (2002), common practice of terminating field lines at a spherical inner boundary for mapping/visualization.

A trace terminates when $r\le r_{\min}$. Because adaptive steps can overshoot, a robust implementation should:
- detect sign change of $g(s)=r(s)-r_{\min}$ across a step,
- optionally apply a short bisection or secant refinement using dense output or substepping to place the endpoint near the boundary.

**Source:** Dormand & Prince (1980), event handling is not the focus but step subdivision is consistent with adaptive RK; Tsyganenko (2002), practical field-line termination.

### 5.2 Outer boundary: $r=r_{\max}$

Define the outer boundary as
$$
r(\mathbf{r}) = \|\mathbf{r}\| = r_{\max}.
\tag{18}
$$
**Source:** Tsyganenko (2002), magnetospheric modeling domains often impose an outer cutoff for tracing.

A trace terminates when $r\ge r_{\max}$. The choice $r_{\max}\approx 25\,R_E$ is a pragmatic visualization domain consistent with typical near-Earth magnetospheric studies; it is not a physical boundary like the magnetopause (Shue et al., 1998). If magnetopause intersection is required, it should be treated as a separate termination surface using a magnetopause model (e.g., Shue et al., 1998) and is documented in the external-field theory context [Tsyganenko Models](./tsyganenko_models.md).

### 5.3 Maximum steps and stagnation guards

To prevent infinite loops in pathological cases (e.g., near nulls or numerical stagnation), impose a maximum number of accepted steps:
$$
n \le N_{\max}.
\tag{19}
$$
**Source:** Dormand & Prince (1980), practical adaptive integration requires safeguards; Tsyganenko (2002), field-line tracing in complex fields.

Additionally, because Eq. (1) requires normalization by $B=\|\mathbf{B}\|$, the tracer should guard against extremely small $B$:
$$
B(\mathbf{r}) \ge B_{\min}.
\tag{20}
$$
**Source:** Tsyganenko (2002), empirical fields can have weak-field regions; Dormand & Prince (1980), ODE right-hand side must be well-defined.

If $B<B_{\min}$, the direction $\hat{\mathbf{B}}$ becomes ill-conditioned and the trace should terminate with a diagnostic status (e.g., “weak field / normalization failure”). This is particularly relevant for GPU batch tracing where a small subset of lines may encounter problematic regions.

---

## 6. Seed point generation strategies

Field line tracing is only as informative as the seed distribution. Seed strategies should be chosen to match the scientific question (topology mapping, cusp access, tail stretching) and the computational budget (GPU batch size).

### 6.1 Equatorial grid seeds (GSM $z=0$ plane)

A common strategy is to seed points in the GSM equatorial plane ($z=0$) on a polar grid in $(\rho,\phi)$ where $\rho=\sqrt{x^2+y^2}$:
$$
\mathbf{r}_0(\rho,\phi) = (\rho\cos\phi,\ \rho\sin\phi,\ 0).
\tag{21}
$$
**Source:** Tsyganenko (2002), equatorial seeding is common for magnetospheric topology visualization.

This strategy is useful for:
- mapping closed vs open field lines as a function of equatorial distance,
- visualizing ring current and tail stretching effects (Tsyganenko, 2002).

**Implementation note.** Because GSM $\hat{\mathbf{x}}$ is sunward, one may restrict $\phi$ to a dayside sector for cusp studies or include full $[0,2\pi)$ for global topology.

### 6.2 Latitude shells on an inner sphere

To map ionospheric footpoints or to visualize auroral oval connectivity, seed points on a sphere of radius $r_s$ (often $r_s=r_{\min}$ or slightly above) using latitude $\lambda$ and longitude $\phi$:
$$
\mathbf{r}_0(\lambda,\phi) = r_s(\cos\lambda\cos\phi,\ \cos\lambda\sin\phi,\ \sin\lambda).
\tag{22}
$$
**Source:** Tsyganenko (2002), field-line mapping to an inner boundary; Russell (1971) and Hapgood (1992) for GSM coordinate context.

This strategy supports:
- mapping conjugate points (trace both directions from a seed near the ionosphere),
- constructing “latitude shells” by fixing $\lambda$ and varying $\phi$.

### 6.3 Hybrid strategies: targeted seeding near boundaries

Empirical models often exhibit sharp topology transitions near cusps and near the last closed field line. Efficient sampling can be achieved by:
- coarse global seeding,
- followed by adaptive refinement in regions where termination classification changes.

While this resembles adaptive mesh refinement, the simplest approach is to:
1. classify each seed’s trace outcome (closed/open/escaped/failed),
2. refine seeds in cells where neighboring outcomes differ.

**Source:** Tsyganenko (2002), topology sensitivity motivates targeted sampling; Dormand & Prince (1980), adaptive ideas in numerical methods (conceptual).

### 6.4 Seed generation and coordinate transforms

If seeds are specified in GEO or SM coordinates (common for ionospheric grids), they must be rotated into GSM using time-dependent transforms (Hapgood, 1992; Russell, 1971). The transform theory and implementation are outside this document; see [IGRF Theory](./igrf.md) for the GEO↔GSM context and the repository’s coordinate transform verification reports (e.g., [Verification](../verification/coords_dipole_tilt_verification.md)).

---

## 7. GPU parallelization: each field line is independent

### 7.1 Embarrassingly parallel structure

Each field line trace is an independent initial value problem:
$$
\frac{d\mathbf{r}^{(m)}}{ds} = \mathbf{f}(\mathbf{r}^{(m)}), \qquad \mathbf{r}^{(m)}(0)=\mathbf{r}_0^{(m)}, \qquad m=1,\dots,M,
\tag{23}
$$
where $M$ is the number of seeds.  
**Source:** Dormand & Prince (1980), independent ODE solves; Tsyganenko (2002), field-line tracing as repeated integration.

This independence makes the problem **embarrassingly parallel**: the dominant cost is evaluating $\mathbf{B}(\mathbf{r})$ at many points, which is well-suited to GPU tensor operations.

### 7.2 Batched RK stages as tensor operations

In a GPU implementation, represent the active line tips as a tensor $\mathbf{R}\in\mathbb{R}^{M\times 3}$. A single RK stage evaluation computes
$$
\mathbf{K}_i = h\,\mathbf{F}\!\left(\mathbf{R} + \sum_{j<i} a_{ij}\mathbf{K}_j\right),
\tag{24}
$$
where $\mathbf{F}$ applies $\mathbf{f}$ row-wise to all $M$ positions.  
**Source:** Dormand & Prince (1980), stage structure; Tsyganenko (2002), repeated field evaluation.

The key GPU optimization is to evaluate $\mathbf{B}$ for all active lines in one batched call, minimizing kernel launch overhead and maximizing memory coalescing.

### 7.3 Divergence due to adaptive step sizes

Adaptive RK introduces a challenge: different lines prefer different step sizes. Two common strategies are:

1. **Synchronous stepping with per-line masks.** Maintain a per-line $h_m$ and accept/reject per line. At each global iteration, compute stages for all active lines, then update only those that accept; rejected lines keep their state and reduce $h_m$. This introduces branch/mask divergence but preserves adaptivity.

2. **Bucketed stepping.** Quantize $h$ into a small set of bins and group lines by bin. Each bin advances synchronously. This reduces divergence at the cost of slightly less optimal step sizes.

**Source:** Dormand & Prince (1980), adaptive step acceptance/rejection; Tsyganenko (2002), practical need for robust tracing across diverse regions.

This document does not mandate a specific strategy; the implementation doc [Tracer Implementation](../impl/tracer.md) (forthcoming) should specify the chosen approach and its performance tradeoffs.

### 7.4 Memory layout and output representation

For visualization, each field line is typically stored as a polyline with $N_m$ vertices. On GPU, variable-length outputs are inconvenient. Common approaches include:
- fixed maximum vertices per line with a per-line length counter,
- or streaming output to a compacted buffer using prefix sums.

**Source:** GPU programming practice (implementation-level); the mathematical requirement is simply to record $\mathbf{r}_n$ at accepted steps (Dormand & Prince, 1980).

Because this repository targets research-grade reproducibility, the output should also include per-line metadata:
- termination status (inner/outer/max-steps/weak-field),
- number of accepted steps,
- final $r$ and optionally final $\mathbf{B}$ magnitude.

---

## 8. Conservation tests and verification: closed dipole field lines

This section describes physically motivated tests that should be used to verify the tracer independent of the full Tsyganenko field complexity. The corresponding verification report is [Verification](../verification/field_line_tracing_verification.md) (forthcoming).

### 8.1 Why dipole tests are essential

Empirical Tsyganenko fields are complex superpositions of current systems (Tsyganenko, 2002). Debugging a tracer directly in such a field is difficult because:
- there is no simple analytic ground truth for most lines,
- topology can change with parameters,
- numerical issues may be masked by model complexity.

A pure dipole field provides a controlled environment with known qualitative behavior (closed lines) and known invariants used widely in geomagnetism (Alken et al., 2021 provides internal-field context; Tsyganenko, 2002 discusses internal+external usage).

### 8.2 Dipole field line invariant ($L$-shell) as a conservation check

For an ideal centered dipole, field lines satisfy a relation between radial distance $r$ and magnetic latitude $\lambda$ of the form
$$
r = L\cos^2\lambda,
\tag{25}
$$
where $L$ is constant along a given field line (standard dipole field-line equation; see geomagnetism references associated with internal field modeling; Alken et al., 2021 provides the internal-field framework in which dipole is the leading term).  
**Source:** This relation is a standard result for a dipole field line; in the context of this repository, it is used as a validation identity consistent with internal-field theory (Alken et al., 2021) and field-line tracing practice (Tsyganenko, 2002). For a derivation, consult a standard geomagnetism text; this document does not reproduce it as it is not explicitly given in the required citation pool.

From Eq. (25), define an estimated $L$ along a numerically traced line:
$$
L_{\text{est}}(s) = \frac{r(s)}{\cos^2\lambda(s)}.
\tag{26}
$$
**Source:** Derived directly from Eq. (25) (standard dipole identity; see note above).

A tracer in a dipole field should keep $L_{\text{est}}$ approximately constant along the line, with deviations controlled by the RK tolerances. This is a strong test because it probes accumulated error and geometric fidelity.

**Limitation.** Near the magnetic poles, $\cos\lambda\to 0$ and Eq. (26) becomes ill-conditioned; validation should avoid points extremely close to $\lambda=\pm\pi/2$.

### 8.3 Closed-line behavior and termination consistency

In a pure dipole field, field lines seeded at moderate radii should be closed and intersect the inner boundary in both hemispheres. A bidirectional trace from an equatorial seed should:
- terminate at $r=r_{\min}$ in both directions,
- produce conjugate footpoints symmetric in latitude for a centered dipole.

**Source:** Dipole symmetry is standard; in repository context, this is consistent with internal-field modeling (Alken et al., 2021) and field-line tracing usage (Tsyganenko, 2002).

### 8.4 Step-size adaptation sanity checks

In a smooth dipole field, curvature increases near Earth (stronger field gradients), so an adaptive integrator should typically reduce $h$ as $r$ decreases. This can be checked by recording $h_n$ vs $r_n$ and verifying a monotonic trend in typical traces.

**Source:** Dormand & Prince (1980), adaptive step-size responds to local truncation error; Tsyganenko (2002), near-Earth region has stronger gradients in internal field.

### 8.5 Regression tests for GPU vs CPU parity

Because GPU tracing uses batched tensor operations and masking, it is prone to subtle bugs (e.g., incorrect masking on rejection). A robust verification plan should include:
- CPU reference tracing for a small set of seeds,
- GPU tracing for the same seeds,
- comparison of termination status and endpoint locations within tolerance.

**Source:** Dormand & Prince (1980), deterministic RK method; Tsyganenko (2002), field-line tracing as a deterministic geometric computation given $\mathbf{B}(\mathbf{r})$.

---

## 9. Validation

This section describes how a reader or developer should validate that the tracer theory is correctly implemented in this repository.

1. **Theory-to-implementation consistency.** Confirm that the implementation integrates Eq. (7) with $\mathbf{f}$ defined by Eq. (6), not $\mathbf{B}$ directly (Tsyganenko, 2002). Confirm that the adaptive controller uses an embedded RK pair consistent with Dormand & Prince (1980).

2. **Coefficient provenance.** Confirm that the DOPRI5 coefficients used in code are sourced from Dormand & Prince (1980) (or a trusted library that explicitly states it implements DOPRI5) and are not hand-transcribed without verification.

3. **Dipole conservation test.** Run the dipole-only verification described in Section 8:
   - check that lines are closed (terminate at $r_{\min}$ in both directions),
   - check that $L_{\text{est}}$ from Eq. (26) is approximately constant along the line,
   - check that CPU and GPU results match within tolerance.

4. **Cross-model sanity.** With the full field $\mathbf{B}=\mathbf{B}_{\text{IGRF}}+\mathbf{B}_{\text{ext}}$ (Alken et al., 2021; Tsyganenko, 2002), verify that:
   - dayside lines near Earth are typically closed under quiet conditions,
   - tailward seeds can escape to $r_{\max}$ under disturbed conditions,
   - results are qualitatively consistent with Tsyganenko (2002) model behavior.

**Verification report link.** The concrete test cases, seed sets, and numerical tolerances should be documented in [Verification](../verification/field_line_tracing_verification.md) (forthcoming).

---

## 10. Bibliography

- Alken, P., et al. (2021). *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (IGRF internal field context and conventions.)
- Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge–Kutta formulae.* Journal of Computational and Applied Mathematics, 6, 19–26. (DOPRI5 RK45 method, Butcher tableau, adaptive error control.)
- Hapgood, M. A. (1992). *Space physics coordinate transformations: A user guide.* Planetary and Space Science, 40(5), 711–717. (Coordinate transform conventions relevant to GSM usage.)
- Russell, C. T. (1971). *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (Definition of GSM and related frames.)
- Shue, J.-H., et al. (1998). *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Magnetopause surface used for context/termination in external-field modeling.)
- Tsyganenko, N. A. (1989). *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (Tail warping context; relevant to field-line topology.)
- Tsyganenko, N. A. (1995). *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (External field context; confinement and boundary relevance.)
- Tsyganenko, N. A. (2002). *A model of the near magnetosphere with a dawn-dusk asymmetry 1. Mathematical structure.* Journal of Geophysical Research, 107(A8). (Model-family context and field-line tracing usage in empirical magnetospheric modeling.)
- Tsyganenko, N. A., & Sitnov, M. I. (2005). *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (Time-dependent storm context; limitations of static tracing.)

---

## Related Documents

**Documents referenced by this document:**
- [Project Specification](../../project_spec.md)
- [IGRF Theory](./igrf.md)
- [Tsyganenko Models](./tsyganenko_models.md)
- [Verification](../verification/field_line_tracing_verification.md) (forthcoming)
- [Tracer Implementation](../impl/tracer.md) (forthcoming)
- [Coords Dipole Tilt Verification](../verification/coords_dipole_tilt_verification.md)

**Documents that depend on this document (expected):**
- [Tracer Implementation](../impl/tracer.md) (forthcoming)
- [Field Line Tracing Verification](../verification/field_line_tracing_verification.md) (forthcoming)
- Web visualization documentation describing streamline rendering and sampling (expected at `docs/impl/web_streamlines.md`) (forthcoming)
- Any Tsyganenko model implementation docs that discuss tracing workflows (e.g., `docs/impl/t96.md`) (forthcoming)
