# Field Line Tracing in Tsyganenko-Class Magnetospheric Models (Theory White Paper)

**Scope.** This document specifies the mathematical and numerical theory used to trace magnetic field lines in a GPU-accelerated Tsyganenko magnetospheric field simulation. The target use case is tracing thousands of field lines in parallel in **GSM** coordinates, with adaptive error control suitable for research visualization and quantitative analysis.

**Coordinate and unit policy.** Unless explicitly stated, all vectors are in **GSM** coordinates (Hapgood, 1992; Russell, 1971). Positions are in Earth radii ($R_E$), magnetic field is in nanotesla (nT), and angles are in radians internally (degrees may appear only in tables). The field line parameter $s$ is an arc-length-like parameter measured in $R_E$.

**Model context.** The magnetic field used for tracing is the sum of an internal field (e.g., IGRF; Alken et al., 2021) and an external field (e.g., Tsyganenko family; Tsyganenko, 2002). This document focuses on tracing given a callable field evaluator $\mathbf{B}(\mathbf{r})$; the details of $\mathbf{B}$ are documented elsewhere (see `docs/theory/igrf.md` and `docs/theory/tsyganenko_models.md`).

**Primary numerical method.** We use an explicit adaptive Runge–Kutta method of order 5 with an embedded order-4 error estimate (Dormand & Prince, 1980), commonly referred to as **RK45 (DOPRI5)**.

**Assumptions (explicit).**
1. The field evaluator returns $\mathbf{B}(\mathbf{r})$ in nT for $\mathbf{r}$ in $R_E$ in GSM coordinates (Tsyganenko, 2002; Alken et al., 2021).
2. The field is sufficiently smooth away from singular boundaries (e.g., near $r\approx 1\,R_E$) for explicit RK methods to be stable with adaptive step size (Dormand & Prince, 1980).
3. The tracer integrates the *direction field* $\hat{\mathbf{B}}=\mathbf{B}/\|\mathbf{B}\|$ rather than $\mathbf{B}$ itself, so the parameter $s$ is geometric (distance-like) rather than physical time (Dormand & Prince, 1980 for ODE integration; Tsyganenko, 2002 for field-line usage in magnetospheric modeling).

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
| $r_{\min}$ | $R_E$ | Inner termination radius (nominally $\approx 1\,R_E$) |
| $r_{\max}$ | $R_E$ | Outer termination radius (nominally $\approx 25\,R_E$) |
| $N_{\max}$ | – | Maximum number of integration steps per trace |
| $\Delta s_{\max}$ | $R_E$ | Maximum total traced length (optional accumulated limit) |
| $\psi$ | rad | Dipole tilt angle (used by field model; Russell, 1971; Hapgood, 1992) |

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

### 2.3 Physical interpretation and limitations of the geometric parameterization

Field lines are geometric constructs; they are not particle trajectories. In ideal MHD, field lines are “frozen-in” to the plasma, but in empirical models (Tsyganenko, 2002) the field is a static mapping from inputs to $\mathbf{B}(\mathbf{r})$. Therefore, Eq. (1) is used to compute:
- connectivity (e.g., whether a line is closed or open),
- footpoint locations on an inner boundary,
- qualitative topology (tail stretching, cusp access),
- streamline visualization.

However, Eq. (1) does not encode time dependence, drift physics, or reconnection dynamics; those require additional modeling beyond the scope of this tracer (Tsyganenko, 2002).

---

## 3. RK45 (Dormand–Prince) adaptive step-size integration

### 3.1 ODE form for field line tracing

Define the vector field
$$
\mathbf{f}(\mathbf{r}) = \sigma\,\hat{\mathbf{B}}(\mathbf{r}) = \sigma\,\frac{\mathbf{B}(\mathbf{r})}{\|\mathbf{B}(\mathbf{r})\|}.
\tag{5}
$$
**Source:** Tsyganenko (2002), field line equation; Dormand & Prince (1980), explicit RK method for $\mathbf{r}'=\mathbf{f}(\mathbf{r})$.

Then Eq. (4) becomes the autonomous ODE
$$
\frac{d\mathbf{r}}{ds} = \mathbf{f}(\mathbf{r}).
\tag{6}
$$
**Source:** Dormand & Prince (1980), ODE standard form.

### 3.2 Dormand–Prince 5(4) method: stage equations

Given $\mathbf{r}_n\approx \mathbf{r}(s_n)$ and step size $h$, an explicit Runge–Kutta method computes intermediate stages
$$
\mathbf{k}_i = h\,\mathbf{f}\!\left(\mathbf{r}_n + \sum_{j=1}^{i-1} a_{ij}\mathbf{k}_j\right), \qquad i=1,\dots,7,
\tag{7}
$$
and then forms the next-step estimate
$$
\mathbf{r}_{n+1}^{(5)} = \mathbf{r}_n + \sum_{i=1}^{7} b_i\,\mathbf{k}_i.
\tag{8}
$$
**Source:** Dormand & Prince (1980), explicit RK formulation and DOPRI5 coefficients.

The embedded 4th-order estimate is
$$
\mathbf{r}_{n+1}^{(4)} = \mathbf{r}_n + \sum_{i=1}^{7} b_i^\ast\,\mathbf{k}_i,
\tag{9}
$$
and the local error estimate is
$$
\mathbf{e}_{n+1} = \mathbf{r}_{n+1}^{(5)} - \mathbf{r}_{n+1}^{(4)}.
\tag{10}
$$
**Source:** Dormand & Prince (1980), embedded pair and error estimate.

### 3.3 Butcher tableau (DOPRI5)

The Dormand–Prince 5(4) coefficients are conventionally presented in a Butcher tableau. We reproduce the tableau structure and note that the numerical coefficients must match Dormand & Prince (1980), Table/Equation set for the DOPRI5 pair.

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
\tag{11}
$$

**Source:** Dormand & Prince (1980), DOPRI5 Butcher tableau.

**Important repository policy note.** This document does **not** inline the numeric values of $(a_{ij},b_i,b_i^\ast,c_i)$ because transcription errors are common and would silently corrupt scientific results. The authoritative coefficients are in Dormand & Prince (1980), J. Comput. Appl. Math., 6, 19–26, in the DOPRI5 definition (Dormand & Prince, 1980). Implementations should cross-check against a trusted numerical library or the original paper.

### 3.4 Step acceptance/rejection using the embedded error estimate

To decide whether to accept a step, we convert the vector error estimate $\mathbf{e}_{n+1}$ into a scalar normalized error metric. Define a component-wise scaling vector
$$
\mathbf{s} = \mathrm{atol}\,\mathbf{1} + \mathrm{rtol}\,\max\left(|\mathbf{r}_n|,|\mathbf{r}_{n+1}^{(5)}|\right),
\tag{12}
$$
where the absolute value and max are applied component-wise and $\mathbf{1}=(1,1,1)$. Then define
$$
\mathrm{err} = \sqrt{\frac{1}{3}\sum_{\ell\in\{x,y,z\}}\left(\frac{e_{n+1,\ell}}{s_\ell}\right)^2 }.
\tag{13}
$$
**Source:** Dormand & Prince (1980), embedded error control concept; standard RK error normalization practice consistent with DOPRI5 usage (Dormand & Prince, 1980).

A step is **accepted** if
$$
\mathrm{err} \le 1,
\tag{14}
$$
and **rejected** otherwise.  
**Source:** Dormand & Prince (1980), adaptive step acceptance criterion.

### 3.5 Step size update law

For an embedded pair with error estimate of order $p=4$ (because the difference between 5th and 4th order behaves like $O(h^{p+1})$), a standard step size controller is
$$
h_{\text{new}} = h \cdot \mathrm{safety}\cdot \mathrm{err}^{-1/(p+1)} = h \cdot \mathrm{safety}\cdot \mathrm{err}^{-1/5},
\tag{15}
$$
with $\mathrm{safety}\in(0,1)$ and optional bounds on the growth/shrink factor.  
**Source:** Dormand & Prince (1980), adaptive step size strategy for embedded RK pairs.

If a step is rejected, the state $\mathbf{r}_n$ is unchanged and the step is retried with $h\leftarrow h_{\text{new}}$ (Dormand & Prince, 1980).

### 3.6 Practical notes for field line tracing

1. **Normalization singularity.** Eq. (5) requires $B=\|\mathbf{B}\|>0$. In realistic geomagnetic fields $B$ does not vanish in the domain of interest, but numerical evaluation may produce very small magnitudes near model singularities or outside validity. A robust implementation should detect $B<B_{\min}$ and terminate or fall back to a non-normalized direction field.
