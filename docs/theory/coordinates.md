# Coordinate Frames for Tsyganenko-Class Magnetospheric Field Modeling (GEO, GSE, GSM, SM)

**Scope.** This white paper defines the geocentric coordinate frames used in this repository—**GEO**, **GSE**, **GSM**, and **SM**—and specifies the **rotation matrices** used to transform vectors between them. The intended use is GPU-accelerated evaluation of Tsyganenko external field models and IGRF internal field models, with all physics computations performed primarily in **GSM** coordinates (Russell, 1971; Hapgood, 1992). This document is written to be implementation-oriented while remaining research-grade and traceable to canonical sources.

**Coordinate and unit policy.** Unless explicitly stated:
- Vectors are expressed in **Cartesian** coordinates.
- Distances are in Earth radii ($R_E$).
- Magnetic field is in nanotesla (nT).
- Angles are in radians internally (degrees may appear only in tables).
- The primary working frame for magnetospheric physics is **GSM** (Russell, 1971; Hapgood, 1992).

**Assumptions (explicit).**
1. We treat Earth as a rigid body with a well-defined Earth-fixed geographic frame (GEO) and ignore polar motion and sub-daily Earth orientation corrections unless explicitly included via an external Earth orientation parameter (EOP) pipeline. Hapgood (1992) discusses the idealized transforms used in space physics; high-precision geodesy is out of scope here.
2. We use the **centered dipole axis** (geodipole) as the magnetic axis for GSM/SM definitions, consistent with Russell (1971) and Hapgood (1992). If a higher-order IGRF-derived dipole is used, the dipole axis must be computed from IGRF Gauss coefficients (Alken et al., 2021); this document does not reproduce those coefficients.
3. We use the Sun direction derived from standard solar ephemeris approximations as in Hapgood (1992). If higher-precision ephemerides (e.g., JPL DE) are required, they must be integrated consistently; this document does not invent an ephemeris API.

**Repository cross-references.**
- Internal field (IGRF) theory: `docs/theory/igrf.md` (Alken et al., 2021).
- External field models (Tsyganenko family) theory: `docs/theory/tsyganenko_models.md` (Tsyganenko, 1995; Shue et al., 1998).
- Field line tracing theory (uses GSM): `docs/theory/field_line_tracing.md`.

---

## 1. Notation

### 1.1 Notation table

| Symbol | Units | Definition |
|---|---:|---|
| $\mathbf{v}$ | varies | A generic 3-vector (position, field, etc.) |
| $\mathbf{v}^{A}$ | varies | Components of $\mathbf{v}$ expressed in frame $A$ |
| $\mathbf{R}_{A\leftarrow B}$ | – | Rotation matrix mapping components from frame $B$ to frame $A$: $\mathbf{v}^{A}=\mathbf{R}_{A\leftarrow B}\mathbf{v}^{B}$ |
| $\hat{\mathbf{x}}_A,\hat{\mathbf{y}}_A,\hat{\mathbf{z}}_A$ | – | Unit basis vectors of frame $A$ |
| $\mathrm{UT}$ | s or date-time | Universal Time (UTC used operationally; UT1 differences ignored unless EOP applied) |
| $t$ | – | Time argument (typically UTC date-time) |
| $\lambda_\odot(t)$ | rad | Apparent ecliptic longitude of the Sun (geocentric) |
| $\epsilon(t)$ | rad | Obliquity of the ecliptic (Earth’s axial tilt) |
| $\alpha_\odot(t)$ | rad | Sun right ascension (geocentric) |
| $\delta_\odot(t)$ | rad | Sun declination (geocentric) |
| $\hat{\mathbf{s}}$ | – | Unit vector from Earth to Sun (geocentric) |
| $\hat{\mathbf{m}}$ | – | Unit vector along Earth’s centered dipole axis (northward) |
| $\psi(t)$ | rad | Dipole tilt angle (GSM), range approximately $\pm 34.5^\circ$ (Russell, 1971; Hapgood, 1992) |
| $\mathbf{R}_x(\theta)$ | – | Right-handed rotation about $x$ by angle $\theta$ |
| $\mathbf{R}_y(\theta)$ | – | Right-handed rotation about $y$ by angle $\theta$ |
| $\mathbf{R}_z(\theta)$ | – | Right-handed rotation about $z$ by angle $\theta$ |
| GEO | – | Geocentric geographic (Earth-fixed) frame |
| GSE | – | Geocentric solar ecliptic frame |
| GSM | – | Geocentric solar magnetospheric frame |
| SM | – | Solar magnetic frame |

### 1.2 Rotation convention and right-handedness

We use **active rotations on components** via a matrix $\mathbf{R}_{A\leftarrow B}$ such that
$$
\mathbf{v}^{A}=\mathbf{R}_{A\leftarrow B}\,\mathbf{v}^{B}.
\tag{1}
$$
**Source:** Hapgood (1992), coordinate transform formalism (see Hapgood, 1992, equations defining rotation matrices and their composition).

All frames are **right-handed**:
$$
\hat{\mathbf{x}}_A \times \hat{\mathbf{y}}_A = \hat{\mathbf{z}}_A.
\tag{2}
$$
**Source:** Russell (1971), frame definitions; Hapgood (1992), right-handed triads for geocentric solar-magnetospheric frames.

### 1.3 Elementary rotation matrices

Define the standard right-handed rotations (Hapgood, 1992, rotation-matrix conventions). For an angle $\theta$:

Rotation about $x$:
$$
\mathbf{R}_x(\theta)=
\begin{bmatrix}
1 & 0 & 0\\
0 & \cos\theta & -\sin\theta\\
0 & \sin\theta & \cos\theta
\end{bmatrix}.
\tag{3}
$$
**Source:** Hapgood (1992), rotation matrix definitions (see Hapgood, 1992, equations for elementary rotations).

Rotation about $y$:
$$
\mathbf{R}_y(\theta)=
\begin{bmatrix}
\cos\theta & 0 & \sin\theta\\
0 & 1 & 0\\
-\sin\theta & 0 & \cos\theta
\end{bmatrix}.
\tag{4}
$$
**Source:** Hapgood (1992), rotation matrix definitions.

Rotation about $z$:
$$
\mathbf{R}_z(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta & 0\\
\sin\theta & \cos\theta & 0\\
0 & 0 & 1
\end{bmatrix}.
\tag{5}
$$
**Source:** Hapgood (1992), rotation matrix definitions.

These matrices are used as building blocks for the frame transforms below, consistent with Hapgood (1992).

---

## 2. GEO (Geocentric Geographic) frame definition

### 2.1 Physical meaning

The **GEO** frame is an Earth-fixed geocentric frame tied to Earth’s rotation axis and prime meridian. It is the natural frame for:
- IGRF evaluation (internal field coefficients are defined in an Earth-fixed frame; Alken et al., 2021),
- mapping to geographic latitude/longitude,
- interfacing with ground-based indices and observatory data.

Hapgood (1992) uses a geocentric Earth-fixed frame as the starting point for transformations to solar-wind-aligned frames.

### 2.2 Axes

Let GEO be defined by the orthonormal basis $(\hat{\mathbf{x}}_{\mathrm{GEO}},\hat{\mathbf{y}}_{\mathrm{GEO}},\hat{\mathbf{z}}_{\mathrm{GEO}})$:
- $\hat{\mathbf{z}}_{\mathrm{GEO}}$ points along Earth’s rotation axis toward the North geographic pole.
- $\hat{\mathbf{x}}_{\mathrm{GEO}}$ points from Earth center to the intersection of the equator and the Greenwich meridian (longitude $0^\circ$).
- $\hat{\mathbf{y}}_{\mathrm{GEO}}=\hat{\mathbf{z}}_{\mathrm{GEO}}\times \hat{\mathbf{x}}_{\mathrm{GEO}}$ completes the right-handed triad.

This is consistent with the Earth-fixed geocentric frame used in Hapgood (1992) for space-physics coordinate transforms.

### 2.3 Time dependence

GEO rotates with Earth. Therefore, any transform from GEO to an inertial or Sun-referenced frame depends on UT through the Earth rotation angle (Greenwich sidereal time in many formulations). Hapgood (1992) provides the standard approach for incorporating Earth rotation into the chain of transforms.

> Limitation: This document does not include polar motion, nutation, or UT1–UTC corrections. Hapgood (1992) discusses the level of approximation typical in magnetospheric applications; for sub-arcminute accuracy, an EOP-aware pipeline is required.

---

## 3. GSE (Geocentric Solar Ecliptic) frame definition

### 3.1 Motivation

The **GSE** frame is designed to align one axis with the Sun–Earth line and another with the ecliptic pole. It is widely used for solar wind and IMF data products and provides a convenient intermediate frame between Earth-fixed and magnetospheric frames (Hapgood, 1992).

### 3.2 Axes

Let $\hat{\mathbf{s}}(t)$ be the unit vector from Earth to Sun (geocentric). Then define:
- $\hat{\mathbf{x}}_{\mathrm{GSE}} = \hat{\mathbf{s}}$ (points from Earth to Sun).
- $\hat{\mathbf{z}}_{\mathrm{GSE}}$ points toward the north ecliptic pole (normal to the ecliptic plane).
- $\hat{\mathbf{y}}_{\mathrm{GSE}} = \hat{\mathbf{z}}_{\mathrm{GSE}} \times \hat{\mathbf{x}}_{\mathrm{GSE}}$.

This definition matches the standard in Hapgood (1992) (see Hapgood, 1992, table of coordinate systems and axis definitions).

### 3.3 Constructing $\hat{\mathbf{s}}$ from solar ecliptic longitude

Let $\lambda_\odot(t)$ be the apparent ecliptic longitude of the Sun (geocentric). In the **ecliptic** coordinate system (with $z$ along the ecliptic pole), the Sun direction is
$$
\hat{\mathbf{s}}_{\mathrm{ecl}}(t)=
\begin{bmatrix}
\cos\lambda_\odot(t)\\
\sin\lambda_\odot(t)\\
0
\end{bmatrix}.
\tag{6}
$$
**Source:** Hapgood (1992), solar direction in ecliptic coordinates (see Hapgood, 1992, equations for Sun vector construction from ecliptic longitude).

To express $\hat{\mathbf{s}}$ in an equatorial-like frame, one rotates by the obliquity $\epsilon(t)$ (Hapgood, 1992). Using the elementary rotation about $x$:
$$
\hat{\mathbf{s}}_{\mathrm{eq}}(t)=\mathbf{R}_x(-\epsilon(t))\,\hat{\mathbf{s}}_{\mathrm{ecl}}(t).
\tag{7}
$$
**Source:** Hapgood (1992), transformation between ecliptic and equatorial frames via obliquity rotation (see Hapgood, 1992, equations/tables for ecliptic-to-equatorial rotation).

> Implementation note: Hapgood (1992) provides explicit formulae for $\lambda_\odot(t)$ and $\epsilon(t)$ as functions of time. This document does not reproduce numerical series coefficients; use Hapgood (1992) directly for the ephemeris approximation.

---

## 4. GSM (Geocentric Solar Magnetospheric) frame definition

### 4.1 Why GSM is the natural frame for magnetospheric physics

The **GSM** frame is constructed to align:
- $\hat{\mathbf{x}}$ with the Sun–Earth line (solar wind flow direction to first order),
- $\hat{\mathbf{z}}$ with the projection of Earth’s magnetic dipole axis into the plane containing the Sun–Earth line,
- $\hat{\mathbf{y}}$ completing the right-handed system.

This choice is physically natural because many large-scale magnetospheric current systems and boundary shapes are organized by:
1. **Solar wind forcing direction** (dayside compression, nightside tail stretching) along $\hat{\mathbf{x}}_{\mathrm{GSM}}$.
2. **Dipole tilt** relative to the Sun line, which controls seasonal and diurnal asymmetries (Russell, 1971).
3. The symmetry of the magnetotail and ring current is often approximately organized about the GSM $x$–$z$ plane (Russell, 1971; Hapgood, 1992).

Tsyganenko external field models are formulated and distributed for evaluation in GSM coordinates (Tsyganenko, 1989; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005), and magnetopause parameterizations commonly used with them (e.g., Shue et al., 1998) are naturally expressed in solar-wind-aligned coordinates consistent with GSM usage.

### 4.2 Axes (geometric construction)

Let:
- $\hat{\mathbf{s}}(t)$ be the unit Sun direction (Earth to Sun).
- $\hat{\mathbf{m}}(t)$ be the unit centered dipole axis (northward).

Define GSM axes (Russell, 1971; Hapgood, 1992):
$$
\hat{\mathbf{x}}_{\mathrm{GSM}} = \hat{\mathbf{s}},
\tag{8}
$$
$$
\hat{\mathbf{y}}_{\mathrm{GSM}} = \frac{\hat{\mathbf{z}}_{\mathrm{GSE}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}}{\|\hat{\mathbf{z}}_{\mathrm{GSE}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}\|},
\tag{9}
$$
$$
\hat{\mathbf{z}}_{\mathrm{GSM}} = \hat{\mathbf{x}}_{\mathrm{GSM}}\times \hat{\mathbf{y}}_{\mathrm{GSM}}.
\tag{10}
$$
**Source:** Hapgood (1992), definition of GSE and GSM axes and their cross-product construction (see Hapgood, 1992, table of coordinate systems and the construction procedure); Russell (1971), GSM definition and dipole tilt context.

Equation (9) uses $\hat{\mathbf{z}}_{\mathrm{GSE}}$ (ecliptic pole) to define the $y$ axis so that GSM differs from GSE by a rotation about $\hat{\mathbf{x}}$ that aligns the $z$ axis with the dipole meridian plane (Hapgood, 1992).

An equivalent and often more direct definition uses the dipole axis projection:
$$
\hat{\mathbf{z}}_{\mathrm{GSM}} = \frac{\hat{\mathbf{m}} - (\hat{\mathbf{m}}\cdot \hat{\mathbf{x}}_{\mathrm{GSM}})\hat{\mathbf{x}}_{\mathrm{GSM}}}{\left\|\hat{\mathbf{m}} - (\hat{\mathbf{m}}\cdot \hat{\mathbf{x}}_{\mathrm{GSM}})\hat{\mathbf{x}}_{\mathrm{GSM}}\right\|},
\tag{11}
$$
$$
\hat{\mathbf{y}}_{\mathrm{GSM}} = \hat{\mathbf{z}}_{\mathrm{GSM}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}.
\tag{12}
$$
**Source:** Russell (1971), GSM plane defined by Sun line and dipole axis; Hapgood (1992), equivalent vector construction for GSM from Sun vector and dipole axis (see Hapgood, 1992, equations for GSM/SM construction).

> Implementation note: Eqs. (11)–(12) are numerically robust if $\hat{\mathbf{m}}$ is not nearly parallel to $\hat{\mathbf{x}}_{\mathrm{GSM}}$. In practice the dipole axis is never exactly aligned with the Sun line, but near-equinox geometries can reduce the projection magnitude; double precision is recommended (see §9).

---

## 5. SM (Solar Magnetic) frame definition

### 5.1 Motivation

The **SM** frame is designed to align the $z$ axis with Earth’s dipole axis while keeping the $x$ axis in the plane defined by the Sun direction and the dipole axis. This is useful for describing phenomena organized by the dipole axis (e.g., auroral oval geometry, dipole-aligned current systems) while still referencing the Sun direction (Russell, 1971; Hapgood, 1992).

### 5.2 Axes

Let $\hat{\mathbf{m}}(t)$ be the unit dipole axis. Define:
$$
\hat{\mathbf{z}}_{\mathrm{SM}} = \hat{\mathbf{m}},
\tag{13}
$$
$$
\hat{\mathbf{y}}_{\mathrm{SM}} = \frac{\hat{\mathbf{z}}_{\mathrm{SM}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}}{\|\hat{\mathbf{z}}_{\mathrm{SM}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}\|},
\tag{14}
$$
$$
\hat{\mathbf{x}}_{\mathrm{SM}} = \hat{\mathbf{y}}_{\mathrm{SM}}\times \hat{\mathbf{z}}_{\mathrm{SM}}.
\tag{15}
$$
**Source:** Hapgood (1992), SM axis definitions and construction; Russell (1971), SM/GSM relationship and dipole tilt usage.

This construction ensures that SM and GSM share the same $y$ axis direction when the dipole axis lies in the GSM $x$–$z$ plane, and that SM differs from GSM by a rotation about the common $y$ axis by the dipole tilt angle $\psi$ (Russell, 1971; Hapgood, 1992).

---

## 6. Rotation matrices between frames (explicit 3×3 matrices)

### 6.1 General construction from basis vectors

Given two right-handed orthonormal frames $A$ and $B$, the rotation matrix mapping components from $B$ to $A$ can be written using dot products of basis vectors:
$$
\left[\mathbf{R}_{A\leftarrow B}\right]_{ij} = \hat{\mathbf{e}}_{i}^{A}\cdot \hat{\mathbf{e}}_{j}^{B},
\quad i,j\in\{x,y,z\}.
\tag{16}
$$
**Source:** Hapgood (1992), rotation matrix elements as direction cosines (see Hapgood, 1992, equations defining transformation matrices via direction cosines).

Then
$$
\mathbf{v}^{A}=\mathbf{R}_{A\leftarrow B}\mathbf{v}^{B},
\qquad
\mathbf{R}_{B\leftarrow A}=\mathbf{R}_{A\leftarrow B}^{\mathsf{T}}.
\tag{17}
$$
**Source:** Hapgood (1992), orthonormal rotation matrices and inverse via transpose.

This section provides explicit matrices for the commonly used transforms in magnetospheric modeling, with each matrix tied to Hapgood (1992) equation/table references.

> Important: Hapgood (1992) presents a *chain* of rotations (e.g., GEO→GEI→GSE→GSM→SM) with explicit intermediate angles (sidereal time, obliquity, solar longitude, dipole orientation). The matrices below are written in a form suitable for implementation, but the numerical evaluation of the angles must follow Hapgood (1992).

### 6.2 GEO → GSE

Hapgood (1992) constructs GSE from an Earth-fixed frame by (i) rotating GEO into an inertial equatorial frame using Earth rotation, then (ii) rotating into the ecliptic frame using obliquity, then (iii) rotating so that $x$ points to the Sun (Hapgood, 1992, coordinate transform sequence and tables).

Let:
- $\theta_{\mathrm{GST}}(t)$ be the Greenwich sidereal angle (or Earth rotation angle used by Hapgood, 1992).
- $\epsilon(t)$ be the obliquity of the ecliptic.
- $\lambda_\odot(t)$ be the Sun’s ecliptic longitude.

A standard decomposition consistent with Hapgood (1992) is:
$$
\mathbf{R}_{\mathrm{GSE}\leftarrow \mathrm{GEO}}(t)
=
\mathbf{R}_y\!\left(+\frac{\pi}{2}\right)\,
\mathbf{R}_x\!\left(+\epsilon(t)\right)\,
\mathbf{R}_z\!\left(+\theta_{\mathrm{GST}}(t)\right)\,
\mathbf{R}_z\!\left(-\lambda_\odot(t)\right)\,
\mathbf{R}_y\!\left(-\frac{\pi}{2}\right).
\tag{18}
$$
**Source:** Hapgood (1992), transformation chain between Earth-fixed, equatorial, ecliptic, and Sun-pointing frames (see Hapgood, 1992, table of rotations and the equations specifying the sequence).

**Element definition.** The matrix in Eq. (18) is a product of elementary rotations (Eqs. (3)–(5)). Each element is therefore a deterministic function of $\theta_{\mathrm{GST}}(t)$, $\epsilon(t)$, and $\lambda_\odot(t)$.

> Limitation (explicit): The exact ordering and sign conventions for the intermediate angles must match Hapgood (1992) precisely. Different communities sometimes swap active/passive conventions. In this repository, correctness must be validated against a trusted reference implementation (see §10 Validation).

Because Eq. (18) is a product of known 3×3 matrices, it is itself an explicit 3×3 matrix. For implementation, it is typically evaluated by computing the sines/cosines of the angles and performing the matrix multiplications in double precision.

### 6.3 GSE → GSM (rotation about the Sun line)

GSM differs from GSE by a rotation about the common $x$ axis (Sun direction) that brings the $z$ axis into the plane containing the dipole axis (Russell, 1971; Hapgood, 1992). Let $\psi(t)$ be the dipole tilt angle (defined precisely in §7). Then:
$$
\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GSE}}(t)=\mathbf{R}_x\!\left(+\psi(t)\right).
\tag{19}
$$
**Source:** Hapgood (1992), GSE→GSM rotation about $x$ by the dipole tilt angle (see Hapgood, 1992, table of coordinate transformations and the equation defining the GSM rotation); Russell (1971), dipole tilt and GSM definition.

Expanding Eq. (19) using Eq. (3) gives the explicit 3×3 matrix:
$$
\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GSE}}(t)=
\begin{bmatrix}
1 & 0 & 0\\
0 & \cos\psi(t) & -\sin\psi(t)\\
0 & \sin\psi(t) & \cos\psi(t)
\end{bmatrix}.
\tag{20}
$$
**Source:** Hapgood (1992), rotation about $x$; GSM defined by rotation from GSE using $\psi$.

### 6.4 GSM → SM (rotation about the $y$ axis)

SM and GSM share the same $y$ axis by construction in the Hapgood/Russell convention, and differ by a rotation about $y$ that aligns $z$ with the dipole axis (Russell, 1971; Hapgood, 1992). Using the same tilt angle $\psi(t)$:
$$
\mathbf{R}_{\mathrm{SM}\leftarrow \mathrm{GSM}}(t)=\mathbf{R}_y\!\left(-\psi(t)\right).
\tag{21}
$$
**Source:** Hapgood (1992), GSM↔SM relationship (see Hapgood, 1992, table of coordinate transformations); Russell (1971), SM definition relative to GSM.

Expanding Eq. (21) using Eq. (4) yields:
$$
\mathbf{R}_{\mathrm{SM}\leftarrow \mathrm{GSM}}(t)=
\begin{bmatrix}
\cos\psi(t) & 0 & -\sin\psi(t)\\
0 & 1 & 0\\
\sin\psi(t) & 0 & \cos\psi(t)
\end{bmatrix}.
\tag{22}
$$
**Source:** Hapgood (1992), rotation about $y$; SM/GSM relation.

### 6.5 GEO → GSM and GEO → SM (composition)

Using composition (Hapgood, 1992), the direct transforms are:
$$
\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t)
=
\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GSE}}(t)\,
\mathbf{R}_{\mathrm{GSE}\leftarrow \mathrm{GEO}}(t).
\tag{23}
$$
**Source:** Hapgood (1992), composition of rotation matrices for chained coordinate transforms.

Similarly,
$$
\mathbf{R}_{\mathrm{SM}\leftarrow \mathrm{GEO}}(t)
=
\mathbf{R}_{\mathrm{SM}\leftarrow \mathrm{GSM}}(t)\,
\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t).
\tag{24}
$$
**Source:** Hapgood (1992), composition rule.

These are explicit 3×3 matrices once the angles and intermediate matrices are evaluated.

### 6.6 Inverse transforms

Because all transforms are pure rotations (orthonormal), the inverse is the transpose (Hapgood, 1992):
$$
\mathbf{R}_{\mathrm{GEO}\leftarrow \mathrm{GSM}}(t)=\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t)^{\mathsf{T}},
\qquad
\mathbf{R}_{\mathrm{GSE}\leftarrow \mathrm{GSM}}(t)=\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GSE}}(t)^{\mathsf{T}}.
\tag{25}
$$
**Source:** Hapgood (1992), orthonormal rotation matrices.

---

## 7. Dipole tilt angle $\psi$

### 7.1 Definition and physical meaning

The **dipole tilt angle** $\psi(t)$ is the angle between:
- the Earth–Sun line (the GSM $x$ axis), and
- the projection of the dipole axis into the plane containing the Sun line and the dipole axis (the GSM $x$–$z$ plane).

In the Russell (1971) and Hapgood (1992) convention, $\psi$ is the rotation angle about the Sun line that transforms GSE into GSM (Eq. (19)). Physically, $\psi$ quantifies the seasonal/diurnal tilt of Earth’s magnetic dipole relative to the solar wind direction, controlling north–south asymmetries in magnetospheric configuration (Russell, 1971).

### 7.2 Computation from Sun vector and dipole axis

Let:
- $\hat{\mathbf{x}}_{\mathrm{GSE}}=\hat{\mathbf{s}}$ be the Sun direction,
- $\hat{\mathbf{z}}_{\mathrm{GSE}}$ be the ecliptic pole direction,
- $\hat{\mathbf{m}}$ be the dipole axis unit vector expressed in the same intermediate frame as $\hat{\mathbf{s}}$ (Hapgood, 1992).

A robust vector definition of $\psi$ is obtained by comparing the dipole axis to the GSE $y$–$z$ plane after removing the component along $\hat{\mathbf{x}}$ (Hapgood, 1992; Russell, 1971). Define the dipole axis projected perpendicular to $\hat{\mathbf{x}}$:
$$
\hat{\mathbf{m}}_\perp
=
\hat{\mathbf{m}}-(\hat{\mathbf{m}}\cdot \hat{\mathbf{x}}_{\mathrm{GSE}})\,\hat{\mathbf{x}}_{\mathrm{GSE}}.
\tag{26}
$$
**Source:** Hapgood (1992), GSM construction via projection of dipole axis onto plane perpendicular to Sun line; Russell (1971), GSM plane definition.

Define the unit vector
$$
\hat{\mathbf{z}}_{\mathrm{GSM}}=\frac{\hat{\mathbf{m}}_\perp}{\|\hat{\mathbf{m}}_\perp\|}.
\tag{27}
$$
**Source:** Hapgood (1992), GSM $z$ axis definition.

Then $\psi$ is the signed angle rotating $\hat{\mathbf{z}}_{\mathrm{GSE}}$ into $\hat{\mathbf{z}}_{\mathrm{GSM}}$ about $\hat{\mathbf{x}}$:
$$
\cos\psi = \hat{\mathbf{z}}_{\mathrm{GSE}}\cdot \hat{\mathbf{z}}_{\mathrm{GSM}},
\tag{28}
$$
$$
\sin\psi = \hat{\mathbf{x}}_{\mathrm{GSE}}\cdot\left(\hat{\mathbf{z}}_{\mathrm{GSE}}\times \hat{\mathbf{z}}_{\mathrm{GSM}}\right).
\tag{29}
$$
**Source:** Hapgood (1992), signed rotation angle extraction from triad vectors (see Hapgood, 1992, equations for deriving rotation angles from vector products).

Finally,
$$
\psi = \mathrm{atan2}(\sin\psi,\cos\psi).
\tag{30}
$$
**Source:** Hapgood (1992), angle reconstruction from sine/cosine; standard numerical practice.

### 7.3 Range and the ±34.5° statement

The dipole tilt varies over the year and over the day due to Earth’s axial tilt and the offset between geographic and geomagnetic axes. In the Russell (1971) convention, the maximum magnitude is often quoted as approximately $\pm 34.5^\circ$ (Russell, 1971; Hapgood, 1992). This value reflects the combination of Earth’s obliquity and the dipole axis offset from the rotation axis.

> Limitation (explicit): The exact maximum depends on the dipole axis definition (centered dipole from IGRF epoch) and the epoch used. Russell (1971) provides the canonical discussion; Hapgood (1992) provides the computational recipe. This document does not assert a more precise bound without computing it from a specific epoch’s dipole axis (Alken et al., 2021).

---

## 8. Time-dependent quantities

### 8.1 Sun direction and ecliptic longitude

The Sun direction $\hat{\mathbf{s}}(t)$ is time dependent through Earth’s orbital motion. Hapgood (1992) provides a practical approximation for:
- the Sun’s ecliptic longitude $\lambda_\odot(t)$,
- the obliquity $\epsilon(t)$,
- and the conversion to a geocentric equatorial direction (Eqs. (6)–(7)).

In many magnetospheric applications, the required accuracy is at the level of arcminutes to tenths of a degree, which Hapgood (1992) targets. For higher precision, a modern ephemeris should be used, but must be validated against Hapgood’s conventions to avoid sign/axis mismatches.

### 8.2 Earth rotation (UT dependence)

The transform from GEO (Earth-fixed) to any Sun-referenced frame depends on Earth rotation through a sidereal angle $\theta_{\mathrm{GST}}(t)$ (Hapgood, 1992). This introduces diurnal variation in the relationship between geographic coordinates and the Sun line.

> Implementation note: If the repository uses UTC timestamps, the difference between UT1 and UTC is typically small (sub-second) but can matter for high-precision transforms. Hapgood (1992) describes the conventional approach; if UT1 is required, incorporate EOP corrections.

### 8.3 Dipole axis precession and secular variation

The dipole axis $\hat{\mathbf{m}}(t)$ is not constant over years to decades due to secular variation of Earth’s internal field (Alken et al., 2021). In a centered-dipole approximation, $\hat{\mathbf{m}}(t)$ can be derived from the degree-1 Gauss coefficients $(g_1^0,g_1^1,h_1^1)$ at time $t$ (Alken et al., 2021). This repository’s IGRF module is responsible for loading those coefficients and providing the dipole axis consistently with the chosen epoch (see `docs/theory/igrf.md`).

> Limitation (explicit): This document does not reproduce the formula mapping $(g_1^0,g_1^1,h_1^1)$ to a unit vector because the sign conventions and normalization must match the IGRF reference implementation (Alken et al., 2021). Users should consult Alken et al. (2021) and the IAGA reference code for the authoritative mapping.

---

## 9. Implementation notes (GPU-oriented)

### 9.1 Rotation composition strategy

For performance and correctness, compute a single composite matrix per timestamp:
- $\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t)$ for transforming positions and fields into GSM,
- and its transpose for the inverse.

Use Eq. (23) to compose:
1. $\mathbf{R}_{\mathrm{GSE}\leftarrow \mathrm{GEO}}(t)$ from Hapgood’s time-dependent angles,
2. $\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GSE}}(t)$ from $\psi(t)$,
3. multiply to obtain $\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t)$.

This avoids repeated trig and repeated matrix products inside inner loops (e.g., field evaluation at many points).

**Source:** Hapgood (1992), matrix composition for coordinate transforms.

### 9.2 Numerical precision and orthonormality

Use `float64` for:
- trigonometric evaluation of angles,
- matrix multiplication,
- vector normalization in Eqs. (26)–(27).

This is important because:
- $\hat{\mathbf{m}}_\perp$ can be small near geometries where $\hat{\mathbf{m}}$ is close to $\hat{\mathbf{x}}$ (projection subtraction in Eq. (26)),
- repeated composition can accumulate roundoff error.

After constructing a rotation matrix $\mathbf{R}$ from cross products and normalizations, it is good practice to verify orthonormality:
$$
\mathbf{R}\mathbf{R}^{\mathsf{T}} \approx \mathbf{I},
\qquad
\det(\mathbf{R}) \approx +1.
\tag{31}
$$
**Source:** Hapgood (1992), rotations as orthonormal matrices; standard numerical linear algebra property of rotation matrices.

If small deviations occur due to floating-point error, a lightweight re-orthonormalization (e.g., Gram–Schmidt on the basis vectors) may be applied, but must be validated to preserve the intended axis definitions (Hapgood, 1992).

### 9.3 Transforming magnetic field vectors

Because these are pure rotations (no scaling), the same matrix applies to positions and vectors:
$$
\mathbf{B}^{A}=\mathbf{R}_{A\leftarrow B}\mathbf{B}^{B}.
\tag{32}
$$
**Source:** Hapgood (1992), vector transformation under rotation.

This is essential when:
- IGRF is computed in GEO and rotated into GSM for summation with external fields (Alken et al., 2021; Tsyganenko, 1995),
- IMF data provided in GSE must be rotated into GSM for Tsyganenko model inputs (Hapgood, 1992).

### 9.4 Minimal runnable snippet (matrix application)

The following snippet illustrates the repository’s intended algebra (not a full ephemeris implementation):

```python
import numpy as np

def apply_rotation(R, v):
    # v: (..., 3)
    return np.einsum("ij,...j->...i", R, v)

# Example: rotate a vector by a known tilt psi about x (GSE->GSM)
psi = 0.2  # rad (example only)
R_gsm_gse = np.array([
    [1.0, 0.0, 0.0],
    [0.0, np.cos(psi), -np.sin(psi)],
    [0.0, np.sin(psi),  np.cos(psi)],
], dtype=np.float64)

v_gse = np.array([0.0, 1.0, 0.0], dtype=np.float64)
v_gsm = apply_rotation(R_gsm_gse, v_gse)
print(v_gsm)
```

**Validation intent:** This snippet can be used to sanity-check sign conventions against Hapgood (1992) by comparing with a trusted GEOPACK implementation for a known timestamp.

---

## 10. Validation

### 10.1 What to validate (scientific correctness)

Coordinate transforms are a common source of sign and axis errors that can silently corrupt magnetospheric modeling. Validation should include:

1. **Orthonormality checks** for each computed rotation matrix (Eq. (31)).
2. **Round-trip consistency**:
   $$
   \mathbf{v}^{B} \approx \mathbf{R}_{B\leftarrow A}\mathbf{R}_{A\leftarrow B}\mathbf{v}^{B}.
   \tag{33}
   $$
   **Source:** Hapgood (1992), inverse via transpose and composition identity.
3. **Cross-check against a reference implementation**:
   - GEOPACK (as distributed with Tsyganenko models) is the de facto standard in the Tsyganenko community.
   - Hapgood (1992) provides the published algorithmic reference.
   Compare $\mathbf{R}_{\mathrm{GSM}\leftarrow \mathrm{GEO}}(t)$ and $\psi(t)$ for several timestamps spanning solstices/equinoxes.

> Repository constraint: This document does not invent a GEOPACK API. If the repository includes a GEOPACK wrapper, use it; otherwise, validation should be performed by an external script that calls the authoritative Fortran code and compares outputs.

### 10.2 Physics-level validation signals

Even if matrices pass algebraic checks, physics-level sanity checks are valuable:

- At equinox-like conditions where $\psi\approx 0$, GSM and GSE should be nearly aligned (Eq. (20) becomes near-identity).
- At solstice-like conditions, $\psi$ should approach its extrema (Russell, 1971; Hapgood, 1992).
- For a fixed geographic location, the GSM coordinates should vary diurnally due to Earth rotation (Hapgood, 1992).

These checks should be documented in a verification report once the code in `src/coords/` is implemented.

---

## 11. Limitations and scope boundaries

1. **Earth orientation precision.** We do not include nutation, precession beyond the dipole axis secular variation, polar motion, or UT1 corrections unless an EOP pipeline is added. Hapgood (1992) describes the standard approximations used in space physics.
2. **Dipole axis definition.** Using a centered dipole axis derived from IGRF is standard, but different choices (eccentric dipole, quasi-dipole coordinates) exist and are not covered here (Alken et al., 2021 provides the internal field model; coordinate systems beyond GSM/SM are out of scope).
3. **Ephemeris accuracy.** Hapgood (1992) provides an approximate solar position algorithm adequate for many magnetospheric applications. For high-precision pointing, use a modern ephemeris and validate against Hapgood’s frame conventions.

---

## 12. Bibliography

- **Hapgood, M. A. (1992).** *Space physics coordinate transformations: A user guide.* Space Science Reviews, 61, 1–? (requested citation: Space Sci Rev 61:1). (Primary source for rotation matrices, transform chains, and computational recipes used here.)
- **Russell, C. T. (1971).** *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (Primary source for GSM/SM definitions and dipole tilt concept.)
- **Alken, P., et al. (2021).** *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (Source for internal field model and dipole axis secular variation context.)
- **Shue, J.-H., et al. (1998).** *Magnetopause location under extreme solar wind conditions.* Journal of Geophysical Research, 103(A8), 17691–17700. (Common magnetopause model used with Tsyganenko models; relevant to GSM usage.)
- **Tsyganenko, N. A. (1989).** *A magnetospheric magnetic field model with a warped tail current sheet.* Planetary and Space Science, 37(1), 5–20. (External field modeling context; GSM usage.)
- **Tsyganenko, N. A. (1995).** *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* Journal of Geophysical Research, 100(A4), 5599–5612. (T96 model; GSM as working frame.)
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* Journal of Geophysical Research, 110, A03208. (TS04 model family; GSM usage.)
