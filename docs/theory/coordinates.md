# Coordinate Frames and Time-Dependent Rotations for Tsyganenko-Class Magnetospheric Modeling (Theory White Paper)

**Scope.** This document defines the geocentric coordinate frames used throughout this repository—**GEO**, **GSE**, **GSM**, and **SM**—and specifies the **time-dependent rotation matrices** that map vectors between them. The intended use is (i) transforming positions $\mathbf{r}$ (in $R_E$) and magnetic field vectors $\mathbf{B}$ (in nT) between Earth-fixed and Sun-/dipole-aligned frames, and (ii) computing the **dipole tilt angle** $\psi$ required by Tsyganenko external field models.

**Repository context.** The simulation’s primary physics frame is **GSM** because Tsyganenko external models are formulated in GSM (Russell, 1971; Hapgood, 1992; Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). The internal field (IGRF) is naturally defined in an Earth-fixed frame (GEO) and must be rotated into GSM (Alken et al., 2021; Hapgood, 1992). High-level context is in [`project_spec.md`](../../project_spec.md). This document is used by:
- [IGRF Theory](./igrf.md) (GEO evaluation + GEO→GSM rotation),
- [Tsyganenko Models](./tsyganenko_models.md) (GSM inputs and dipole tilt),
- [Field Line Tracing](./field_line_tracing.md) (frame consistency for tracing).

A corresponding verification report is expected at [Verification](../verification/coordinates_verification.md) (forthcoming). Implementation notes are expected at [Coordinate Transforms Implementation](../impl/coordinates.md) (forthcoming).

**Coordinate and unit policy.** Unless explicitly stated, vectors are expressed in **GSM** coordinates. Distances are in Earth radii ($R_E$), magnetic field in nanotesla (nT), and angles are in **radians internally** (degrees may appear only in tables). This is consistent with the repository-wide conventions in [`project_spec.md`](../../project_spec.md).

**Assumptions (explicit).**
1. The rotation conventions follow Hapgood (1992) Space Science Reviews 61:1 and Russell (1971) Cosmic Electrodynamics 2:184. Where multiple equivalent conventions exist in the literature, we adopt Hapgood’s right-handed, orthonormal triads and rotation composition order (Hapgood, 1992).
2. The “dipole axis” used for GSM/SM is the **centered geomagnetic dipole** direction (first-degree IGRF dipole) rather than a full multipole axis; this matches common Tsyganenko/GEOPACK usage (Russell, 1971; Hapgood, 1992; Tsyganenko, 1995). Exact computation from IGRF coefficients is described in [IGRF Theory](./igrf.md).
3. Time dependence enters through (i) Earth rotation (UT1/UTC approximation), (ii) the Sun direction (apparent ecliptic longitude), and (iii) slow secular variation of the dipole axis (Hapgood, 1992; Alken et al., 2021). This document describes the required quantities and their roles; authoritative numerical algorithms and constants are in Hapgood (1992) and IGRF documentation (Alken et al., 2021).

---

## 1. Notation

### 1.1 Notation table

All vectors are column vectors unless stated otherwise.

| Symbol | Units | Definition |
|---|---:|---|
| $t$ | s or day | Time (UTC/UT) at which transforms are evaluated |
| $\mathbf{r}$ | $R_E$ | Position vector (geocentric) |
| $\mathbf{B}$ | nT | Magnetic field vector |
| $\hat{\mathbf{x}},\hat{\mathbf{y}},\hat{\mathbf{z}}$ | – | Unit basis vectors of a frame (right-handed) |
| $\mathbf{R}_{A\to B}(t)$ | – | $3\times 3$ rotation matrix mapping components from frame $A$ to frame $B$ at time $t$ |
| $\mathbf{v}_A$ | – | Components of vector $\mathbf{v}$ expressed in frame $A$ |
| $\mathbf{v}_B$ | – | Components of vector $\mathbf{v}$ expressed in frame $B$ |
| $\alpha,\beta,\gamma$ | rad | Generic rotation angles (defined locally) |
| $\lambda_\odot$ | rad | Apparent ecliptic longitude of the Sun (geocentric) |
| $\varepsilon$ | rad | Obliquity of the ecliptic (Earth’s axial tilt) |
| $\hat{\mathbf{s}}$ | – | Unit vector from Earth to Sun (geocentric) |
| $\hat{\mathbf{m}}$ | – | Unit vector along the geomagnetic dipole axis (northward) |
| $\psi$ | rad | Dipole tilt angle in GSM (Russell, 1971; Hapgood, 1992) |
| $\mathrm{GMST}$ | rad | Greenwich mean sidereal time (Earth rotation angle) |
| $\mathrm{JD}$ | day | Julian date |
| $\mathrm{TT}$ | s | Terrestrial Time (used in some astronomical formulas) |
| $\mathrm{UT1}$ | s | Universal Time (Earth rotation time) |
| $\mathrm{UTC}$ | s | Coordinated Universal Time (repository input time) |

### 1.2 Rotation matrix convention (active vs passive)

We use **passive** coordinate transformations: $\mathbf{R}_{A\to B}$ maps the **components** of a fixed geometric vector from basis $A$ to basis $B$:
$$
\mathbf{v}_B = \mathbf{R}_{A\to B}\,\mathbf{v}_A.
\tag{1}
$$
**Source:** Hapgood (1992), rotation-matrix usage for geophysical coordinate transforms (see Hapgood, 1992, rotation formalism; exact equation/table numbering should be checked against the published paper).

For orthonormal right-handed frames, $\mathbf{R}_{A\to B}$ is orthogonal:
$$
\mathbf{R}_{A\to B}^{-1} = \mathbf{R}_{A\to B}^{\mathsf{T}}.
\tag{2}
$$
**Source:** Hapgood (1992), orthonormal triad rotations.

> **Implementation consequence.** Once $\mathbf{R}_{A\to B}$ is constructed from basis vectors, the inverse transform is obtained by transpose, which is numerically stable and avoids recomputing angles (Hapgood, 1992).

---

## 2. GEO (Geographic / Earth-fixed) frame definition

### 2.1 Definition and physical meaning

The **GEO** frame (also called geographic or Earth-fixed geocentric) is defined with origin at Earth’s center. Its axes are fixed to Earth’s rotation and conventional reference meridian (Hapgood, 1992):

- $\hat{\mathbf{z}}_{\mathrm{GEO}}$ points along the Earth’s rotation axis toward the **north geographic pole**.
- $\hat{\mathbf{x}}_{\mathrm{GEO}}$ lies in the equatorial plane and points toward the intersection of the equator with the **Greenwich meridian** (longitude $0^\circ$).
- $\hat{\mathbf{y}}_{\mathrm{GEO}} = \hat{\mathbf{z}}_{\mathrm{GEO}}\times \hat{\mathbf{x}}_{\mathrm{GEO}}$ completes the right-handed triad.

This is the natural frame for Earth-fixed quantities (ground magnetometers, geographic coordinates) and for IGRF evaluation when expressed in geocentric coordinates (Alken et al., 2021; Hapgood, 1992). In this repository, IGRF is evaluated in GEO and then rotated to GSM (see [IGRF Theory](./igrf.md)).

### 2.2 Relation to inertial frames (conceptual)

GEO is related to an inertial geocentric frame by a rotation about $\hat{\mathbf{z}}$ by the Earth rotation angle (sidereal time). Hapgood (1992) provides a consistent recipe for this step as part of the full chain to solar-magnetospheric frames.

Because Tsyganenko-class modeling is typically tolerant of sub-arcminute errors in Earth orientation for magnetospheric-scale visualization, many pipelines approximate UT1 by UTC and neglect polar motion (Hapgood, 1992). If sub-kilometer accuracy at low altitude is required, Earth orientation parameters (EOP) must be included; that is outside the scope of this document (Hapgood, 1992).

---

## 3. GSE (Geocentric Solar Ecliptic) frame definition

### 3.1 Definition

The **GSE** frame is a Sun-referenced frame with origin at Earth’s center (Russell, 1971; Hapgood, 1992). It is defined by:

- $\hat{\mathbf{x}}_{\mathrm{GSE}}$ points from Earth to the Sun (geocentric Sun direction).
- $\hat{\mathbf{z}}_{\mathrm{GSE}}$ is normal to the ecliptic plane, pointing toward the **north ecliptic pole**.
- $\hat{\mathbf{y}}_{\mathrm{GSE}} = \hat{\mathbf{z}}_{\mathrm{GSE}}\times \hat{\mathbf{x}}_{\mathrm{GSE}}$ completes the right-handed triad.

This frame is convenient for solar wind and heliospheric context because the ecliptic plane is a natural reference for Earth’s orbit and the Sun direction is explicit (Hapgood, 1992).

### 3.2 Constructing $\hat{\mathbf{x}}_{\mathrm{GSE}}$ from the Sun direction

Let $\hat{\mathbf{s}}$ be the unit vector from Earth to Sun expressed in an inertial ecliptic frame. Then:
$$
\hat{\mathbf{x}}_{\mathrm{GSE}} = \hat{\mathbf{s}}.
\tag{3}
$$
**Source:** Hapgood (1992), definition of GSE axis from Sun direction.

The remaining axes follow from the ecliptic pole $\hat{\mathbf{z}}_{\mathrm{GSE}}$ and the cross product definition of $\hat{\mathbf{y}}_{\mathrm{GSE}}$ (Hapgood, 1992).

> **Practical note.** In many implementations, one computes the Sun direction in a geocentric equatorial inertial frame and then rotates into ecliptic coordinates using the obliquity $\varepsilon$ (Hapgood, 1992). Section 8 summarizes the time-dependent quantities required.

---

## 4. GSM (Geocentric Solar Magnetospheric) frame definition

### 4.1 Definition (Russell, 1971; Hapgood, 1992)

The **GSM** frame is defined to align one axis with the Sun direction and another with the geomagnetic dipole in a way that is physically natural for magnetospheric current systems (Russell, 1971; Hapgood, 1992):

- $\hat{\mathbf{x}}_{\mathrm{GSM}}$ points from Earth to Sun (same as GSE $x$).
- $\hat{\mathbf{z}}_{\mathrm{GSM}}$ lies in the plane spanned by $\hat{\mathbf{x}}_{\mathrm{GSM}}$ and the dipole axis $\hat{\mathbf{m}}$, and is chosen to point northward (positive toward the northern magnetic hemisphere).
- $\hat{\mathbf{y}}_{\mathrm{GSM}} = \hat{\mathbf{z}}_{\mathrm{GSM}}\times \hat{\mathbf{x}}_{\mathrm{GSM}}$ completes the right-handed triad.

A constructive definition uses the dipole axis $\hat{\mathbf{m}}$ and Sun direction $\hat{\mathbf{s}}$ (both as unit vectors in a common intermediate frame, e.g., inertial or GEO at time $t$):
$$
\hat{\mathbf{x}}_{\mathrm{GSM}} = \hat{\mathbf{s}},
\tag{4}
$$
$$
\hat{\mathbf{y}}_{\mathrm{GSM}} = \frac{\hat{\mathbf{m}}\times \hat{\mathbf{s}}}{\|\hat{\mathbf{m}}\times \hat{\mathbf{s}}\|},
\tag{5}
$$
$$
\hat{\mathbf{z}}_{\mathrm{GSM}} = \hat{\mathbf{x}}_{\mathrm{GSM}}\times \hat{\mathbf{y}}_{\mathrm{GSM}}.
\tag{6}
$$
**Source:** Russell (1971), GSM definition via Sun direction and dipole axis; Hapgood (1992), explicit triad construction.

Equations (4)–(6) define an orthonormal right-handed basis provided $\hat{\mathbf{m}}$ is not parallel to $\hat{\mathbf{s}}$ (which does not occur for Earth’s dipole tilt range; Russell, 1971; Hapgood, 1992).

### 4.2 Why GSM is the natural frame for magnetospheric physics

GSM is “natural” for magnetospheric modeling because it aligns with the dominant symmetry-breaking directions that organize large-scale current systems (Russell, 1971; Tsyganenko, 1995; Hapgood, 1992):

1. **Solar wind forcing direction.** The solar wind flow and IMF are naturally referenced to the Sun–Earth line. By setting $\hat{\mathbf{x}}_{\mathrm{GSM}}$ along the Sun direction, dayside/nightside asymmetries and magnetotail stretching are expressed primarily as variations along $x$ (Russell, 1971; Hapgood, 1992).

2. **Dipole-controlled north–south structure.** Many magnetospheric structures (cusp location, tail current sheet warping, ring current asymmetry) depend on the orientation of the geomagnetic dipole relative to the Sun direction, i.e., the **dipole tilt** $\psi$ (Russell, 1971; Tsyganenko, 1995). GSM embeds this dependence directly in the $z$ axis definition (Eq. (6)).

3. **Model formulation and parameter inputs.** Tsyganenko external field models (e.g., T96, TS04) are distributed and validated in GSM coordinates, and their input IMF components are typically interpreted in GSM (Tsyganenko, 1995; Tsyganenko & Sitnov, 2005). Using GSM avoids repeated frame conversions inside the model evaluation and reduces the risk of sign/axis convention errors.

4. **Magnetopause and bow shock parameterizations.** Common magnetopause models (e.g., Shue et al., 1998) are often used with GSM-aligned solar wind parameters; while the surface itself is axisymmetric about the Sun line, the coupling to dipole tilt and IMF is most naturally expressed in GSM (Shue et al., 1998; Hapgood, 1992).

For these reasons, this repository uses GSM as the primary computational frame, consistent with [`project_spec.md`](../../project_spec.md) and the theory documents [Tsyganenko Models](./tsyganenko_models.md) and [Field Line Tracing](./field_line_tracing.md).

---

## 5. SM (Solar Magnetic) frame definition

### 5.1 Definition

The **SM** (Solar Magnetic) frame is also Sun-referenced but uses the dipole axis as the $z$ axis (Russell, 1971; Hapgood, 1992):

- $\hat{\mathbf{z}}_{\mathrm{SM}} = \hat{\mathbf{m}}$ (dipole axis, northward).
- $\hat{\mathbf{y}}_{\mathrm{SM}}$ is perpendicular to both $\hat{\mathbf{z}}_{\mathrm{SM}}$ and the Sun direction $\hat{\mathbf{s}}$:
$$
\hat{\mathbf{y}}_{\mathrm{SM}} = \frac{\hat{\mathbf{z}}_{\mathrm{SM}}\times \hat{\mathbf{s}}}{\|\hat{\mathbf{z}}_{\mathrm{SM}}\times \hat{\mathbf{s}}\|}.
\tag{7}
$$
- $\hat{\mathbf{x}}_{\mathrm{SM}} = \hat{\mathbf{y}}_{\mathrm{SM}}\times \hat{\mathbf{z}}_{\mathrm{SM}}$:
$$
\hat{\mathbf{x}}_{\mathrm{SM}} = \hat{\mathbf{y}}_{\mathrm{SM}}\times \hat{\mathbf{z}}_{\mathrm{SM}}.
\tag{8}
$$

**Source:** Russell (1971), SM definition; Hapgood (1992), triad construction.

### 5.2 Relationship between SM and GSM

SM and GSM share the same $\hat{\mathbf{y}}$ axis direction by construction when both are built from $\hat{\mathbf{s}}$ and $\hat{\mathbf{m}}$ using right-handed cross products (compare Eq. (5) and Eq. (7)). The difference is that GSM uses $\hat{\mathbf{x}}$ along the Sun direction, whereas SM uses $\hat{\mathbf{z}}$ along the dipole axis. Consequently, SM and GSM are related by a **rotation about the common $y$ axis** by the dipole tilt angle $\psi$ (Russell, 1971; Hapgood, 1992). This is made explicit in Section 6.

SM is useful when describing phenomena organized primarily by the dipole axis (e.g., auroral oval geometry in a dipole approximation), while GSM is preferred for solar-wind-driven magnetospheric structure (Russell, 1971; Hapgood, 1992; Tsyganenko, 1995).

---

## 6. Rotation matrices between frames (explicit $3\times 3$ matrices)

### 6.1 Elementary rotations about coordinate axes

We use the standard right-handed rotation matrices about the Cartesian axes. For an angle $\theta$ (radians), define (Hapgood, 1992; see Hapgood’s rotation formalism):

Rotation about $x$:
$$
\mathbf{R}_x(\theta)=
\begin{bmatrix}
1 & 0 & 0\\
0 & \cos\theta & -\sin\theta\\
0 & \sin\theta & \cos\theta
\end{bmatrix}.
\tag{9}
$$
**Source:** Hapgood (1992), rotation matrix definitions (exact equation/table number to be checked in the published paper).

Rotation about $y$:
$$
\mathbf{R}_y(\theta)=
\begin{bmatrix}
\cos\theta & 0 & \sin\theta\\
0 & 1 & 0\\
-\sin\theta & 0 & \cos\theta
\end{bmatrix}.
\tag{10}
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
\tag{11}
$$
**Source:** Hapgood (1992), rotation matrix definitions.

These matrices are used to express the compound rotations between GEO, GSE, GSM, and SM as products of elementary rotations, consistent with Hapgood (1992).

> **Important (citation precision).** Hapgood (1992) provides specific recommended sequences and definitions for the angles (e.g., obliquity, Sun longitude, sidereal time) and tabulates the transforms. This document follows that structure, but the **exact table/equation numbers** must be verified against the published Hapgood (1992) paper when finalizing citations.

### 6.2 Constructing a rotation matrix from basis vectors (triad method)

Given two right-handed orthonormal frames $A$ and $B$ with basis vectors expressed in a common underlying Euclidean space, the rotation matrix mapping components from $A$ to $B$ can be written using dot products of basis vectors (Hapgood, 1992). Let $\hat{\mathbf{e}}_{i,A}$ be the $i$-th unit basis vector of frame $A$ and similarly for $B$. Then:
$$
\left[\mathbf{R}_{A\to B}\right]_{ij} = \hat{\mathbf{e}}_{i,B}\cdot \hat{\mathbf{e}}_{j,A},
\quad i,j\in\{x,y,z\}.
\tag{12}
$$
**Source:** Hapgood (1992), basis-vector method for rotation matrices.

Equation (12) is the most robust way to build $\mathbf{R}_{A\to B}$ once the unit vectors of each frame are known (e.g., from Eqs. (4)–(6) and (7)–(8)).

### 6.3 GEO ↔ GSE rotation (Earth rotation + obliquity + Sun longitude)

Hapgood (1992) expresses the transformation between Earth-fixed and Sun-ecliptic frames as a sequence involving:
1. Earth rotation about $\hat{\mathbf{z}}$ by sidereal time (GEO ↔ inertial equatorial),
2. rotation by obliquity $\varepsilon$ between equatorial and ecliptic planes,
3. rotation by the Sun’s apparent ecliptic longitude $\lambda_\odot$ to align $x$ with the Sun direction.

A commonly used composition consistent with Hapgood’s framework is:
$$
\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSE}}(t)
=
\mathbf{R}_z(\lambda_\odot(t))\,
\mathbf{R}_x(\varepsilon(t))\,
\mathbf{R}_z(\mathrm{GMST}(t)).
\tag{13}
$$
**Source:** Hapgood (1992), GEO↔GSE transform sequence (table/equation number to be verified).

In Eq. (13), $\mathrm{GMST}(t)$ is the Earth rotation angle mapping GEO to an inertial equatorial frame, $\varepsilon(t)$ is the obliquity of the ecliptic, and $\lambda_\odot(t)$ is the Sun’s apparent ecliptic longitude (Hapgood, 1992). Section 8 discusses how these time-dependent quantities are computed.

The inverse is:
$$
\mathbf{R}_{\mathrm{GSE}\to\mathrm{GEO}}(t)=\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSE}}(t)^{\mathsf{T}}.
\tag{14}
$$
**Source:** Hapgood (1992), orthogonality of rotation matrices.

> **Limitation.** Equation (13) assumes a simplified Earth orientation model (no polar motion, UT1≈UTC). Hapgood (1992) discusses the accuracy implications and how to incorporate higher-fidelity Earth orientation if needed.

### 6.4 GSE ↔ GSM rotation (rotation about GSE $x$ by dipole tilt in the $y$–$z$ plane)

Because GSM and GSE share the same $\hat{\mathbf{x}}$ axis (Sun direction), the transformation between them is a rotation about the common $x$ axis by an angle that aligns the $z$ axis with the dipole-meridian plane (Russell, 1971; Hapgood, 1992). Let $\psi$ be the dipole tilt angle (defined precisely in Section 7). Then:
$$
\mathbf{R}_{\mathrm{GSE}\to\mathrm{GSM}}(t) = \mathbf{R}_x(\psi(t)).
\tag{15}
$$
**Source:** Hapgood (1992), GSE↔GSM relation as an $x$-axis rotation; Russell (1971), GSM definition.

And:
$$
\mathbf{R}_{\mathrm{GSM}\to\mathrm{GSE}}(t) = \mathbf{R}_x(-\psi(t)) = \mathbf{R}_{\mathrm{GSE}\to\mathrm{GSM}}(t)^{\mathsf{T}}.
\tag{16}
$$
**Source:** Hapgood (1992), inverse rotation.

> **Interpretation.** In this convention, positive $\psi$ corresponds to the northern dipole pole tilted **toward** the Sun (Russell, 1971; Hapgood, 1992). The sign must be verified against the implementation and the chosen definition of $\psi$ in Section 7.

### 6.5 GSM ↔ SM rotation (rotation about the common $y$ axis)

As noted in Section 5.2, GSM and SM share the same $y$ axis when constructed from $\hat{\mathbf{s}}$ and $\hat{\mathbf{m}}$ using right-handed cross products (Russell, 1971; Hapgood, 1992). The difference is whether $x$ (GSM) or $z$ (SM) is aligned with the Sun direction or dipole axis. The transform is a rotation about $y$ by $\psi$:
$$
\mathbf{R}_{\mathrm{GSM}\to\mathrm{SM}}(t) = \mathbf{R}_y(\psi(t)).
\tag{17}
$$
**Source:** Hapgood (1992), GSM↔SM relation; Russell (1971), SM/GSM geometry.

And:
$$
\mathbf{R}_{\mathrm{SM}\to\mathrm{GSM}}(t) = \mathbf{R}_y(-\psi(t)).
\tag{18}
$$
**Source:** Hapgood (1992), inverse rotation.

> **Consistency check.** The sign convention in Eqs. (15)–(18) depends on the definition of $\psi$ (Section 7) and on whether $\psi$ is measured as a rotation from GSE to GSM or vice versa. Hapgood (1992) provides the canonical convention; implementations should validate by checking that the dipole axis has zero $y$ component in GSM (by definition) and that $\psi$ has the expected seasonal sign (Russell, 1971; Hapgood, 1992).

### 6.6 Direct GEO → GSM and GEO → SM compositions

Using the chain GEO→GSE→GSM:
$$
\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t)
=
\mathbf{R}_{\mathrm{GSE}\to\mathrm{GSM}}(t)\,
\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSE}}(t).
\tag{19}
$$
**Source:** Hapgood (1992), composition of rotations.

Similarly, GEO→SM can be written as:
$$
\mathbf{R}_{\mathrm{GEO}\to\mathrm{SM}}(t)
=
\mathbf{R}_{\mathrm{GSM}\to\mathrm{SM}}(t)\,
\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t).
\tag{20}
$$
**Source:** Hapgood (1992), composition of rotations.

These compositions are the typical entry points for rotating IGRF (computed in GEO) into GSM for use with Tsyganenko external fields (see [IGRF Theory](./igrf.md) and [Tsyganenko Models](./tsyganenko_models.md)).

---

## 7. Dipole tilt angle $\psi$

### 7.1 Definition and geometric meaning

The **dipole tilt angle** $\psi$ quantifies the orientation of the geomagnetic dipole axis relative to the Sun–Earth line in the GSM/GSE geometry (Russell, 1971; Hapgood, 1992). In the common convention used with Tsyganenko models, $\psi$ is the angle between:
- the dipole axis projected into the plane containing the Sun direction and the dipole axis, and
- the GSM $z$ axis (or equivalently the rotation needed to bring GSE into GSM about the $x$ axis).

A robust definition uses the dipole axis expressed in **GSE** coordinates. Let $\hat{\mathbf{m}}_{\mathrm{GSE}}$ be the unit dipole axis in GSE. Because GSE $x$ is the Sun direction, the dipole tilt is the angle between $\hat{\mathbf{m}}_{\mathrm{GSE}}$ and the GSE $z$ axis in the $y$–$z$ plane (Hapgood, 1992; Russell, 1971). One convenient definition is:
$$
\psi = \arctan2\!\left( \hat{m}_{y,\mathrm{GSE}}, \hat{m}_{z,\mathrm{GSE}} \right),
\tag{21}
$$
where $\hat{m}_{y,\mathrm{GSE}}$ and $\hat{m}_{z,\mathrm{GSE}}$ are the $y$ and $z$ components of $\hat{\mathbf{m}}_{\mathrm{GSE}}$.
**Source:** Hapgood (1992), dipole tilt definition in GSE/GSM geometry; Russell (1971), tilt concept.

Equation (21) yields $\psi\in(-\pi,\pi]$ by the $\arctan2$ convention. For Earth, $\psi$ is bounded by the obliquity and dipole offset such that $|\psi|\lesssim 34.5^\circ$ (Russell, 1971; Hapgood, 1992). In radians, this corresponds to approximately $|\psi|\lesssim 0.60$ rad; the exact bound depends on the epoch dipole axis and the Sun declination (Hapgood, 1992; Alken et al., 2021).

> **Range statement (required).** The commonly quoted range is $\psi\in[-34.5^\circ, +34.5^\circ]$ (Russell, 1971; Hapgood, 1992). This is a physical/geometric bound; implementations should not clamp $\psi$ but should treat values outside this range as a diagnostic of a sign or axis error.

### 7.2 Computing $\hat{\mathbf{m}}$ (dipole axis) from IGRF dipole coefficients

The centered dipole axis direction is determined by the degree-1 Gauss coefficients $(g_1^0, g_1^1, h_1^1)$ (Alken et al., 2021). The exact mapping from coefficients to a unit vector depends on the IGRF sign conventions and coordinate definitions; this repository’s authoritative derivation is in [IGRF Theory](./igrf.md), which must be used to avoid sign mistakes.

Conceptually, one obtains a dipole moment vector $\mathbf{M}$ in GEO coordinates and then normalizes:
$$
\hat{\mathbf{m}}_{\mathrm{GEO}} = \frac{\mathbf{M}_{\mathrm{GEO}}}{\|\mathbf{M}_{\mathrm{GEO}}\|}.
\tag{22}
$$
**Source:** Alken et al. (2021), IGRF dipole coefficients; Hapgood (1992), use of dipole axis in coordinate transforms.

Then rotate into GSE:
$$
\hat{\mathbf{m}}_{\mathrm{GSE}}(t) = \mathbf{R}_{\mathrm{GEO}\to\mathrm{GSE}}(t)\,\hat{\mathbf{m}}_{\mathrm{GEO}}(t).
\tag{23}
$$
**Source:** Hapgood (1992), rotation of vectors between frames.

Finally compute $\psi$ via Eq. (21).

### 7.3 Alternative computation via GSM basis construction (triad consistency)

An equivalent approach is to construct the GSM basis directly from $\hat{\mathbf{s}}$ and $\hat{\mathbf{m}}$ using Eqs. (4)–(6), then infer $\psi$ as the rotation angle about $x$ that maps GSE $z$ to GSM $z$ (Hapgood, 1992). This is useful as an internal consistency check: the computed $\psi$ should satisfy Eq. (15) when applied to the GSE basis.

---

## 8. Time-dependent quantities

### 8.1 Sun direction and apparent ecliptic longitude $\lambda_\odot(t)$

The Sun direction $\hat{\mathbf{s}}(t)$ is required to define GSE and GSM/SM (Hapgood, 1992). Hapgood (1992) provides a practical algorithm for computing the Sun’s apparent ecliptic longitude $\lambda_\odot(t)$ from time (Julian date) with sufficient accuracy for geospace coordinate transforms.

In the Hapgood framework, one computes:
1. Julian date $\mathrm{JD}(t)$ from UTC,
2. a time argument (e.g., centuries since J2000) for solar ephemeris,
3. the Sun’s mean longitude and anomaly,
4. the apparent ecliptic longitude $\lambda_\odot$ (including aberration/nutation terms as specified by Hapgood).

This document does not reproduce the numerical constants because they must be taken from Hapgood (1992) to avoid transcription errors. The implementation should cite Hapgood (1992) for the exact formulae and constants.

> **Repository policy note.** If the code uses an external astronomy library, it must be listed in `requirements.txt` and validated. If it uses an in-repo implementation, the constants must be sourced directly from Hapgood (1992) (with equation numbers) and tested against reference values (see Section 10, Validation).

### 8.2 Obliquity of the ecliptic $\varepsilon(t)$

The obliquity $\varepsilon$ is the angle between Earth’s equatorial plane and the ecliptic plane (Hapgood, 1992). Hapgood (1992) provides a time-dependent approximation $\varepsilon(t)$ suitable for coordinate transforms. For many magnetospheric applications, treating $\varepsilon$ as constant at its J2000 value introduces negligible error compared to other uncertainties, but Hapgood’s recommended time dependence is straightforward and should be used when available (Hapgood, 1992).

### 8.3 Earth rotation angle: GMST(t) and UT1 vs UTC

The GEO frame is Earth-fixed; to relate it to inertial/ecliptic frames one needs Earth rotation, typically via Greenwich mean sidereal time $\mathrm{GMST}(t)$ (Hapgood, 1992). Hapgood (1992) provides a formula for GMST as a function of UT1 (or approximated by UTC). The difference UT1−UTC is typically below 1 s and is often neglected in magnetospheric modeling pipelines, but Hapgood (1992) discusses the implications.

**Limitation.** If the application requires high-precision mapping of ground locations or low-altitude trajectories, UT1 and polar motion must be included using IERS Earth orientation parameters; this is beyond the scope of this repository’s baseline (Hapgood, 1992).

### 8.4 Dipole axis precession / secular variation

The dipole axis $\hat{\mathbf{m}}(t)$ changes slowly over years due to secular variation of the geomagnetic field (Alken et al., 2021). In practice:
- For short simulations (minutes to days), $\hat{\mathbf{m}}$ can be treated as constant at the epoch value.
- For long time series (years), $\hat{\mathbf{m}}(t)$ should be computed from IGRF coefficients at time $t$ (Alken et al., 2021), then used in Eq. (23) and Eq. (21) to compute $\psi(t)$.

This is consistent with the IGRF time interpolation described in [IGRF Theory](./igrf.md) and with Hapgood’s time-dependent transform framework (Hapgood, 1992).

---

## 9. Implementation notes (composition, numerical precision, and pitfalls)

### 9.1 Rotation composition order

Rotation matrices must be composed in the correct order. With the convention in Eq. (1), if we apply GEO→GSE then GSE→GSM, the combined transform is:
$$
\mathbf{v}_{\mathrm{GSM}} =
\mathbf{R}_{\mathrm{GSE}\to\mathrm{GSM}}\,
\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSE}}\,
\mathbf{v}_{\mathrm{GEO}},
\tag{24}
$$
which is Eq. (19) applied to a vector.
**Source:** Hapgood (1992), composition of coordinate transforms.

A common error is reversing multiplication order or mixing active/passive conventions. The repository should enforce a single convention and test it (see Validation).

### 9.2 Orthonormalization and numerical stability

When constructing GSM/SM bases from cross products (Eqs. (5)–(6) and (7)–(8)), numerical errors can accumulate if $\hat{\mathbf{m}}$ and $\hat{\mathbf{s}}$ are nearly parallel. For Earth this is not extreme, but robust code should:
1. Normalize $\hat{\mathbf{s}}$ and $\hat{\mathbf{m}}$ explicitly.
2. Compute $\hat{\mathbf{y}}$ via cross product and normalize.
3. Compute $\hat{\mathbf{z}}$ (or $\hat{\mathbf{x}}$) via cross product of the already-normalized axes.
4. Optionally re-orthonormalize using a Gram–Schmidt step if strict orthogonality is required (Hapgood, 1992).

Because the simulation uses double precision (`float64`) for scientific accuracy (see AGENT.md and [`project_spec.md`](../../project_spec.md)), the orthogonality error should be near machine precision for typical inputs.

### 9.3 Precision requirements and GPU considerations

- Use `float64` for all angle computations and rotation matrices to avoid accumulating errors when chaining transforms (Hapgood, 1992).
- When applying rotations to large arrays on GPU (PyTorch), compute the rotation matrix on CPU in `float64`, transfer to GPU once per time step, and apply as a batched matrix multiply.
- Avoid repeated trig evaluations inside per-point kernels; compute $\sin$/$\cos$ once per time step for each required angle (Hapgood, 1992).

These practices are consistent with the GPU strategy described in AGENT.md and with the need for consistent frame handling in [Field Line Tracing](./field_line_tracing.md).

### 9.4 Sign conventions and sanity checks

Because multiple communities use slightly different sign conventions for tilt and for the dipole axis definition, the implementation should include sanity checks derived from definitions (Russell, 1971; Hapgood, 1992):

1. **GSM $y$ component of dipole axis is zero.** By definition, $\hat{\mathbf{m}}$ lies in the GSM $x$–$z$ plane, so:
$$
\left(\hat{\mathbf{m}}_{\mathrm{GSM}}\right)_y = 0.
\tag{25}
$$
**Source:** Russell (1971), GSM plane definition; Hapgood (1992), GSM construction.

2. **GSE and GSM share the Sun direction.**
$$
\hat{\mathbf{x}}_{\mathrm{GSE}} = \hat{\mathbf{x}}_{\mathrm{GSM}} = \hat{\mathbf{s}}.
\tag{26}
$$
**Source:** Russell (1971); Hapgood (1992).

3. **Tilt sign seasonal behavior.** Around northern summer, the northern dipole pole is tilted toward the Sun for part of the day; the sign pattern of $\psi(t)$ should match Russell (1971) and Hapgood (1992) qualitative descriptions. This is best validated numerically against a reference implementation (e.g., GEOPACK) rather than by intuition.

---

## 10. Validation

### 10.1 What to verify

A coordinate transform implementation consistent with this theory should satisfy:

1. **Orthogonality:** $\mathbf{R}\mathbf{R}^{\mathsf{T}} \approx \mathbf{I}$ for each transform matrix (Hapgood, 1992).
2. **Inverse consistency:** $\mathbf{R}_{A\to B}^{\mathsf{T}}$ equals $\mathbf{R}_{B\to A}$ within numerical tolerance (Hapgood, 1992).
3. **Triad consistency:** GSM and SM bases constructed from $\hat{\mathbf{s}}$ and $\hat{\mathbf{m}}$ are right-handed and orthonormal (Russell, 1971; Hapgood, 1992).
4. **Dipole-plane property:** Eq. (25) holds when rotating $\hat{\mathbf{m}}$ into GSM (Russell, 1971).
5. **Cross-check against reference software:** Compare $\psi(t)$ and $\mathbf{R}_{\mathrm{GEO}\to\mathrm{GSM}}(t)$ against a trusted reference such as GEOPACK for several dates spanning seasons and solar cycle epochs (Hapgood, 1992; Tsyganenko, 1995). (This repository should document the chosen reference in the verification report.)

### 10.2 How to verify in this repository

- See the verification report: [Verification](../verification/coordinates_verification.md) (forthcoming).
- The verification should include:
  - a small set of timestamps (equinox/solstice, multiple UTs),
  - computed $\psi$ values and rotation matrices,
  - comparison to a reference (GEOPACK or published Hapgood test cases, if provided),
  - tolerances justified by floating-point precision and by the reference’s stated accuracy.

---

## 11. Bibliography

- **Hapgood, M. A. (1992).** *Space physics coordinate transformations: A user guide.* Space Science Reviews, 61, 1–??. (Primary source for rotation sequences, time-dependent angles, and recommended conventions.)
- **Russell, C. T. (1971).** *Geophysical coordinate transformations.* Cosmic Electrodynamics, 2, 184–196. (Original definitions and physical motivation for GSE/GSM/SM.)
- **Alken, P., et al. (2021).** *International Geomagnetic Reference Field: the thirteenth generation.* Earth, Planets and Space, 73, 49. (Dipole axis from IGRF coefficients; internal field context.)
- **Shue, J.-H., et al. (1998).** *Magnetopause location under extreme solar wind conditions.* J. Geophys. Res., 103(A8), 17691–17700. (Common magnetopause parameterization used with GSM.)
- **Tsyganenko, N. A. (1995).** *Modeling the Earth's magnetospheric magnetic field confined within a realistic magnetopause.* J. Geophys. Res., 100(A4), 5599–5612. (External model formulated in GSM; uses $\psi$.)
- **Tsyganenko, N. A., & Sitnov, M. I. (2005).** *Modeling the dynamics of the inner magnetosphere during strong geomagnetic storms.* J. Geophys. Res., 110, A03208. (Modern Tsyganenko-class models; GSM usage.)

---

## Related Documents

**This document references:**
- [`project_spec.md`](../../project_spec.md)
- [IGRF Theory](./igrf.md)
- [Tsyganenko Models](./tsyganenko_models.md)
- [Field Line Tracing](./field_line_tracing.md)
- [Verification](../verification/coordinates_verification.md) (forthcoming)
- [Coordinate Transforms Implementation](../impl/coordinates.md) (forthcoming)

**Documents that depend on this one (current or expected):**
- [IGRF Theory](./igrf.md) (uses GEO→GSM rotation)
- [Tsyganenko Models](./tsyganenko_models.md) (uses GSM definition and $\psi$)
- [Field Line Tracing](./field_line_tracing.md) (assumes GSM frame conventions)
- `src/coords/` module documentation and tests (expected to cite this theory doc)
- [Verification](../verification/coords_dipole_tilt_verification.md) (listed in docs index; may be superseded by coordinates_verification.md)
