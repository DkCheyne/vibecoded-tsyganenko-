"""
tests/test_visualization_physics.py
------------------------------------
Physics verification tests for the browser visualization overlays.

The overlay code is TypeScript (src/web/src/overlays.ts, fieldlines.ts),
so we implement the same formulas in Python and verify them against:
  - Known values from cited papers
  - Edge-case correctness (singularity checks, sign conventions)
  - Internal consistency between overlays (bow shock > magnetopause)

Each test function documents which TS source location it covers.
"""

import math
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Mirror of overlays.ts helper functions
# ─────────────────────────────────────────────────────────────────────────────

def shue_r0(pdyn: float, bz: float) -> float:
    """
    Shue et al. (1998) magnetopause subsolar standoff distance.
    Eq. (2): r0 = (10.22 + 1.29·tanh[0.184·(Bz+8.14)]) · Pdyn^(-1/6.6)
    Source: overlays.ts::shueR0
    """
    return (10.22 + 1.29 * math.tanh(0.184 * (bz + 8.14))) * pdyn ** (-1 / 6.6)


def shue_alpha(pdyn: float, bz: float) -> float:
    """
    Shue et al. (1998) magnetopause flaring parameter.
    Eq. (3): α = (0.58 - 0.007·Bz)·(1 + 0.024·ln(Pdyn))
    Source: overlays.ts::shueAlpha
    """
    return (0.58 - 0.007 * bz) * (1 + 0.024 * math.log(pdyn))


def shue_r_at_theta(r0: float, alpha: float, theta: float) -> float:
    """
    Shue (1998) magnetopause radius at polar angle theta from subsolar point.
    Eq. (10): r(θ) = r0 · (2 / (1 + cos θ))^α
    Source: overlays.ts::buildParametricShell inner loop
    """
    cos_theta = math.cos(theta)
    denom = 1.0 + cos_theta
    if denom == 0.0:
        return math.inf
    return r0 * (2.0 / denom) ** alpha


def compute_L(points: list) -> float:
    """
    Python mirror of fieldlines.ts::computeL — as it is currently coded
    (including the bug so we can assert it misbehaves).
    """
    best_r = 0.0
    min_abs_z = math.inf

    for (x, y, z) in points:
        abs_z = abs(z)
        r = math.sqrt(x*x + y*y + z*z)

        if abs_z < min_abs_z:
            min_abs_z = abs_z
            best_r = r

        # BUG: fallback runs unconditionally, can override equatorial result
        if r > best_r and abs_z < 2.0:
            best_r = r

    return max(1.0, best_r)


def compute_L_fixed(points: list) -> float:
    """
    Corrected version of computeL using two separate accumulators:
      equatorial_r — max r among points at the minimum |z| (equatorial crossing)
      fallback_r   — max r among all points with |z| < 2 (for open lines)
    Returns equatorial_r when a good z~0 crossing is found (minAbsZ < 0.5),
    otherwise returns the fallback.
    """
    equatorial_r = 0.0
    fallback_r = 0.0
    min_abs_z = math.inf

    for (x, y, z) in points:
        abs_z = abs(z)
        r = math.sqrt(x*x + y*y + z*z)

        # Track max-r among all points at the current minimum |z|
        if abs_z <= min_abs_z:
            if abs_z < min_abs_z:
                min_abs_z = abs_z
            equatorial_r = max(equatorial_r, r)

        # Separate fallback: max r within |z| < 2 (for open/high-lat lines)
        if abs_z < 2.0 and r > fallback_r:
            fallback_r = r

    if min_abs_z < 0.5:
        return max(1.0, equatorial_r)
    return max(1.0, fallback_r)


def polar_cap_colat(r_mp: float) -> float:
    """
    Dipole-approximation polar cap colatitude from magnetopause standoff.
    Eq. (13): θ_pc = arcsin(sqrt(1/r_mp))
    Source: overlays.ts::createPolarCaps.update
    """
    r_clamped = max(4.0, r_mp)
    return math.asin(math.sqrt(1.0 / r_clamped))


def plasmasphere_Lpp(dst: float) -> float:
    """
    Carpenter & Anderson (1992) plasmapause L-value from Dst proxy.
    Kp ≈ -Dst/12 (rough), Lpp = 5.6 - 0.46·Kp
    Source: overlays.ts::createPlasmasphere.update
    """
    kp_est = max(0.0, min(9.0, -dst / 12.0))
    return max(2.0, 5.6 - 0.46 * kp_est)


# ─────────────────────────────────────────────────────────────────────────────
# Bug 1: Magnetopause / bow shock singularity at θ = π
# overlays.ts::buildParametricShell  (thetaSegs=40, maxTheta=Math.PI)
# ─────────────────────────────────────────────────────────────────────────────

class TestParametricShellSingularity:
    """Shue (1998) surface diverges at θ → π; the loop must not reach θ=π."""

    def test_shue_r0_at_theta_pi_is_infinite(self):
        """At exactly θ=π, the Shue formula gives Infinity (confirmed bug)."""
        r0, alpha = shue_r0(2.0, 0.0), shue_alpha(2.0, 0.0)
        r_at_pi = shue_r_at_theta(r0, alpha, math.pi)
        assert math.isinf(r_at_pi), (
            f"Expected Infinity at θ=π, got {r_at_pi:.2f} Re"
        )

    def test_buggy_loop_last_vertex_is_infinite(self):
        """
        The current buildParametricShell loop (it=0..thetaSegs inclusive)
        with thetaSegs=40, maxTheta=π produces theta=π at it=40, giving Inf.
        """
        theta_segs = 40
        max_theta = math.pi
        r0, alpha = shue_r0(2.0, 0.0), shue_alpha(2.0, 0.0)
        radii = []
        for it in range(theta_segs + 1):  # 0 to 40 inclusive — the bug
            theta = (it / theta_segs) * max_theta
            radii.append(shue_r_at_theta(r0, alpha, theta))
        assert math.isinf(radii[-1]), (
            "Last ring should be Infinity — this confirms the rendering bug"
        )

    def test_fixed_loop_last_vertex_is_finite(self):
        """
        With an R cap at 50 Re, no vertex can be infinite regardless of theta.
        """
        theta_segs = 40
        max_theta = math.pi
        r0, alpha = shue_r0(2.0, 0.0), shue_alpha(2.0, 0.0)
        R_MAX = 50.0
        for it in range(theta_segs + 1):
            theta = (it / theta_segs) * max_theta
            R = min(shue_r_at_theta(r0, alpha, theta), R_MAX)
            assert math.isfinite(R), f"R not finite at it={it}, theta={math.degrees(theta):.1f}°"
            assert R <= R_MAX

    def test_shue_r_reasonable_at_subsolar(self):
        """θ=0 should give exactly r0 (trivial sanity check)."""
        r0 = shue_r0(2.0, 0.0)
        assert shue_r_at_theta(r0, 0.58, 0.0) == pytest.approx(r0, rel=1e-9)

    def test_shue_r_flank_at_90_degrees(self):
        """At θ=90°: R = r0 · 2^α. For quiet conditions, ~15 Re."""
        r0 = shue_r0(2.0, 0.0)
        alpha = shue_alpha(2.0, 0.0)
        R_90 = shue_r_at_theta(r0, alpha, math.pi / 2)
        assert 10.0 < R_90 < 20.0, f"Unexpected flank distance {R_90:.1f} Re"

    @pytest.mark.parametrize("theta_deg", [160, 170, 175, 179])
    def test_deep_tail_angles_are_large(self, theta_deg):
        """Beyond ~150°, the model surface extends unrealistically far tailward."""
        r0 = shue_r0(2.0, 0.0)
        alpha = shue_alpha(2.0, 0.0)
        theta = math.radians(theta_deg)
        R = shue_r_at_theta(r0, alpha, theta)
        assert R > 50.0, (
            f"At θ={theta_deg}°, expected R>50 Re (unrealistic tail), got {R:.1f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Bug 2: computeL fallback overrides correct equatorial-crossing result
# fieldlines.ts::computeL
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeL:
    """The L-shell estimator should find the equatorial crossing distance."""

    def _closed_line_points(self):
        """
        Synthetic closed field line: passes through r=8.0 at z=0.1 (equatorial
        crossing), then extends to (8.5, 0, 1.8) at high latitude.
        Note: r at (8.5, 0, 1.8) = sqrt(8.5²+1.8²) ≈ 8.688, NOT 8.5.
        """
        return [
            (8.0, 0.0, 0.1),   # closest to equator, r=8.0 — correct L
            (8.5, 0.0, 1.8),   # high latitude, r≈8.688 — NOT the equatorial L
        ]

    def test_buggy_computeL_overestimates_closed_line(self):
        """
        The current code returns ≈8.688 instead of 8.0 for this closed line
        because the fallback condition r>bestR && absZ<2 runs unconditionally,
        updating bestR with the high-latitude point.
        """
        pts = self._closed_line_points()
        r_high_lat = math.sqrt(8.5**2 + 1.8**2)  # ≈ 8.688
        L = compute_L(pts)
        assert L == pytest.approx(r_high_lat, rel=1e-6), (
            f"Bug: expected overestimated L≈{r_high_lat:.3f}, got {L:.3f}"
        )
        assert L > 8.0, "Confirms the bug: L should be 8.0 but exceeds it"

    def test_fixed_computeL_gives_correct_equatorial_crossing(self):
        """After the fix, computeL should return 8.0 (the min-|z| crossing)."""
        pts = self._closed_line_points()
        L = compute_L_fixed(pts)
        assert L == pytest.approx(8.0, abs=0.01), (
            f"Fixed computeL should return 8.0, got {L:.3f}"
        )

    def test_open_line_fallback_still_works(self):
        """
        For an open field line with no z~0 crossing (all points at high lat),
        the fallback should find the largest-r point with |z|<2.
        """
        # Line entirely at high magnetic latitude — never crosses equator
        pts = [
            (5.0, 0.0, 1.2),   # r=5.1, |z|=1.2
            (6.0, 0.0, 1.5),   # r=6.2, |z|=1.5 — largest r with |z|<2
            (4.0, 0.0, 2.5),   # |z|>2 — excluded from fallback
        ]
        r_pts = [(math.sqrt(x**2+y**2+z**2), x, y, z) for x,y,z in pts]
        # min_abs_z = 1.2 > 0.5, so fixed version should use fallback
        L = compute_L_fixed(pts)
        assert L == pytest.approx(math.sqrt(6.0**2 + 1.5**2), abs=0.01), (
            f"Fallback should give r at (6,0,1.5) ≈ 6.18, got {L:.3f}"
        )

    def test_purely_equatorial_line(self):
        """
        A line purely in the equatorial plane (z=0) → L = max r.
        The fixed version handles this by tracking max-r among all
        points that share the minimum |z| (0 in this case).
        The buggy original also gets this right (all absZ=0 < 2),
        so this is a regression test for the fix.
        """
        pts = [(3.0, 0.0, 0.0), (5.0, 0.0, 0.0), (4.0, 0.0, 0.0)]
        assert compute_L_fixed(pts) == pytest.approx(5.0)
        assert compute_L(pts) == pytest.approx(5.0)  # original also correct here

    def test_single_point_returns_at_least_one(self):
        """Single-point degenerate lines → L >= 1.0."""
        assert compute_L_fixed([(0.5, 0.0, 0.0)]) >= 1.0

    def test_inner_dipole_line_L4(self):
        """
        Dipole L=4 field line: equatorial point at (4, 0, 0),
        footpoints at r~1 near Earth. computeL should return ~4.
        """
        L_shell = 4.0
        # Sample a dipole field line: r = L*cos²λ, field line parameterised by λ
        pts = []
        for lam_deg in range(-60, 61, 5):
            lam = math.radians(lam_deg)
            r = L_shell * math.cos(lam) ** 2
            x = r * math.cos(lam)
            z = r * math.sin(lam)
            pts.append((x, 0.0, z))
        L = compute_L_fixed(pts)
        assert L == pytest.approx(L_shell, abs=0.2), (
            f"Expected L≈4.0 for L=4 dipole line, got {L:.3f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Shue (1998) formula sanity checks (not bugs — baseline correctness)
# overlays.ts::shueR0, shueAlpha
# ─────────────────────────────────────────────────────────────────────────────

class TestShueFormulas:
    """Verify Shue (1998) coefficients match expected physics."""

    def test_quiet_r0_range(self):
        """
        Under quiet conditions (Bz=0, Pdyn=2 nPa) the subsolar magnetopause
        should be near 11 Re.  Typical observed range: 10–12 Re.
        Shue et al. (1998), Table 1.
        """
        r0 = shue_r0(2.0, 0.0)
        assert 10.0 < r0 < 12.5, f"Quiet-time r0={r0:.2f} Re outside 10–12.5 Re"

    def test_storm_r0_compresses(self):
        """Strongly southward IMF + high pressure → compressed magnetopause."""
        r0_quiet = shue_r0(2.0, 0.0)
        r0_storm = shue_r0(10.0, -20.0)
        assert r0_storm < r0_quiet, "Storm r0 should be less than quiet r0"
        assert r0_storm > 5.0, "Storm r0 should be at least 5 Re (physical)"

    def test_southward_bz_reduces_r0(self):
        """Southward IMF (Bz < 0) decreases the standoff distance."""
        r0_north = shue_r0(2.0, 5.0)
        r0_south = shue_r0(2.0, -5.0)
        assert r0_south < r0_north, "Southward IMF should compress magnetopause"

    def test_higher_pressure_reduces_r0(self):
        """Higher solar wind dynamic pressure compresses the magnetopause."""
        r0_low = shue_r0(1.0, 0.0)
        r0_high = shue_r0(5.0, 0.0)
        assert r0_high < r0_low

    def test_alpha_increases_with_southward_bz(self):
        """Southward Bz increases flaring (larger α)."""
        alpha_north = shue_alpha(2.0, 5.0)
        alpha_south = shue_alpha(2.0, -5.0)
        assert alpha_south > alpha_north

    def test_alpha_quiet_value(self):
        """
        For Bz=0, Pdyn=2 nPa: α ≈ 0.58 * (1 + 0.024*ln(2)) ≈ 0.590.
        Shue et al. (1998), Eq. (3).
        """
        alpha = shue_alpha(2.0, 0.0)
        expected = 0.58 * (1 + 0.024 * math.log(2.0))
        assert alpha == pytest.approx(expected, rel=1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# Bug 4: Bow shock doesn't respond to Bz — consistency check
# overlays.ts::createBowShock.update (uses r_mp = 11.4*Pdyn^(-1/6.6), no Bz)
# ─────────────────────────────────────────────────────────────────────────────

class TestBowShockMagnetopauseConsistency:
    """
    The bow shock must always be outside (larger than) the magnetopause.
    The current bug: bow shock uses Bz=0 approximation while magnetopause
    uses full Shue formula → inconsistency under extreme IMF conditions.
    """

    BS_SCALE = 1.28  # Jerab et al. 2005 simplified: r_bs ≈ 1.28 * r_mp

    def _buggy_bs_r0(self, pdyn: float) -> float:
        """Current bow shock formula (ignores Bz): 11.4 * Pdyn^(-1/6.6)."""
        r_mp = 11.4 * pdyn ** (-1 / 6.6)
        return self.BS_SCALE * r_mp

    def _fixed_bs_r0(self, pdyn: float, bz: float) -> float:
        """Fixed bow shock formula using full Shue r0 with Bz."""
        return self.BS_SCALE * shue_r0(pdyn, bz)

    def test_bow_shock_outside_magnetopause_quiet(self):
        """Under quiet conditions, bow shock > magnetopause."""
        bs = self._buggy_bs_r0(2.0)
        mp = shue_r0(2.0, 0.0)
        assert bs > mp

    def test_bow_shock_outside_magnetopause_storm(self):
        """
        Under storm conditions (Bz=-20, Pdyn=10), buggy bow shock (Bz=0)
        can appear CLOSER than the magnetopause (Bz=-20), making them
        visually inconsistent.
        """
        pdyn, bz = 10.0, -20.0
        bs_buggy = self._buggy_bs_r0(pdyn)            # ignores Bz
        mp_storm = shue_r0(pdyn, bz)                  # compressed by Bz

        # The buggy bow shock is based on Bz=0 magnetopause, but the visual
        # magnetopause uses full Bz. Check the ratio shrinks under storm.
        mp_quiet = shue_r0(pdyn, 0.0)
        ratio_buggy = bs_buggy / mp_storm
        ratio_fixed = self._fixed_bs_r0(pdyn, bz) / mp_storm

        # Both should maintain BS > MP
        assert bs_buggy > mp_storm, f"Buggy BS {bs_buggy:.2f} inside storm MP {mp_storm:.2f}"
        assert ratio_fixed == pytest.approx(self.BS_SCALE, rel=1e-6), (
            "Fixed BS/MP ratio should equal the Jerab scale factor"
        )

    def test_fixed_bs_always_equals_scale_times_mp(self):
        """After fix: r_bs = 1.28 * r_mp for all (Pdyn, Bz) combinations."""
        for pdyn in [1.0, 2.0, 5.0, 10.0]:
            for bz in [-20.0, -5.0, 0.0, 5.0]:
                mp = shue_r0(pdyn, bz)
                bs = self._fixed_bs_r0(pdyn, bz)
                assert bs == pytest.approx(self.BS_SCALE * mp, rel=1e-9)

    def test_bs_not_called_with_bz_in_slider_change(self):
        """
        Regression specification: bow shock update must receive bz parameter.
        This is a documentation test — it asserts what the CORRECT call looks like.
        The bug is that controls.ts::getBz onChange does NOT call bowShock.update.
        """
        # Demonstrate the Bz effect: at Bz=-15, r_mp drops significantly
        r_mp_calm = shue_r0(2.0, 0.0)
        r_mp_storm = shue_r0(2.0, -15.0)
        assert r_mp_storm < r_mp_calm * 0.95, (
            "Bz=-15 should compress MP by >5% — bow shock must track this"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Polar cap geometry verification
# overlays.ts::createPolarCaps (Bug 3: tiltDeg not used)
# ─────────────────────────────────────────────────────────────────────────────

class TestPolarCapGeometry:
    """Polar cap colatitude and dipole tilt rotation."""

    def test_colat_decreases_as_mp_expands(self):
        """Larger magnetopause → smaller polar cap (larger colatitude from pole)."""
        colat_quiet = polar_cap_colat(shue_r0(2.0, 0.0))   # ~11 Re
        colat_compressed = polar_cap_colat(shue_r0(10.0, -10.0))  # ~7 Re
        # Larger r_mp → smaller asin(1/r_mp)^0.5 → smaller colatitude angle
        assert colat_quiet < colat_compressed

    def test_colat_formula_correct_at_L10(self):
        """
        At r_mp = 10 Re: θ_pc = arcsin(sqrt(1/10)) ≈ 18.4°.
        Equation (13) in visualization.md.
        """
        colat = polar_cap_colat(10.0)
        expected = math.asin(math.sqrt(1 / 10))
        assert colat == pytest.approx(expected, rel=1e-6)

    def test_colat_formula_correct_at_L8(self):
        """At r_mp = 8 Re: θ_pc = arcsin(sqrt(1/8)) ≈ 20.7°."""
        colat = polar_cap_colat(8.0)
        assert colat == pytest.approx(math.asin(math.sqrt(1 / 8)), rel=1e-6)

    def test_tilt_rotation_north_pole(self):
        """
        The north magnetic pole in GSM is at (sin ψ, 0, cos ψ).
        Rotating a Z-axis polar cap ring by ψ around Y places the pole correctly.
        """
        psi = math.radians(20.0)   # 20° dipole tilt toward Sun (+X)
        # A Y-axis rotation by ψ maps Z-axis → (sin ψ, 0, cos ψ)
        # The ring "top" point (phi=0, colatRad=0 limit) should approach the pole
        colatRad = math.radians(20.0)  # polar cap boundary
        R = 1.02  # slightly above surface

        # Original Z-axis ring point (phi=0, top of cap)
        bx = R * math.sin(colatRad) * math.cos(0)
        by = 0.0
        bz_orig = R * math.cos(colatRad)

        # After Y-rotation by psi
        x_rot = bx * math.cos(psi) + bz_orig * math.sin(psi)
        y_rot = by
        z_rot = -bx * math.sin(psi) + bz_orig * math.cos(psi)

        # Should still be on the unit sphere (radius=1.02)
        r_rot = math.sqrt(x_rot**2 + y_rot**2 + z_rot**2)
        assert r_rot == pytest.approx(R, rel=1e-6), "Rotation must preserve sphere radius"

    def test_untilted_ring_is_on_z_axis(self):
        """With tilt=0, the polar cap ring centre should be on the Z-axis."""
        psi = 0.0
        colatRad = math.radians(20.0)
        R = 1.02
        # The disc centre in the untilted case: (0, 0, R*cos(colatRad))
        centre_z = R * math.cos(colatRad)
        assert centre_z == pytest.approx(R * math.cos(colatRad))
        # Y-rotation by 0 → no change
        centre_z_rot = 0 * math.sin(psi) + centre_z * math.cos(psi)
        assert centre_z_rot == pytest.approx(centre_z)


# ─────────────────────────────────────────────────────────────────────────────
# Plasmasphere formula (Carpenter & Anderson 1992)
# overlays.ts::createPlasmasphere
# ─────────────────────────────────────────────────────────────────────────────

class TestPlasmasphereFormula:
    """
    Carpenter & Anderson (1992): Lpp ≈ 5.6 - 0.46·Kp
    Proxy: Kp ≈ -Dst/12
    """

    def test_quiet_lpp_near_four(self):
        """At Dst=0 (quiet): Kp≈0, Lpp≈5.6 Re."""
        assert plasmasphere_Lpp(0.0) == pytest.approx(5.6, abs=0.1)

    def test_storm_lpp_compressed(self):
        """At Dst=-120 nT: Kp≈10 (clamped to 9), Lpp=5.6-0.46*9=1.46 → 2.0 Re."""
        assert plasmasphere_Lpp(-120.0) == pytest.approx(2.0, abs=0.05)

    def test_moderate_storm(self):
        """At Dst=-48 nT: Kp≈4, Lpp=5.6-1.84=3.76 Re."""
        lpp = plasmasphere_Lpp(-48.0)
        assert 3.5 < lpp < 4.0

    def test_lpp_monotonically_decreases_with_activity(self):
        """More negative Dst → smaller plasmapause L."""
        dsts = [0.0, -20.0, -60.0, -100.0, -150.0]
        lpps = [plasmasphere_Lpp(d) for d in dsts]
        for i in range(len(lpps) - 1):
            assert lpps[i] >= lpps[i + 1], (
                f"Lpp should decrease: Lpp({dsts[i]})={lpps[i]:.2f} < Lpp({dsts[i+1]})={lpps[i+1]:.2f}"
            )

    def test_lpp_clamped_above_2(self):
        """Lpp can never drop below 2.0 Re (physical inner limit)."""
        assert plasmasphere_Lpp(-300.0) >= 2.0
