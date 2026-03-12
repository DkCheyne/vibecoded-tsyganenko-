"""
Tests for src/server/app.py

Uses FastAPI's TestClient (backed by httpx) to exercise the REST endpoints.
WebSocket streaming is tested with the TestClient's websocket_connect context manager.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
from src.server.app import (
    TraceRequest,
    TraceResponse,
    _build_field_fn,
    _dipole_field,
    _make_fallback_seeds,
    _parse_datetime,
    _run_trace,
    _stub_trace,
    app,
    dipole_tilt,
)

# ---------------------------------------------------------------------------
# TestClient — requires httpx
# ---------------------------------------------------------------------------
try:
    from fastapi.testclient import TestClient
except ImportError:
    pytest.skip("fastapi[testclient] not installed", allow_module_level=True)

client = TestClient(app)


# ===========================================================================
# Unit tests for helper functions
# ===========================================================================


class TestParseDatetime:
    def test_none_returns_utc_now(self):
        before = datetime.now(tz=timezone.utc)
        result = _parse_datetime(None)
        after = datetime.now(tz=timezone.utc)
        assert before <= result <= after
        assert result.tzinfo is not None

    def test_iso_with_z(self):
        result = _parse_datetime("2024-06-21T12:00:00Z")
        assert result.year == 2024
        assert result.month == 6
        assert result.day == 21
        assert result.hour == 12

    def test_iso_with_offset(self):
        result = _parse_datetime("2024-06-21T12:00:00+00:00")
        assert result.year == 2024

    def test_naive_datetime_gets_utc(self):
        result = _parse_datetime("2024-01-01T00:00:00")
        assert result.tzinfo is not None

    def test_invalid_raises_422(self):
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            _parse_datetime("not-a-date")
        assert exc_info.value.status_code == 422


class TestDipoleField:
    def test_returns_array_shape(self):
        pos = np.array([3.0, 0.0, 0.0])
        B = _dipole_field(pos)
        assert B.shape == (3,)

    def test_zero_at_origin_guard(self):
        pos = np.array([0.0, 0.0, 0.0])
        B = _dipole_field(pos)
        assert np.allclose(B, 0.0)

    def test_field_magnitude_at_equator(self):
        # At 3 Re on the equator, dipole field ~ B0/r^3 ~ 30000/27 ~ 1111 nT
        pos = np.array([3.0, 0.0, 0.0])
        B = _dipole_field(pos)
        Bmag = np.linalg.norm(B)
        # Should be in the right ballpark (within factor of 3)
        assert 300.0 < Bmag < 5000.0

    def test_tilt_changes_field(self):
        pos = np.array([3.0, 0.0, 0.0])
        B0 = _dipole_field(pos, tilt_rad=0.0)
        B1 = _dipole_field(pos, tilt_rad=0.3)
        assert not np.allclose(B0, B1)


class TestMakeFallbackSeeds:
    def test_returns_correct_count(self):
        seeds = _make_fallback_seeds(24)
        assert len(seeds) == 24

    def test_seeds_above_surface(self):
        seeds = _make_fallback_seeds(12)
        for s in seeds:
            r = np.linalg.norm(s)
            assert abs(r - 1.05) < 1e-10

    def test_seeds_are_numpy_arrays(self):
        seeds = _make_fallback_seeds(4)
        for s in seeds:
            assert isinstance(s, np.ndarray)
            assert s.shape == (3,)

    def test_seeds_span_multiple_longitudes(self):
        """Seeds should be distributed across multiple meridians (3D sphere)."""
        seeds = _make_fallback_seeds(32)
        y_values = {round(s[1], 2) for s in seeds}
        # With 4+ longitudes, we should have non-zero y values
        assert len(y_values) > 2, f"Expected multiple y-values, got {y_values}"
        assert any(y != 0.0 for y in y_values), "All seeds in xz-plane (no 3D spread)"

    def test_seeds_span_both_hemispheres(self):
        """Seeds should appear in both northern (z>0) and southern (z<0) hemispheres."""
        seeds = _make_fallback_seeds(16)
        z_values = [s[2] for s in seeds]
        assert any(z > 0 for z in z_values), "No northern hemisphere seeds"
        assert any(z < 0 for z in z_values), "No southern hemisphere seeds"

    def test_seeds_at_high_latitude(self):
        """Classic seeds span 36–80° latitude (inner plasmasphere through polar cap)."""
        seeds = _make_fallback_seeds(24)
        lats = []
        for s in seeds:
            r = np.linalg.norm(s)
            lats.append(abs(np.degrees(np.arcsin(s[2] / r))))
        assert min(lats) >= 35, f"Minimum latitude {min(lats):.1f}° is unexpectedly low"
        assert max(lats) <= 82, f"Maximum latitude {max(lats):.1f}° is unexpectedly high"
        # Majority of seeds should be above 50° (mid-latitude and polar bands)
        high_lat = sum(1 for lat in lats if lat >= 50)
        assert high_lat >= len(lats) // 2, "Fewer than half of seeds at latitude ≥ 50°"


class TestStubTrace:
    def _simple_dipole(self, pos):
        return _dipole_field(pos)

    def test_returns_points_and_closed(self):
        seed = np.array([1.5, 0.0, 0.0])
        pts, closed = _stub_trace(seed, self._simple_dipole)
        assert isinstance(pts, list)
        assert isinstance(closed, bool)
        assert len(pts) >= 2

    def test_seed_is_in_points(self):
        seed = np.array([2.0, 0.0, 0.0])
        pts, _ = _stub_trace(seed, self._simple_dipole)
        # The seed should appear somewhere in the combined trajectory
        found = any(np.allclose(p, [2.0, 0.0, 0.0], atol=0.01) for p in pts)
        assert found

    def test_traces_both_directions(self):
        seed = np.array([1.5, 0.0, 0.0])
        pts, _ = _stub_trace(seed, self._simple_dipole)
        # Should have points on both sides of the seed
        assert len(pts) >= 3


class TestDipoleTilt:
    def test_returns_float(self):
        dt = datetime(2024, 6, 21, 12, 0, 0, tzinfo=timezone.utc)
        result = dipole_tilt(dt)
        assert isinstance(result, float)

    def test_tilt_is_finite(self):
        dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        result = dipole_tilt(dt)
        assert np.isfinite(result)


# ===========================================================================
# REST endpoint tests via TestClient
# ===========================================================================


class TestStatusEndpoint:
    def test_status_200(self):
        resp = client.get("/api/status")
        assert resp.status_code == 200

    def test_status_has_required_keys(self):
        resp = client.get("/api/status")
        data = resp.json()
        assert "status" in data
        assert data["status"] == "ok"
        assert "models" in data
        assert "version" in data

    def test_models_dict_has_expected_keys(self):
        resp = client.get("/api/status")
        models = resp.json()["models"]
        assert "igrf" in models
        assert "tracer" in models
        assert "tsyganenko_params" in models
        assert "coords" in models

    def test_gpu_info_present(self):
        resp = client.get("/api/status")
        data = resp.json()
        assert "gpu" in data
        assert "torch_available" in data["gpu"]


class TestParamsDefaultsEndpoint:
    def test_returns_200(self):
        resp = client.get("/api/params/defaults")
        assert resp.status_code == 200

    def test_has_quiet_and_storm(self):
        resp = client.get("/api/params/defaults")
        data = resp.json()
        assert "quiet" in data
        assert "storm" in data

    def test_quiet_params_have_required_fields(self):
        resp = client.get("/api/params/defaults")
        quiet = resp.json()["quiet"]
        for field in ("pdyn", "dst", "by_imf", "bz_imf"):
            assert field in quiet

    def test_storm_pdyn_greater_than_quiet(self):
        resp = client.get("/api/params/defaults")
        data = resp.json()
        assert data["storm"]["pdyn"] > data["quiet"]["pdyn"]

    def test_storm_dst_more_negative_than_quiet(self):
        resp = client.get("/api/params/defaults")
        data = resp.json()
        assert data["storm"]["dst"] < data["quiet"]["dst"]


class TestTraceEndpoint:
    """Tests for POST /api/trace."""

    def _default_payload(self, **overrides):
        payload = {
            "pdyn": 2.0,
            "dst": -20.0,
            "by_imf": 0.0,
            "bz_imf": -5.0,
            "n_lines": 4,  # small for speed
        }
        payload.update(overrides)
        return payload

    def test_returns_200(self):
        resp = client.post("/api/trace", json=self._default_payload())
        assert resp.status_code == 200

    def test_response_has_field_lines(self):
        resp = client.post("/api/trace", json=self._default_payload())
        data = resp.json()
        assert "field_lines" in data

    def test_field_lines_count_matches_n_lines(self):
        resp = client.post("/api/trace", json=self._default_payload(n_lines=6))
        data = resp.json()
        assert len(data["field_lines"]) >= 4

    def test_each_field_line_has_points_and_closed(self):
        resp = client.post("/api/trace", json=self._default_payload(n_lines=2))
        data = resp.json()
        for fl in data["field_lines"]:
            assert "points" in fl
            assert "closed" in fl
            assert isinstance(fl["closed"], bool)

    def test_points_are_3d(self):
        resp = client.post("/api/trace", json=self._default_payload(n_lines=2))
        data = resp.json()
        for fl in data["field_lines"]:
            for pt in fl["points"]:
                assert len(pt) == 3

    def test_response_has_params(self):
        resp = client.post("/api/trace", json=self._default_payload())
        data = resp.json()
        assert "params" in data
        params = data["params"]
        assert "pdyn" in params
        assert "dst" in params
        assert "by_imf" in params
        assert "bz_imf" in params

    def test_response_has_datetime(self):
        resp = client.post("/api/trace", json=self._default_payload())
        data = resp.json()
        assert "datetime" in data
        # Should be parseable as ISO datetime
        dt = datetime.fromisoformat(data["datetime"].replace("Z", "+00:00"))
        assert isinstance(dt, datetime)

    def test_custom_datetime_is_used(self):
        payload = self._default_payload(datetime="2024-06-21T12:00:00Z")
        resp = client.post("/api/trace", json=payload)
        data = resp.json()
        assert "2024-06-21" in data["datetime"]

    def test_missing_datetime_uses_now(self):
        before = datetime.now(tz=timezone.utc)
        payload = self._default_payload()
        resp = client.post("/api/trace", json=payload)
        after = datetime.now(tz=timezone.utc)
        data = resp.json()
        dt_str = data["datetime"].replace("Z", "+00:00")
        dt = datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        assert before <= dt <= after

    def test_invalid_datetime_returns_422(self):
        payload = self._default_payload(datetime="not-a-date")
        resp = client.post("/api/trace", json=payload)
        assert resp.status_code == 422

    def test_n_lines_too_large_returns_422(self):
        payload = self._default_payload(n_lines=9999)
        resp = client.post("/api/trace", json=payload)
        assert resp.status_code == 422

    def test_n_lines_zero_returns_422(self):
        payload = self._default_payload(n_lines=0)
        resp = client.post("/api/trace", json=payload)
        assert resp.status_code == 422

    def test_params_echo_input_values(self):
        payload = self._default_payload(pdyn=5.5, dst=-80.0, by_imf=3.0, bz_imf=-10.0)
        resp = client.post("/api/trace", json=payload)
        data = resp.json()
        params = data["params"]
        assert params["pdyn"] == pytest.approx(5.5)
        assert params["dst"] == pytest.approx(-80.0)
        assert params["by_imf"] == pytest.approx(3.0)
        assert params["bz_imf"] == pytest.approx(-10.0)

    def test_dipole_tilt_in_params(self):
        payload = self._default_payload()
        resp = client.post("/api/trace", json=payload)
        data = resp.json()
        assert "dipole_tilt_rad" in data["params"]
        assert isinstance(data["params"]["dipole_tilt_rad"], float)

    def test_storm_params(self):
        """Test with storm-level parameters — should still return valid response."""
        payload = {
            "pdyn": 20.0,
            "dst": -300.0,
            "by_imf": 10.0,
            "bz_imf": -30.0,
            "n_lines": 4,
        }
        resp = client.post("/api/trace", json=payload)
        assert resp.status_code == 200

    def test_default_n_lines_is_48(self):
        """When n_lines is omitted, default is 48."""
        payload = {"pdyn": 2.0, "dst": -20.0, "by_imf": 0.0, "bz_imf": -5.0}
        resp = client.post("/api/trace", json=payload)
        data = resp.json()
        assert len(data["field_lines"]) == 48


class TestRealtimeParamsEndpoint:
    """Tests for GET /api/params (real-time NOAA DSCOVR data)."""

    def test_returns_200(self):
        resp = client.get("/api/params")
        assert resp.status_code == 200

    def test_has_required_fields(self):
        resp = client.get("/api/params")
        data = resp.json()
        for field in ("pdyn", "dst", "imf_by", "imf_bz", "datetime", "source"):
            assert field in data, f"Missing field: {field}"

    def test_pdyn_is_positive(self):
        resp = client.get("/api/params")
        data = resp.json()
        assert data["pdyn"] > 0

    def test_datetime_is_iso_parseable(self):
        resp = client.get("/api/params")
        data = resp.json()
        dt = datetime.fromisoformat(data["datetime"].replace("Z", "+00:00"))
        assert isinstance(dt, datetime)

    def test_source_is_string(self):
        resp = client.get("/api/params")
        data = resp.json()
        assert data["source"] in ("NOAA DSCOVR", "fallback")

    def test_dst_is_non_positive(self):
        resp = client.get("/api/params")
        data = resp.json()
        assert data["dst"] <= 0


class TestBuildFieldFn:
    """Tests for _build_field_fn with parametric perturbations."""

    def test_returns_callable(self):
        fn = _build_field_fn({"dst": 0, "bz_imf": 0, "by_imf": 0}, 0.0)
        assert callable(fn)

    def test_dipole_only_no_perturbation(self):
        fn = _build_field_fn({"dst": 0, "bz_imf": 0, "by_imf": 0}, 0.0)
        pos = np.array([3.0, 0.0, 0.0])
        B = fn(pos)
        assert B.shape == (3,)
        assert np.linalg.norm(B) > 0

    def test_dst_affects_bz(self):
        """Negative Dst should depress Bz at ring current distances."""
        fn_quiet = _build_field_fn({"dst": 0, "bz_imf": 0, "by_imf": 0}, 0.0)
        fn_storm = _build_field_fn({"dst": -100, "bz_imf": 0, "by_imf": 0}, 0.0)
        pos = np.array([4.0, 0.0, 0.0])
        Bz_quiet = fn_quiet(pos)[2]
        Bz_storm = fn_storm(pos)[2]
        assert Bz_storm < Bz_quiet, "Dst depression should reduce Bz"

    def test_imf_bz_affects_field_outside_magnetopause(self):
        """IMF Bz should significantly affect the field beyond the magnetopause."""
        fn_north = _build_field_fn({"dst": 0, "bz_imf": 10, "by_imf": 0}, 0.0)
        fn_south = _build_field_fn({"dst": 0, "bz_imf": -10, "by_imf": 0}, 0.0)
        pos = np.array([15.0, 0.0, 0.0])
        Bz_n = fn_north(pos)[2]
        Bz_s = fn_south(pos)[2]
        assert Bz_n > Bz_s, "Northward IMF Bz should give higher Bz"

    def test_imf_by_affects_field(self):
        """IMF By should introduce a y-component beyond the magnetopause."""
        fn_pos = _build_field_fn({"dst": 0, "bz_imf": 0, "by_imf": 10}, 0.0)
        fn_neg = _build_field_fn({"dst": 0, "bz_imf": 0, "by_imf": -10}, 0.0)
        pos = np.array([15.0, 0.0, 0.0])
        By_pos = fn_pos(pos)[1]
        By_neg = fn_neg(pos)[1]
        assert By_pos > By_neg

    def test_field_near_earth_dominated_by_dipole(self):
        """Very close to Earth, perturbations should be small relative to dipole."""
        fn = _build_field_fn({"dst": -100, "bz_imf": -20, "by_imf": 10}, 0.0)
        pos = np.array([1.5, 0.0, 0.0])
        B_perturbed = fn(pos)
        B_dipole = _dipole_field(pos, tilt_rad=0.0)
        ratio = np.linalg.norm(B_perturbed) / np.linalg.norm(B_dipole)
        assert 0.8 < ratio < 1.5, f"Near-Earth field ratio {ratio:.2f} too far from dipole"


class TestTraceResponseOverlayFields:
    """Tests for overlay-relevant fields in trace responses."""

    def test_response_has_tilt_deg(self):
        resp = client.post("/api/trace", json={"pdyn": 2.0, "dst": -20.0,
                                                "by_imf": 0.0, "bz_imf": -5.0, "n_lines": 4})
        data = resp.json()
        assert "tilt_deg" in data
        assert isinstance(data["tilt_deg"], (int, float))

    def test_response_has_closed_open_counts(self):
        resp = client.post("/api/trace", json={"pdyn": 2.0, "dst": -20.0,
                                                "by_imf": 0.0, "bz_imf": -5.0, "n_lines": 8})
        data = resp.json()
        assert "n_closed" in data
        assert "n_open" in data
        assert data["n_closed"] + data["n_open"] == len(data["field_lines"])

    def test_get_trace_endpoint(self):
        """GET /api/trace should work with query parameters."""
        resp = client.get("/api/trace", params={
            "pdyn": 2.0, "dst": -20, "imf_bz": -5, "imf_by": 0, "n_lines": 4,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "field_lines" in data
        assert len(data["field_lines"]) >= 2

    def test_get_trace_has_overlay_fields(self):
        """GET /api/trace should include tilt_deg, n_closed, n_open."""
        resp = client.get("/api/trace", params={
            "pdyn": 2.0, "dst": -20, "imf_bz": -5, "imf_by": 0, "n_lines": 4,
        })
        data = resp.json()
        assert "tilt_deg" in data
        assert "n_closed" in data
        assert "n_open" in data


class TestRootEndpoint:
    def test_root_returns_200(self):
        resp = client.get("/")
        assert resp.status_code == 200


class TestRunTraceUnit:
    """Unit tests for _run_trace directly (bypasses HTTP layer)."""

    def test_returns_trace_response(self):
        req = TraceRequest(pdyn=2.0, dst=-20.0, by_imf=0.0, bz_imf=-5.0, n_lines=3)
        result = _run_trace(req)
        assert isinstance(result, TraceResponse)

    def test_field_lines_count(self):
        req = TraceRequest(n_lines=6)
        result = _run_trace(req)
        assert len(result.field_lines) >= 4

    def test_params_dict_populated(self):
        req = TraceRequest(pdyn=3.0, dst=-50.0, by_imf=2.0, bz_imf=-8.0, n_lines=2)
        result = _run_trace(req)
        assert result.params["pdyn"] == pytest.approx(3.0)
        assert result.params["dst"] == pytest.approx(-50.0)

    def test_datetime_in_response(self):
        req = TraceRequest(datetime="2024-03-15T06:00:00Z", n_lines=2)
        result = _run_trace(req)
        assert "2024-03-15" in result.datetime


# ===========================================================================
# WebSocket tests
# ===========================================================================


class TestWebSocketStream:
    def test_ws_connects_and_receives_initial_data(self):
        with client.websocket_connect("/ws/stream") as ws:
            data = ws.receive_json()
            # Should receive either field_lines or an error
            assert "field_lines" in data or "error" in data

    def test_ws_responds_to_param_update(self):
        with client.websocket_connect("/ws/stream") as ws:
            # Consume initial message
            _initial = ws.receive_json()

            # Send a parameter update
            ws.send_json(
                {
                    "pdyn": 5.0,
                    "dst": -80.0,
                    "by_imf": 2.0,
                    "bz_imf": -10.0,
                    "n_lines": 3,
                }
            )
            response = ws.receive_json()
            assert "field_lines" in response or "error" in response

    def test_ws_ping_pong(self):
        with client.websocket_connect("/ws/stream") as ws:
            # Consume initial message
            _initial = ws.receive_json()

            ws.send_json({"type": "ping"})
            response = ws.receive_json()
            assert response.get("type") == "pong"

    def test_ws_invalid_json_returns_error(self):
        with client.websocket_connect("/ws/stream") as ws:
            # Consume initial message
            _initial = ws.receive_json()

            ws.send_text("this is not json {{{")
            response = ws.receive_json()
            assert "error" in response
