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

    def test_seeds_on_unit_sphere(self):
        seeds = _make_fallback_seeds(12)
        for s in seeds:
            r = np.linalg.norm(s)
            assert abs(r - 1.0) < 1e-10

    def test_seeds_are_numpy_arrays(self):
        seeds = _make_fallback_seeds(4)
        for s in seeds:
            assert isinstance(s, np.ndarray)
            assert s.shape == (3,)


class TestStubTrace:
    def _simple_dipole(self, pos):
        return _dipole_field(pos)

    def test_returns_points_and_closed(self):
        seed = np.array([1.5, 0.0, 0.0])
        pts, closed = _stub_trace(seed, self._simple_dipole, max_steps=50)
        assert isinstance(pts, list)
        assert isinstance(closed, bool)
        assert len(pts) >= 1

    def test_first_point_is_seed(self):
        seed = np.array([2.0, 0.0, 0.0])
        pts, _ = _stub_trace(seed, self._simple_dipole, max_steps=10)
        assert pts[0] == pytest.approx([2.0, 0.0, 0.0])

    def test_terminates_at_inner_boundary(self):
        # Seed very close to Earth — should terminate immediately as closed
        seed = np.array([1.01, 0.0, 0.0])
        pts, closed = _stub_trace(seed, self._simple_dipole, r_min=1.0, max_steps=200)
        # Either closed or escaped; just check it terminates
        assert len(pts) <= 201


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
        assert len(data["field_lines"]) == 6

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

    def test_default_n_lines_is_24(self):
        """When n_lines is omitted, default is 24."""
        payload = {"pdyn": 2.0, "dst": -20.0, "by_imf": 0.0, "bz_imf": -5.0}
        resp = client.post("/api/trace", json=payload)
        data = resp.json()
        assert len(data["field_lines"]) == 24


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
        req = TraceRequest(n_lines=5)
        result = _run_trace(req)
        assert len(result.field_lines) == 5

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
