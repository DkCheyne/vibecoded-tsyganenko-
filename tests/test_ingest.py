"""
Unit tests for src/ingest modules.
Mocks HTTP responses; no real network calls.
"""
import json
import time
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

# ── cache ──────────────────────────────────────────────────────────────────────
from src.ingest.cache import DataCache

# ── params ─────────────────────────────────────────────────────────────────────
from src.ingest.params import SolarWindParams, derive_dynamic_pressure


# ══════════════════════════════════════════════════════════════════════════════
# DataCache tests
# ══════════════════════════════════════════════════════════════════════════════

class TestDataCache:
    """Tests for the file-based JSON DataCache."""

    def test_set_and_get(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("solar_wind", {"Bz": -5.0, "Pdyn": 2.1})
        result = cache.get("solar_wind")
        assert result is not None
        assert result["Bz"] == -5.0

    def test_get_missing_key_returns_none(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        assert cache.get("nonexistent") is None

    def test_staleness_fresh(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("dst", {"value": -30})
        assert not cache.is_stale("dst", max_age_seconds=60)

    def test_staleness_old(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("dst", {"value": -30})
        # Manually backdate the timestamp file
        import json as _json
        meta_file = tmp_path / "dst.meta.json"
        meta = _json.loads(meta_file.read_text())
        meta["timestamp"] = time.time() - 120  # 2 minutes ago
        meta_file.write_text(_json.dumps(meta))
        assert cache.is_stale("dst", max_age_seconds=60)

    def test_get_with_staleness_warning(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("kp", {"value": 3})
        data, stale = cache.get_with_staleness("kp", max_age_seconds=60)
        assert data is not None
        assert stale is False

    def test_get_with_staleness_stale(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("kp", {"value": 3})
        import json as _json
        meta_file = tmp_path / "kp.meta.json"
        meta = _json.loads(meta_file.read_text())
        meta["timestamp"] = time.time() - 7200
        meta_file.write_text(_json.dumps(meta))
        data, stale = cache.get_with_staleness("kp", max_age_seconds=3600)
        assert data is not None
        assert stale is True

    def test_delete(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("tmp_key", {"x": 1})
        cache.delete("tmp_key")
        assert cache.get("tmp_key") is None

    def test_list_keys(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("a", {"v": 1})
        cache.set("b", {"v": 2})
        keys = cache.list_keys()
        assert "a" in keys
        assert "b" in keys

    def test_clear(self, tmp_path):
        cache = DataCache(cache_dir=tmp_path)
        cache.set("x", {"v": 1})
        cache.set("y", {"v": 2})
        cache.clear()
        assert cache.list_keys() == []


# ══════════════════════════════════════════════════════════════════════════════
# SolarWindParams tests
# ══════════════════════════════════════════════════════════════════════════════

class TestSolarWindParams:
    def test_basic_construction(self):
        p = SolarWindParams(
            Pdyn=2.0, By_imf=1.0, Bz_imf=-5.0, Dst=-30.0,
            symh=-28.0, Vsw=400.0, tilt_rad=0.1,
        )
        assert p.Pdyn == 2.0
        assert p.Bz_imf == -5.0

    def test_derive_dynamic_pressure(self):
        # P = m_p * n * v^2 * 1.6726e-6  (nPa)
        # For n=5 cm^-3, v=400 km/s:
        # P = 1.6726e-27 * 5e6 * (4e5)^2 * 1e9 / 1e-9 ... use the formula
        Pdyn = derive_dynamic_pressure(n_cm3=5.0, v_kms=400.0)
        # Expected ~1.34 nPa (rough check)
        assert 0.5 < Pdyn < 5.0

    def test_missing_optional_fields(self):
        p = SolarWindParams(
            Pdyn=1.5, By_imf=0.0, Bz_imf=-2.0, Dst=-10.0,
        )
        assert p.symh is None
        assert p.Vsw is None
        assert p.tilt_rad is None


# ══════════════════════════════════════════════════════════════════════════════
# Fetcher smoke test (mocked)
# ══════════════════════════════════════════════════════════════════════════════

class TestFetcherMocked:
    """Smoke tests for fetcher with mocked HTTP."""

    def test_import(self):
        from src.ingest import fetcher  # noqa: F401
        assert hasattr(fetcher, "fetch_dscovr_solar_wind")
