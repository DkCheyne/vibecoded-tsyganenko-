import math
import pytest

from src.tsyganenko.params import TsyParams


def test_quiet_constructor():
    p = TsyParams.quiet()
    assert isinstance(p, TsyParams)
    p.validate()
    assert p.pdyn >= 0.0
    assert math.isfinite(p.dst)


def test_storm_constructor():
    p = TsyParams.storm()
    assert isinstance(p, TsyParams)
    p.validate()
    assert p.dst < 0.0
    assert p.bz_imf <= 0.0


def test_validate_rejects_nonfinite():
    with pytest.raises(ValueError, match="dst"):
        TsyParams(pdyn=2.0, dst=float("nan"), by_imf=0.0, bz_imf=0.0, dipole_tilt=0.0).validate()


def test_validate_rejects_negative_pdyn():
    with pytest.raises(ValueError, match="pdyn"):
        TsyParams(pdyn=-1.0, dst=0.0, by_imf=0.0, bz_imf=0.0, dipole_tilt=0.0).validate()


def test_validate_rejects_large_tilt():
    with pytest.raises(ValueError, match="dipole_tilt"):
        TsyParams(pdyn=2.0, dst=0.0, by_imf=0.0, bz_imf=0.0, dipole_tilt=2.0).validate()


def test_dataclass_is_frozen():
    p = TsyParams(pdyn=2.0, dst=-20.0, by_imf=1.0, bz_imf=-5.0)
    with pytest.raises((AttributeError, TypeError)):
        p.pdyn = 3.0  # type: ignore[misc]
