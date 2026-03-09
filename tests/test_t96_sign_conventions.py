import numpy as np

from src.tsyganenko.params import TsyParams
from src.tsyganenko.t96 import t96_field, t96_field_gpu


def test_dipole_bz_positive_subsolar_equator_cpu():
    """
    GSM convention check (project-specific): at subsolar equator (x>0, z=0),
    Bz should be positive for the internal dipole contribution.
    """
    params = TsyParams(pdyn=2.0, dst=0.0, by_imf=0.0, bz_imf=0.0, dipole_tilt=0.0)
    pos = np.array([[2.0, 0.0, 0.0]], dtype=np.float64)
    B = t96_field(pos, params)
    assert B.shape == (1, 3)
    assert B[0, 2] > 0.0


def test_dipole_bz_positive_subsolar_equator_gpu_matches_cpu():
    params = TsyParams(pdyn=2.0, dst=0.0, by_imf=0.0, bz_imf=0.0, dipole_tilt=0.0)
    pos = np.array([[2.0, 0.0, 0.0]], dtype=np.float64)

    B_cpu = t96_field(pos, params)
    B_gpu = t96_field_gpu(pos, params, device="cpu")  # always available

    np.testing.assert_allclose(B_gpu, B_cpu, rtol=0.0, atol=0.0)
