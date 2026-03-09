import pytest

t96 = pytest.importorskip("src.tsyganenko.t96")

T96 = getattr(t96, "T96", None)
if T96 is None:
    pytest.skip("T96 class not implemented/exported in src.tsyganenko.t96", allow_module_level=True)


def test_t96_smoke():
    # Minimal smoke test once T96 exists; details belong in the T96 implementation task.
    model = T96()
    assert model is not None
