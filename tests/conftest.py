import pytest


@pytest.fixture(autouse=True)
def _isolated_trust(monkeypatch, tmp_path_factory, request):
    """Tests write their own agents.yaml; trust them unless a test opts into the real check."""
    if "real_trust" not in request.keywords:
        monkeypatch.setenv("ORCH_TRUST_LOCAL_CONFIG", "1")
