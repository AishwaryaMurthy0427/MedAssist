from medassist.settings import load_settings


def test_defaults_load():
    s = load_settings()
    assert s.app.mode == "deterministic"
    assert s.scope.scope_top_n == 400
    assert s.retrieval.rrf_constant == 60
