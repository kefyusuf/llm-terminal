from llm_model_explorer import main


def test_main_invokes_app_run(monkeypatch):
    calls = []

    class _DummyViewer:
        def run(self):
            calls.append("run")

    monkeypatch.setattr(main, "AIModelViewer", _DummyViewer)
    assert main.main() == 0

    assert calls == ["run"]
