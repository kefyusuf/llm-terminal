"""API path decoding, response headers and argument parsing (issue #190)."""

from __future__ import annotations

import json
import threading
import urllib.request
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from llm_model_explorer import api_server
from llm_model_explorer.api_server import DEFAULT_HOST, DEFAULT_PORT, ModelAPIHandler, create_server


@contextmanager
def _running_server():
    server = create_server(DEFAULT_HOST, 0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _get(port, path):
    with urllib.request.urlopen(f"http://{DEFAULT_HOST}:{port}{path}", timeout=5) as response:
        return response.headers, json.loads(response.read().decode("utf-8"))


def test_json_responses_disable_sniffing_and_caching():
    with _running_server() as port:
        headers, _ = _get(port, "/health")
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("Cache-Control") == "no-store"


def test_plan_path_is_percent_decoded_and_only_trailing_plan_removed():
    seen = []

    def fake_plan(self, model_name, params):
        seen.append(model_name)
        self._json_response({"ok": True})

    with patch.object(ModelAPIHandler, "_handle_plan", fake_plan), _running_server() as port:
        _get(port, "/api/v1/models/org%2Fplanner-7b/plan")
    assert seen == ["org/planner-7b"]


def test_scores_path_is_percent_decoded():
    seen = []

    def fake_scores(self, model_name):
        seen.append(model_name)
        self._json_response({"ok": True})

    with patch.object(ModelAPIHandler, "_handle_scores", fake_scores), _running_server() as port:
        _get(port, "/api/v1/scores/llama%203%208b")
    assert seen == ["llama 3 8b"]


def test_arg_parser_defaults_and_overrides():
    parser = api_server.build_arg_parser()
    defaults = parser.parse_args([])
    assert (defaults.host, defaults.port) == (DEFAULT_HOST, DEFAULT_PORT)
    custom = parser.parse_args(["--host", "0.0.0.0", "--port", "9000"])
    assert (custom.host, custom.port) == ("0.0.0.0", 9000)


@pytest.mark.parametrize("bad", ["0", "70000", "abc"])
def test_arg_parser_rejects_bad_ports(bad, capsys):
    with pytest.raises(SystemExit) as exc_info:
        api_server.build_arg_parser().parse_args(["--port", bad])
    assert exc_info.value.code == 2


def test_main_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc_info:
        api_server.main(["--help"])
    assert exc_info.value.code == 0
    assert "--host" in capsys.readouterr().out


def test_main_passes_host_and_port(monkeypatch):
    calls = []
    monkeypatch.setattr(api_server, "smoke_mode_enabled", lambda: False)
    monkeypatch.setattr(api_server, "run_server", lambda **kwargs: calls.append(kwargs))
    assert api_server.main(["--host", "127.0.0.1", "--port", "9001"]) == 0
    assert calls == [{"host": "127.0.0.1", "port": 9001}]
