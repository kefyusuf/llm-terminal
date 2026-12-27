"""Read-only plans, durable reservations and verified completion contracts."""

import hashlib
from types import SimpleNamespace

import pytest

from llm_model_explorer.core.artifacts import hf_artifact_metadata
from llm_model_explorer.downloads.store import DownloadStore


def selection(repository="owner/repo", size=100):
    info = SimpleNamespace(
        sha="a" * 40,
        card_data={"license": "mit"},
        siblings=[SimpleNamespace(rfilename="model.gguf", size=size)],
    )
    metadata = hf_artifact_metadata(repository, "model.gguf", info)
    return {
        "source": "Hugging Face",
        "id": repository,
        "target_file": "model.gguf",
        "resolved_revision": "a" * 40,
        "artifact_metadata": metadata,
    }


def test_plan_does_not_create_destination_and_isolates_repositories(tmp_path, monkeypatch):
    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda *_: SimpleNamespace(free=10**9))
    root = tmp_path / "models"
    first = preflight.plan_hf_download(selection(), root)
    second = preflight.plan_hf_download(selection("other/repo"), root)
    assert first["allowed"]
    assert first["destination"] != second["destination"]
    assert first["size_bytes"] == 100
    assert first["required_bytes"] == 100 + preflight.DISK_SAFETY_MARGIN
    assert not root.exists()


def test_unknown_size_requires_explicit_acknowledgement(tmp_path, monkeypatch):
    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda *_: SimpleNamespace(free=10**9))
    assert not preflight.plan_hf_download(selection(size=None), tmp_path)["allowed"]
    accepted = preflight.plan_hf_download(selection(size=None), tmp_path, allow_unknown_size=True)
    assert accepted["allowed"]
    assert accepted["status"] == "unknown_size"
    assert accepted["required_bytes"] is None


def test_disk_reservations_are_transactional_and_survive_restart(tmp_path, monkeypatch):
    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(
        preflight.shutil,
        "disk_usage",
        lambda *_: SimpleNamespace(free=preflight.DISK_SAFETY_MARGIN + 150),
    )
    path = tmp_path / "jobs.db"
    store = DownloadStore(path)
    first, _ = store.upsert_job(selection(), models_dir=tmp_path / "models")
    reopened = DownloadStore(path)
    with pytest.raises(ValueError, match="insufficient_disk"):
        reopened.upsert_job(selection("other/repo"), models_dir=tmp_path / "models")
    assert reopened.get_job_by_target(first["target_id"])["download_plan"] == first["download_plan"]
    store.update_job(first["target_id"], status="failed")
    assert reopened.upsert_job(selection("other/repo"), models_dir=tmp_path / "models")[1]


@pytest.mark.parametrize("kind", ["missing", "wrong_size", "wrong_digest", "valid"])
def test_completion_requires_real_matching_artifact(tmp_path, kind):
    from llm_model_explorer.downloads.preflight import verify_hf_artifact

    if kind != "missing":
        (tmp_path / "model.gguf").write_bytes(b"content")
    size = 5 if kind == "wrong_size" else 7
    digest = "b" * 64 if kind == "wrong_digest" else hashlib.sha256(b"content").hexdigest()
    if kind == "valid":
        verify_hf_artifact(tmp_path, "model.gguf", size, digest)
    else:
        with pytest.raises(ValueError):
            verify_hf_artifact(tmp_path, "model.gguf", size, digest)


def test_linked_auxiliary_cache_blocks_plan(tmp_path, monkeypatch):
    from pathlib import Path

    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda *_: SimpleNamespace(free=10**9))
    plan = preflight.plan_hf_download(selection(), tmp_path / "models")
    job_root = Path(plan["model_directory"])
    job_root.mkdir(parents=True)
    target = tmp_path / "external-cache"
    target.mkdir()
    # Hard links are available without Windows symlink privileges.
    target_file = target / "shared"
    target_file.write_bytes(b"shared")
    (job_root / ".cache").mkdir()
    (job_root / ".cache" / "shared").hardlink_to(target_file)
    rejected = preflight.plan_hf_download(selection(), tmp_path / "models")
    assert not rejected["allowed"]
    assert rejected["status"] == "unsafe_destination"






def test_cli_offline_plan_has_versioned_json_and_no_queue(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    from llm_model_explorer import config
    from llm_model_explorer.cli import cli

    monkeypatch.setattr(config.settings, "hf_models_dir", tmp_path / "models")
    result = CliRunner().invoke(
        cli, ["download-plan", "owner/repo", "model.gguf", "--offline", "--json"]
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan["schema_version"] == 1
    assert plan["status"] == "unknown_size"
    assert not plan["allowed"]
    assert not (tmp_path / "models").exists()


def test_copied_hf_command_is_exact_and_pinned():
    from llm_model_explorer.downloads.preflight import hf_download_command

    command = hf_download_command(selection())
    assert "*.gguf" not in command
    assert "model.gguf" in command
    assert "a" * 40 in command
    assert "--revision" in command




def test_unusable_configured_root_blocks_plan(tmp_path, monkeypatch):
    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda *_: SimpleNamespace(free=10**9))
    root = tmp_path / "not-directory"
    root.write_text("data", encoding="utf-8")
    assert preflight.plan_hf_download(selection(), root)["status"] == "unsafe_destination"


def test_concurrent_services_cannot_overreserve_disk(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from llm_model_explorer.downloads import preflight

    monkeypatch.setattr(
        preflight.shutil,
        "disk_usage",
        lambda *_: SimpleNamespace(free=preflight.DISK_SAFETY_MARGIN + 150),
    )
    path = tmp_path / "jobs.db"
    stores = [DownloadStore(path), DownloadStore(path)]
    barrier = threading.Barrier(2)

    def enqueue(index):
        barrier.wait(timeout=5)
        try:
            stores[index].upsert_job(
                selection(f"owner/repo{index}"), models_dir=tmp_path / "models"
            )
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(enqueue, range(2))) == [False, True]


def test_powershell_command_uses_executable_syntax_and_quotes_apostrophes():
    from llm_model_explorer.downloads.preflight import hf_download_command

    model = {"source": "Hugging Face", "id": "owner/repo", "target_file": "model's.gguf"}
    command = hf_download_command(model, powershell=True)
    assert command.startswith("& '")
    assert "huggingface_hub.commands.huggingface_cli" in command
    assert "'model''s.gguf'" in command


def test_unknown_size_ui_click_is_explicit_acknowledgement():
    import asyncio

    from textual.app import App
    from textual.widgets import Button, Label

    from llm_model_explorer.app.modals import ModelDetailModal

    async def scenario():
        app = App()
        captured = []
        app.start_model_download = captured.append
        model = selection(size=None)
        model["name"] = "model"
        model["download_plan"] = {
            "status": "unknown_size",
            "allowed": False,
            "destination": "example",
        }
        async with app.run_test(size=(80, 50)) as pilot:
            app.push_screen(ModelDetailModal(model))
            await pilot.pause()
            assert "example" in str(app.screen.query_one("#download-plan-info", Label).render())
            button = app.screen.query_one("#download-btn", Button)
            assert not button.disabled
            button.scroll_visible()
            await pilot.pause()
            await pilot.click("#download-btn")
            assert captured[0]["allow_unknown_size"] is True

    asyncio.run(scenario())






@pytest.mark.parametrize("repository", [42, "a/b/c", "-flags", "../repo", "model name"])
def test_invalid_repository_is_rejected_before_queueing(tmp_path, repository):
    store = DownloadStore(tmp_path / "jobs.db")
    with pytest.raises(ValueError, match="repository"):
        store.upsert_job(
            {
                "source": "Hugging Face",
                "id": repository,
                "target_file": "model.gguf",
                "allow_unknown_size": True,
            },
            models_dir=tmp_path / "models",
        )
    assert store.list_jobs() == []


def test_offline_plan_preserves_requested_immutable_revision(tmp_path, monkeypatch):
    import json

    from click.testing import CliRunner

    from llm_model_explorer import config
    from llm_model_explorer.cli import cli

    monkeypatch.setattr(config.settings, "hf_models_dir", tmp_path / "models")
    result = CliRunner().invoke(
        cli,
        [
            "download-plan",
            "owner/repo",
            "model.gguf",
            "--offline",
            "--revision",
            "a" * 40,
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan["resolved_revision"] == "a" * 40
    assert plan["artifact_metadata"]["revision_origin"] == "requested"
