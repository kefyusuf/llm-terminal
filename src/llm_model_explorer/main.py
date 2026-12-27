"""Application entry point for AI Model Explorer."""

import asyncio
import os

from llm_model_explorer.tui_app import AIModelViewer


def smoke_mode_enabled() -> bool:
    """Return whether process smoke mode is enabled."""
    return os.getenv("AIMODEL_SMOKE") == "1"


def run_smoke_check() -> int:
    """Boot the runtime viewer in Textual test mode and return its exit code."""

    async def _run() -> int:
        """Run the async Textual smoke session."""
        app = AIModelViewer()
        async with app.run_test() as pilot:
            await pilot.pause(1.5)
        return app.return_code or 0

    return asyncio.run(_run())


def main() -> int:
    """Run the main Textual application."""
    from llm_model_explorer.core.logging_ import setup_logging

    setup_logging()
    if smoke_mode_enabled():
        return run_smoke_check()
    AIModelViewer().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
