"""Tests for configuration."""

import logging

from bookmark_app import config


def test_log_level_applies_after_a_library_configured_logging(monkeypatch):
    root = logging.getLogger()
    # Copies, so the handlers pytest installed come back afterwards.
    monkeypatch.setattr(root, "handlers", [logging.NullHandler()])
    monkeypatch.setattr(root, "level", logging.INFO)
    monkeypatch.setattr(config, "LOG_LEVEL", "ERROR")
    config.setup_logging()
    assert root.level == logging.ERROR
