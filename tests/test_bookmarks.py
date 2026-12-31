"""Tests for bookmark discovery, merging and caching."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bookmark_app import config, mcp_server, ui
from bookmark_app.bookmarks import (
    load_cache,
    load_chrome_bookmarks,
    merge_bookmarks,
    save_cache,
)


def _write(path, *names):
    children = [{"name": n, "url": f"https://example.com/{n}"} for n in names]
    data = {"roots": {"bookmark_bar": {"children": children}}}
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.delenv("BOOKMARKS_PATH", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(config, "_chrome_profile_dir", lambda: tmp_path)
    return tmp_path


def _names():
    return [b["name"] for b in load_chrome_bookmarks()]


def test_finds_account_bookmarks_when_there_is_no_local_file(profile):
    _write(profile / "AccountBookmarks", "synced")
    config.validate_config()
    assert _names() == ["synced"]


def test_combines_both_files_without_exact_duplicates(profile):
    _write(profile / "Bookmarks", "local", "both")
    _write(profile / "AccountBookmarks", "both", "synced")
    assert _names() == ["local", "both", "synced"]


def test_explicit_path_wins(profile, tmp_path, monkeypatch):
    _write(profile / "Bookmarks", "local")
    _write(tmp_path / "custom.json", "custom")
    monkeypatch.setenv("BOOKMARKS_PATH", str(tmp_path / "custom.json"))
    assert _names() == ["custom"]


def test_missing_files_fail_validation(profile):
    with pytest.raises(FileNotFoundError, match="BOOKMARKS_PATH"):
        config.validate_config()


def test_merge_uses_current_name_and_folder_but_keeps_description():
    cached = [{"folder": "/Old", "name": "Old", "url": "u", "description": "d"}]
    fresh = [{"folder": "/New", "name": "New", "url": "u"}]
    assert merge_bookmarks(fresh, cached) == [
        {"folder": "/New", "name": "New", "url": "u", "description": "d"}
    ]
    assert "description" not in fresh[0]


def test_failed_save_keeps_the_previous_cache(tmp_path):
    path = str(tmp_path / "cache.json")
    save_cache([{"name": "good"}], path)
    with pytest.raises(TypeError):
        save_cache([{"name": object()}], path)
    assert load_cache(path) == [{"name": "good"}]


def test_refresh_with_missing_files_keeps_the_cache(profile, monkeypatch):
    cache = profile / "cache.json"
    save_cache([{"folder": "", "name": "a", "url": "u", "description": "paid"}], cache)
    monkeypatch.setattr(config, "BOOKMARKS_CACHE_PATH", str(cache))
    with pytest.raises(FileNotFoundError):
        mcp_server._build_app_state()
    assert load_cache(cache)[0]["description"] == "paid"


@pytest.mark.parametrize("start", [mcp_server._build_app_state, ui.main])
def test_empty_chrome_file_keeps_the_cache(start, profile, monkeypatch):
    _write(profile / "Bookmarks")
    cache = profile / "cache.json"
    save_cache([{"folder": "", "name": "a", "url": "u", "description": "paid"}], cache)
    monkeypatch.setattr(config, "BOOKMARKS_CACHE_PATH", str(cache))
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", str(profile / "store"))
    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.setattr(config, "setup_logging", lambda: None)
    with pytest.raises(ValueError, match="no bookmarks"):
        start()
    assert load_cache(cache)[0]["description"] == "paid"


def test_data_files_do_not_depend_on_the_launch_folder(tmp_path):
    code = (
        "from bookmark_app import config; "
        "print(config.BOOKMARKS_CACHE_PATH, config.VECTOR_STORE_DIR)"
    )
    root = Path(config.__file__).parents[1]
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.split() == [
        str(root / "all_bookmarks.json"),
        str(root / "vector_store"),
    ]
