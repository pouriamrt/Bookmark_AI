"""Configuration, environment loading, and logging setup."""

import logging
import os
import platform
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults (overridable via environment variables)
# ---------------------------------------------------------------------------
LLM_MODEL = "gpt-4.1"
EMBEDDING_MODEL = "text-embedding-3-large"
# Absolute, so launching from another folder cannot start a second, paid index.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTOR_STORE_DIR = str(_PROJECT_ROOT / "vector_store")
BOOKMARKS_CACHE_PATH = str(_PROJECT_ROOT / "all_bookmarks.json")
RETRIEVAL_K = 10
LOG_LEVEL = "INFO"


def load_env() -> None:
    """Load variables from a ``.env`` file if present."""
    load_dotenv()

    # Re-read tunables from env so that .env values take effect.
    global LLM_MODEL, EMBEDDING_MODEL, VECTOR_STORE_DIR, BOOKMARKS_CACHE_PATH
    global RETRIEVAL_K, LOG_LEVEL

    LLM_MODEL = os.getenv("LLM_MODEL", LLM_MODEL)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL)
    VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", VECTOR_STORE_DIR)
    BOOKMARKS_CACHE_PATH = os.getenv("BOOKMARKS_CACHE_PATH", BOOKMARKS_CACHE_PATH)
    RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", str(RETRIEVAL_K)))
    LOG_LEVEL = os.getenv("LOG_LEVEL", LOG_LEVEL)


def setup_logging() -> None:
    """Configure root logger with the level from ``LOG_LEVEL``."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,  # importing the MCP SDK already configures the root logger
    )


def _chrome_profile_dir() -> Path:
    """Return Chrome's default profile folder for this OS."""
    system = platform.system()
    if system == "Windows":
        base = Path(os.environ.get("USERPROFILE", ""))
        return base / "AppData" / "Local" / "Google" / "Chrome" / "User Data" / "Default"
    if system == "Darwin":
        return (
            Path.home() / "Library" / "Application Support"
            / "Google" / "Chrome" / "Default"
        )
    # Linux / other Unix
    return Path.home() / ".config" / "google-chrome" / "Default"


def get_bookmarks_paths() -> list[Path]:
    """Return the existing bookmark files to read.

    ``BOOKMARKS_PATH`` wins if set. Otherwise both of Chrome's files count:
    signed-in profiles keep synced bookmarks in ``AccountBookmarks``.
    Raises if there are none, so callers never mistake that for "no bookmarks".
    """
    env_path = os.environ.get("BOOKMARKS_PATH")
    if env_path:
        candidates = [Path(env_path).expanduser()]
    else:
        profile = _chrome_profile_dir()
        candidates = [profile / "Bookmarks", profile / "AccountBookmarks"]
    existing = [path for path in candidates if path.exists()]
    if not existing:
        raise FileNotFoundError(
            f"No Chrome bookmarks found at {candidates[0]}. "
            "Set BOOKMARKS_PATH to the correct file."
        )
    return existing


def validate_config() -> None:
    """Fail fast if required configuration is missing."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise OSError(
            "OPENAI_API_KEY is not set. Add it to your .env file or export it."
        )

    get_bookmarks_paths()
