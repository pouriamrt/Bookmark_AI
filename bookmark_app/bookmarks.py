"""Chrome bookmark extraction and JSON cache management."""

import json
import logging
import os
from pathlib import Path

from .config import get_bookmarks_paths

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chrome extraction
# ---------------------------------------------------------------------------

def extract_bookmarks(nodes: list, parent_folder: str = "") -> list[dict]:
    """Recursively flatten Chrome bookmark nodes into a list of dicts."""
    extracted: list[dict] = []
    for item in nodes:
        if "children" in item:
            folder_path = f"{parent_folder}/{item['name']}"
            extracted.extend(extract_bookmarks(item["children"], folder_path))
        elif "url" in item:
            extracted.append({
                "folder": parent_folder,
                "name": item["name"],
                "url": item["url"],
            })
    return extracted


def load_chrome_bookmarks() -> list[dict]:
    """Read Chrome's bookmark files and return a flat list without duplicates."""
    all_bookmarks: list[dict] = []
    for path in get_bookmarks_paths():
        logger.info("Reading Chrome bookmarks from %s", path)
        with path.open("r", encoding="utf-8") as f:
            roots = json.load(f)["roots"]
        for root in ("bookmark_bar", "other", "synced"):
            if root in roots:
                all_bookmarks.extend(extract_bookmarks(roots[root]["children"]))

    unique = list({(b["folder"], b["name"], b["url"]): b for b in all_bookmarks}.values())
    logger.info("Extracted %d bookmarks from Chrome", len(unique))
    return unique


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def load_cache(path: str) -> list[dict]:
    """Load the bookmark cache from *path* (JSON)."""
    json_path = Path(path)

    if json_path.exists():
        logger.info("Loading bookmark cache from %s", json_path)
        with json_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("No existing bookmark cache found; starting fresh")
    return []


def save_cache(bookmarks: list[dict], path: str) -> None:
    """Persist bookmarks to a JSON file."""
    json_path = Path(path)
    # Write then rename, so an interrupted save cannot lose paid descriptions.
    temp_path = json_path.with_name(f"{json_path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(bookmarks, f, ensure_ascii=False, indent=2)
        temp_path.replace(json_path)
    finally:
        temp_path.unlink(missing_ok=True)
    logger.info("Saved %d bookmarks to %s", len(bookmarks), json_path)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_bookmarks(fresh: list[dict], cached: list[dict]) -> list[dict]:
    """Merge freshly extracted bookmarks with the cached list.

    Cached bookmarks that still exist in *fresh* keep their descriptions but
    take their current name and folder from Chrome.
    New bookmarks (present in *fresh* but not in *cached*) are appended
    without a description so the description generator picks them up.
    Bookmarks removed from Chrome (in *cached* but not in *fresh*) are dropped.
    Raises ValueError when *fresh* is empty.
    """
    # Saving an empty list would wipe every paid description.
    if not fresh:
        raise ValueError("Chrome has no bookmarks, so the saved ones were kept.")

    descriptions = {b["url"]: b["description"] for b in cached if "description" in b}
    merged = [
        {**b, "description": descriptions[b["url"]]} if b["url"] in descriptions else {**b}
        for b in fresh
    ]

    new_count = sum(1 for b in merged if "description" not in b)
    logger.info(
        "Merged bookmarks: %d total, %d new (need descriptions)",
        len(merged), new_count,
    )
    return merged
