"""What this reader keeps on this PC: the databases they use, and how they look.

Two records, both in the reader's own settings (the ini file in the user
profile that already holds reading preferences), never in the shared folder
and never beside the program:

* the shared folders this reader has opened, most recent first, so they can
  switch between projects without editing a file -- and so unzipping a new
  version into a fresh folder does not lose the link;
* up to two extra sequences per database (MPRAGE, say), shown for looking
  only.

Keeping both out of the shared folder is deliberate: readers upgrade at
different times, and a reader still on an older version must never meet a
sequence or a setting it does not know.

Nothing here imports Qt.  ``store`` is anything with QSettings' ``value``,
``setValue`` and ``sync``, which is what the tests hand it.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXTRA_KEYS = ("extra1", "extra2")
MAX_EXTRAS = len(EXTRA_KEYS)
# The one preset.  Matched on the end of the filename, like every sequence,
# so "<subject>_<date>_MPRAGE.nii.gz" and "..._T1_MPRAGE.nii.gz" both qualify.
MPRAGE_PRESET = {"label": "MPRAGE", "suffix": "MPRAGE.nii.gz"}

RECENT_KEY = "hubs/recent"
CURRENT_KEY = "hubs/current"
MAX_RECENT = 12


class ExtraSequenceError(ValueError):
    """An extra sequence that cannot be used, with the reason."""


def _read_json(store: Any, key: str, default: Any) -> Any:
    raw = store.value(key, None)
    if raw is None or raw == "":
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(str(raw))
    except (TypeError, ValueError):
        return default


def _write_json(store: Any, key: str, value: Any) -> None:
    store.setValue(key, json.dumps(value, ensure_ascii=False))
    store.sync()


# ---------------------------------------------------------- extra sequences --
def validate_extras(extras: list[dict], fixed: dict[str, dict]) -> list[dict]:
    """Clean a list of extras, or say why it cannot be used.

    ``fixed`` is the study's own sequences, ``{key: {"label", "suffix"}}``: an
    extra may not take one of their names (the buttons would be ambiguous) or
    one of their filename endings (it would just be that sequence again).
    """

    if len(extras) > MAX_EXTRAS:
        raise ExtraSequenceError(f"At most {MAX_EXTRAS} extra sequences can be added.")
    taken_labels = {str(entry.get("label", "")).strip().lower() for entry in fixed.values()}
    taken_suffixes = {str(entry.get("suffix", "")).strip().lower() for entry in fixed.values()}
    cleaned: list[dict] = []
    for entry in extras:
        label = str(entry.get("label") or "").strip()
        suffix = str(entry.get("suffix") or "").strip()
        if not label:
            raise ExtraSequenceError("Give each extra sequence a name.")
        if not suffix:
            raise ExtraSequenceError(f"Give {label} the end of its filename, e.g. MPRAGE.nii.gz.")
        if label.lower() in taken_labels:
            raise ExtraSequenceError(f"There is already a sequence called {label}.")
        if suffix.lower() in taken_suffixes:
            raise ExtraSequenceError(f"{suffix} is already the filename ending of another sequence.")
        taken_labels.add(label.lower())
        taken_suffixes.add(suffix.lower())
        cleaned.append({"label": label, "suffix": suffix})
    return cleaned


def find_extra_file(folder: Path, suffix: str, names: list[str] | None = None) -> Path | None:
    """The case's file for an extra sequence, or None.

    Case-insensitive, unlike the study's own sequences: an extra is typed by a
    reader, and "mprage" against "MPRAGE" is not a distinction worth a missing
    image.  The first match in sorted order wins, so the choice is stable.
    """

    folder = Path(folder)
    if names is None:
        try:
            names = sorted(entry.name for entry in os.scandir(folder) if entry.is_file())
        except OSError:
            return None
    wanted = suffix.strip().lower()
    if not wanted:
        return None
    for name in sorted(names):
        if name.lower().endswith(wanted):
            return folder / name
    return None


def hub_key(hub_id: str) -> str:
    """The settings key of a shared folder: its id, which survives a move."""

    return f"hub:{hub_id}"


def database_key(review_db: Path) -> str:
    """The settings key of a single review database: its resolved path."""

    try:
        resolved = str(Path(review_db).expanduser().resolve())
    except OSError:
        resolved = str(review_db)
    return "db:" + hashlib.sha1(resolved.lower().encode("utf-8")).hexdigest()[:12]


def load_extras(store: Any, db_key: str) -> list[dict]:
    value = _read_json(store, f"extra_sequences/{db_key}", [])
    if not isinstance(value, list):
        return []
    extras = []
    for entry in value[:MAX_EXTRAS]:
        if isinstance(entry, dict) and entry.get("label") and entry.get("suffix"):
            extras.append({"label": str(entry["label"]), "suffix": str(entry["suffix"])})
    return extras


def save_extras(store: Any, db_key: str, extras: list[dict]) -> None:
    _write_json(
        store,
        f"extra_sequences/{db_key}",
        [{"label": item["label"], "suffix": item["suffix"]} for item in extras[:MAX_EXTRAS]],
    )


# ------------------------------------------------------------ recent hubs --
def _same_path(first: str | Path, second: str | Path) -> bool:
    return os.path.normcase(os.path.normpath(str(first))) == os.path.normcase(
        os.path.normpath(str(second))
    )


def recent_hubs(store: Any) -> list[dict]:
    value = _read_json(store, RECENT_KEY, [])
    if not isinstance(value, list):
        return []
    return [
        {
            "path": str(item.get("path")),
            "hub_id": str(item.get("hub_id") or ""),
            "name": str(item.get("name") or Path(str(item.get("path"))).name),
            "last_used": str(item.get("last_used") or ""),
        }
        for item in value
        if isinstance(item, dict) and item.get("path")
    ]


def _matches(item: dict, path: Path, hub_id: str) -> bool:
    if hub_id and item.get("hub_id"):
        return item["hub_id"] == hub_id
    return _same_path(item["path"], path)


def remember_hub(store: Any, path: Path, hub_id: str, name: str) -> None:
    """Put a shared folder at the top of the list and make it the current one.

    One entry per hub: a folder that moved (same id, new path) replaces its
    old entry rather than sitting beside it, and an entry first known only by
    its path (adopted from an old config.json) gets its id here.
    """

    path = Path(path)
    entries = [
        item
        for item in recent_hubs(store)
        if not _matches(item, path, hub_id) and not _same_path(item["path"], path)
    ]
    entries.insert(
        0,
        {
            "path": str(path),
            "hub_id": str(hub_id or ""),
            "name": str(name or path.name),
            "last_used": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    _write_json(store, RECENT_KEY, entries[:MAX_RECENT])
    store.setValue(CURRENT_KEY, str(path))
    store.sync()


def forget_hub(store: Any, path: Path) -> None:
    entries = [item for item in recent_hubs(store) if not _same_path(item["path"], path)]
    _write_json(store, RECENT_KEY, entries)
    current = current_hub(store)
    if current is not None and _same_path(current, path):
        store.setValue(CURRENT_KEY, "")
        store.sync()


def current_hub(store: Any) -> Path | None:
    value = str(store.value(CURRENT_KEY, "") or "").strip()
    return Path(value) if value else None


def adopt_config_hub(store: Any, path: Path | None) -> None:
    """Bring a shared folder named in an older version's config.json into the list.

    That file sits beside the program and is gone when a reader unzips a new
    version somewhere else; copying it here once is what makes the upgrade
    need no re-linking.  It becomes the current folder only if there is none
    yet -- a reader who has since switched elsewhere keeps their choice.
    """

    if path is None or not str(path).strip():
        return
    path = Path(path)
    entries = recent_hubs(store)
    if not any(_same_path(item["path"], path) for item in entries):
        entries.append({"path": str(path), "hub_id": "", "name": path.name, "last_used": ""})
        _write_json(store, RECENT_KEY, entries[:MAX_RECENT])
    if current_hub(store) is None:
        store.setValue(CURRENT_KEY, str(path))
        store.sync()
