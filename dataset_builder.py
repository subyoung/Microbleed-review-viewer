"""A shared review folder made from a folder of cases.

A hub needs a findings workbook, because the case list comes from workbook
rows.  A subset pulled out for a separate read -- a test set a radiologist
reads from scratch -- has images and no workbook, so this writes one: the
findings of a workbook that is already there, if the person setting it up
wants them, and one **case entry** per case that has none.

A case entry is a workbook row at the centre of the scan whose ``readers``
column says ``case entry``.  It is not a finding.  It exists because the
viewer lists only cases with at least one row, and because a verdict on it is
how a reader says "I have read the whole scan" -- the case then turns green
like any other.  Older viewers show it as an ordinary finding, which still
works; newer ones show it as the whole scan.

``cases.json`` beside ``hub.json`` records which cases went in, when, by whom,
and which ones somebody chose to leave out.  Only a hub that has one is ever
scanned for new case folders: the main study's MRI folder holds many cases
without findings, and offering to add them there would be wrong.

Nothing here imports Qt.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from openpyxl import Workbook, load_workbook

import dataset_config
import hub

CASE_ENTRY = "case entry"
CASE_ENTRY_NOTE = (
    "CASE ENTRY - not a finding, only the centre of the scan. Read the whole scan and add "
    "every microbleed with Add here. When the whole scan is read, give this entry a verdict "
    "(Y or N): the case then turns green."
)
CASES_FILE = "cases.json"
CASES_FORMAT = 1
LOCK_FILE = "cases.lock"
# Under the lock only the workbook and the log are written -- a few seconds;
# the image headers are read before it is taken.  A lock this old was left by
# a PC that crashed or lost the share half-way, and waiting would be forever.
LOCK_STALE_SECONDS = 300
WORKBOOK_NAMES = ("findings.xlsx", "findings_review.xlsx")
CASE_LIST_NAME = "case_list.xlsx"
NIFTI_ENDINGS = (".nii", ".nii.gz")


class DatasetError(hub.HubError):
    """A folder that cannot become, or be added to, a shared database -- and why."""


@dataclass
class FolderScan:
    work: Path
    data: Path
    cases: dict[str, dict[str, Path]] = field(default_factory=dict)
    skipped: dict[str, list[str]] = field(default_factory=dict)
    matches: dict[str, int] = field(default_factory=dict)
    folders: int = 0


# ------------------------------------------------------------- the folder --
def _subfolders(folder: Path) -> list[Path]:
    with os.scandir(folder) as entries:
        return sorted(
            (Path(entry.path) for entry in entries if entry.is_dir() and not entry.name.startswith(".")),
            key=lambda path: path.name,
        )


def _file_names(folder: Path) -> list[str]:
    # One listing per folder, as review_store does: the MRI folder is usually
    # on the NAS, where every call is a round trip.
    with os.scandir(folder) as entries:
        return sorted(entry.name for entry in entries if entry.is_file())


def _holds_images(folder: Path) -> bool:
    try:
        return any(name.lower().endswith(NIFTI_ENDINGS) for name in _file_names(folder))
    except OSError:
        return False


def locate(folder: Path | str) -> tuple[Path, Path] | None:
    """(work folder, data folder) for a folder of cases, or None.

    Either the work folder (it has a ``Data`` folder, in any capitalisation)
    or the data folder itself was picked; people pick both.
    """

    folder = Path(folder)
    try:
        if hub.is_hub(folder) or not folder.is_dir():
            return None
        children = _subfolders(folder)
    except OSError:
        return None
    for child in children:
        if child.name.casefold() == "data":
            return folder, child
    if folder.name.casefold() == "data" or any(_holds_images(child) for child in children):
        return folder.parent, folder
    return None


def _match(names: list[str], suffix: str) -> str | None:
    # Same rule as review_store._find_modality_file, so a case that is
    # complete here is complete in the viewer.
    for name in names:
        if name.endswith(suffix):
            return name
    return None


def _scan_cases(data: Path, folders: list[Path], sequences: dict[str, dict], scan: FolderScan) -> None:
    for key in dataset_config.SEQUENCE_ORDER:
        scan.matches.setdefault(key, 0)
    for folder in folders:
        scan.folders += 1
        try:
            names = _file_names(folder)
        except OSError as exc:
            raise hub.HubUnavailable(f"Could not read {folder}: {exc}") from exc
        found: dict[str, Path] = {}
        for key in dataset_config.SEQUENCE_ORDER:
            name = _match(names, str(sequences[key]["suffix"]))
            if name:
                found[key] = folder / name
                scan.matches[key] += 1
        missing = [
            str(sequences[key]["label"])
            for key in dataset_config.SEQUENCE_ORDER
            if sequences[key].get("required") and key not in found
        ]
        if missing:
            scan.skipped[folder.name] = missing
        else:
            scan.cases[folder.name] = found


def scan_folder(folder: Path | str, sequences: dict[str, dict]) -> FolderScan:
    """Every case folder under the data folder, and which sequences each has.

    A folder missing a required sequence is skipped, with what it lacks, not
    refused: it is picked up as a new case once its files are there.
    """

    located = locate(folder)
    if located is None:
        raise DatasetError(
            f"{folder} is not a folder of cases. Pick a folder that holds a Data folder with "
            "one folder per case (or the Data folder itself)."
        )
    work, data = located
    scan = FolderScan(work=work, data=data)
    try:
        folders = _subfolders(data)
    except OSError as exc:
        raise hub.HubUnavailable(f"Could not read {data}: {exc}") from exc
    _scan_cases(data, folders, sequences, scan)
    return scan


def grid_centre(path: Path) -> tuple[float, float, float]:
    """The scanner (RAS) coordinate of the middle voxel, from the header only.

    Reading the voxels to find the brain would cost a full download per case
    over the NAS; the middle of the grid is inside the head on every
    acquisition this was written for, and a case entry only has to land the
    reader somewhere sensible.
    """

    import nibabel as nib
    import numpy as np

    image = nib.load(str(path))
    shape = np.asarray(image.shape[:3], dtype=float)
    point = image.affine @ np.r_[(shape - 1.0) / 2.0, 1.0]
    return float(point[0]), float(point[1]), float(point[2])


def case_entry_row(case_id: str, ras: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "ras_l": round(ras[0], 3),
        "ras_p": round(ras[1], 3),
        "ras_s": round(ras[2], 3),
        "ras_verified": 1,
        "readers": CASE_ENTRY,
        "comments": CASE_ENTRY_NOTE,
    }


# ------------------------------------------------------------ workbooks --
COLUMN_KEYS = tuple(dataset_config.DEFAULTS["workbook"]["columns"])
REQUIRED_KEYS = ("case_id", "ras_l", "ras_p", "ras_s", "verify")


def _shape(config: dict | None) -> tuple[str, dict[str, str]]:
    if config is None:
        import review_store

        return review_store.MAIN_SHEET, dict(review_store.SOURCE_COLUMNS)
    return str(config["workbook"]["sheet"]), dict(config["workbook"]["columns"])


def _read_rows(path: Path, config: dict | None) -> list[dict[str, Any]]:
    """A workbook's findings as dicts keyed by column *key*, in row order."""

    sheet_name, columns = _shape(config)
    try:
        book = load_workbook(path, data_only=True, read_only=True)
    except Exception as exc:
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc
    try:
        if sheet_name not in book.sheetnames:
            raise DatasetError(f"{path.name} has no sheet '{sheet_name}'.")
        rows = list(book[sheet_name].iter_rows(values_only=True))
    except DatasetError:
        raise
    except OSError:
        raise
    except Exception as exc:  # a damaged file fails here, not at load_workbook
        raise DatasetError(f"Could not read {path.name}: {exc}") from exc
    finally:
        book.close()
    if not rows:
        raise DatasetError(f"{path.name}: the sheet is empty.")
    header = [str(value).strip() if value is not None else "" for value in rows[0]]
    missing = [columns[key] for key in REQUIRED_KEYS if columns.get(key) not in header]
    if missing:
        raise DatasetError(f"{path.name} lacks the column(s) {', '.join(missing)}.")
    position = {key: header.index(columns[key]) for key in COLUMN_KEYS if columns.get(key) in header}
    found: list[dict[str, Any]] = []
    for number, values in enumerate(rows[1:], start=2):
        row = {key: values[index] if index < len(values) else None for key, index in position.items()}
        if row.get("case_id") is None or not str(row["case_id"]).strip():
            continue
        try:
            for key in ("ras_l", "ras_p", "ras_s"):
                float(row[key])
        except (TypeError, ValueError) as exc:
            raise DatasetError(f"{path.name}: no valid RAS coordinate on row {number}.") from exc
        row["case_id"] = str(row["case_id"]).strip()
        found.append(row)
    return found


def find_workbooks(work: Path | str, config: dict | None = None) -> list[dict[str, Any]]:
    """Workbooks at the top of the work folder that the viewer could read."""

    work = Path(work)
    found = []
    try:
        candidates = sorted(path for path in work.glob("*.xlsx") if path.is_file())
    except OSError:
        return []
    for path in candidates:
        if path.name.startswith(("~$", ".")):
            continue
        try:
            rows = _read_rows(path, config)
        except (DatasetError, OSError):
            continue
        if rows:
            found.append({"path": path, "findings": len(rows), "cases": len({row["case_id"] for row in rows})})
    return found


def _header(columns: dict[str, str]) -> list[str]:
    return [columns[key] for key in COLUMN_KEYS if columns.get(key)]


def _write_workbook(path: Path, config: dict, rows: list[dict[str, Any]]) -> None:
    sheet_name, columns = _shape(config)
    book = Workbook()
    sheet = book.active
    sheet.title = sheet_name
    sheet.append(_header(columns))
    for row in rows:
        sheet.append([row.get(key) for key in COLUMN_KEYS if columns.get(key)])
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.xlsx")
    try:
        book.save(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------ the case log --
def read_case_log(root: Path | str) -> dict[str, Any] | None:
    """The hub's case log; None when it has none (a hub made another way)."""

    path = Path(root) / CASES_FILE
    try:
        present = path.is_file()
    except OSError as exc:
        raise hub.HubUnavailable(f"Could not read {path}: {exc}") from exc
    if not present:
        return None
    log = hub.read_json(path)
    if not isinstance(log, dict) or not isinstance(log.get("batches"), list):
        raise DatasetError(f"{path} cannot be read; new case folders are not looked for until it is fixed.")
    return log


def known_cases(log: dict[str, Any]) -> set[str]:
    """Every case the log mentions: added, or deliberately left out."""

    return {str(case) for batch in log["batches"] for case in batch.get("cases") or []}


def _added(log: dict[str, Any]) -> set[str]:
    return {
        str(case)
        for batch in log["batches"]
        if batch.get("kind") in ("initial", "added")
        for case in batch.get("cases") or []
    }


def declined_cases(log: dict[str, Any]) -> list[str]:
    added = _added(log)
    return sorted(
        {str(case) for batch in log["batches"] if batch.get("kind") == "declined" for case in batch.get("cases") or []}
        - added
    )


def case_info(log: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """For the export: which batch brought each case in, when, and who."""

    info: dict[str, dict[str, Any]] = {}
    for batch in (log or {}).get("batches") or []:
        if batch.get("kind") not in ("initial", "added"):
            continue
        for case in batch.get("cases") or []:
            info.setdefault(
                str(case),
                {"case_batch": batch.get("kind"), "case_added_at": batch.get("at"), "case_added_by": batch.get("by")},
            )
    return info


def _batch(kind: str, by: str, machine: str | None, cases: list[str], **extra: Any) -> dict[str, Any]:
    return {
        "kind": kind,
        "at": hub._iso(hub.utc_now()),
        "by": by,
        "machine": machine or hub.machine_name(),
        "cases": sorted(cases),
        **extra,
    }


def _append_batch(root: Path, log: dict[str, Any] | None, batch: dict[str, Any]) -> dict[str, Any]:
    log = dict(log or {"format": CASES_FORMAT, "batches": []})
    batches = list(log["batches"])
    batch = {"batch": len(batches) + 1, **batch}
    batches.append(batch)
    log["batches"] = batches
    hub.atomic_write_json(Path(root) / CASES_FILE, log)
    return log


def _age_on_share(path: Path) -> float:
    """How old a file on the share is, by the share's clock.

    A file's time is set by the file server; comparing it with this PC's
    clock would call a fresh lock stale whenever the two disagree by more
    than the timeout.  A file written now gives the server's "now".
    """

    probe = path.with_name(f".{path.name}.{uuid.uuid4().hex}.probe")
    probe.write_bytes(b"")
    try:
        now = probe.stat().st_mtime
    finally:
        try:
            probe.unlink()
        except OSError:
            pass
    return now - path.stat().st_mtime


@contextmanager
def _case_lock(root: Path, by: str, machine: str | None) -> Iterator[None]:
    """One PC at a time changes the workbook and the log.

    Exclusive creation is the one file operation that is atomic over SMB;
    a second PC clicking Add at the same moment finds the file and stops.
    """

    path = Path(root) / LOCK_FILE
    for attempt in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError) as exc:
            # On Windows a file another PC is deleting answers PermissionError
            # until it is gone: that is a lock in use, not a share we cannot
            # write to.
            if isinstance(exc, PermissionError) and not path.exists():
                raise hub.HubUnavailable(f"Could not write in {root}: {exc}") from exc
            try:
                age = _age_on_share(path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise hub.HubUnavailable(f"Could not read {path}: {exc}") from exc
            if age > LOCK_STALE_SECONDS and attempt == 0:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise hub.HubUnavailable(f"Could not clear {path}: {exc}") from exc
                continue
            raise DatasetError("Another PC is changing the case list right now; try again in a minute.")
        except OSError as exc:
            raise hub.HubUnavailable(f"Could not write in {root}: {exc}") from exc
        else:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump({"by": by, "machine": machine or hub.machine_name(), "at": hub._iso(hub.utc_now())}, stream)
            break
    else:
        raise DatasetError("Another PC is changing the case list right now; try again in a minute.")
    try:
        yield
    finally:
        try:
            path.unlink()
        except OSError:
            pass


# -------------------------------------------------------------- creating --
def _available_name(work: Path, *, from_scratch: bool = False) -> Path:
    """Where the database's own workbook goes, never over an existing file.

    Built from scratch it holds no findings, only one row per case, so it is
    named for what it is: a reader who opens ``findings.xlsx`` and finds no
    findings in it would think something was lost.
    """

    names = (CASE_LIST_NAME,) if from_scratch else WORKBOOK_NAMES
    for name in names:
        if not (work / name).exists():
            return work / name
    stem = Path(names[-1]).stem
    number = 2
    while (work / f"{stem}_{number}.xlsx").exists():
        number += 1
    return work / f"{stem}_{number}.xlsx"


def _entries(scan: FolderScan, cases: list[str], sequences: dict[str, dict]) -> list[dict[str, Any]]:
    reference = [key for key in dataset_config.LABEL_REFERENCE_ORDER if sequences[key].get("required")]
    rows = []
    for case in cases:
        files = scan.cases[case]
        path = next((files[key] for key in reference if key in files), None) or next(iter(files.values()))
        try:
            ras = grid_centre(path)
        except Exception as exc:  # one bad header must not stop the rest
            scan.skipped[case] = [f"unreadable {path.name} ({type(exc).__name__})"]
            continue
        rows.append(case_entry_row(case, ras))
    for case in list(scan.skipped):
        scan.cases.pop(case, None)
    return rows


def create_database(
    scan: FolderScan,
    config: dict[str, Any],
    *,
    existing_workbook: Path | None,
    created_by: str | None = None,
    machine: str | None = None,
) -> hub.Hub:
    """Write the workbook, the case log and hub.json into the work folder.

    hub.json goes last: until it exists the folder is not a hub, so a failure
    half-way leaves nothing that the viewer would try to open.  The workbook
    the reader already had is only read, never changed.
    """

    config = dataset_config.validate(config)
    work = scan.work
    created_by = created_by or getpass.getuser()
    if hub.is_hub(work):
        raise hub.HubError(f"{work} is already a shared review folder.")
    existing_rows = _read_rows(Path(existing_workbook), config) if existing_workbook else []
    with_findings = {row["case_id"] for row in existing_rows}
    needs_entry = [case for case in sorted(scan.cases) if case not in with_findings]
    # Every header is read before the lock is taken (see LOCK_STALE_SECONDS).
    entries = _entries(scan, needs_entry, config["sequences"])
    rows = existing_rows + entries
    if not rows:
        raise DatasetError(f"No case in {scan.data} has every required sequence.")
    with _case_lock(work, created_by, machine):
        if hub.is_hub(work):
            raise hub.HubError(f"{work} is already a shared review folder.")
        target = _available_name(work, from_scratch=not existing_rows)
        written: list[Path] = []
        try:
            with hub._io(f"write {target}"):
                _write_workbook(target, config, rows)
                written.append(target)
                cases = sorted(set(scan.cases) | with_findings)
                extra: dict[str, Any] = {
                    "case_entries": [row["case_id"] for row in entries],
                    "workbook_rows": [2, len(rows) + 1],
                    "workbook_sha256": _sha256(target),
                }
                if existing_workbook:
                    extra["existing_workbook"] = Path(existing_workbook).name
            _append_batch(work, None, _batch("initial", created_by, machine, cases, **extra))
            written.append(work / CASES_FILE)
            shared_config = {key: value for key, value in config.items() if key != "paths"}
            return hub.Hub.create(work, workbook=target, data_root=scan.data, dataset_config=shared_config)
        except BaseException:
            # Without hub.json nothing here is a database; what was written
            # would only be offered back as "findings already in this folder".
            for path in written:
                try:
                    path.unlink()
                except OSError:
                    pass
            raise


# ------------------------------------------------------------- new cases --
def hub_sequences(shared: hub.Hub) -> dict[str, dict]:
    return dataset_config.validate(shared.dataset_config or {})["sequences"]


def find_new_cases(shared: hub.Hub, sequences: dict[str, dict] | None = None) -> list[str] | None:
    """Complete case folders the log has never seen; None for a hub without a log."""

    log = read_case_log(shared.root)
    if log is None:
        return None
    sequences = sequences or hub_sequences(shared)
    known = known_cases(log)
    try:
        folders = [folder for folder in _subfolders(shared.data_root) if folder.name not in known]
    except OSError as exc:
        raise hub.HubUnavailable(f"Could not read {shared.data_root}: {exc}") from exc
    scan = FolderScan(work=shared.root, data=shared.data_root)
    _scan_cases(shared.data_root, folders, sequences, scan)
    return sorted(scan.cases)


def _append_rows(path: Path, config: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Add rows after the last one; returns the first and last new row number.

    Only ever appended: a finding's id is its row number, so moving a row
    would hand every reader's verdict to a different finding.
    """

    sheet_name, columns = _shape(config)
    book = load_workbook(path)
    if sheet_name not in book.sheetnames:
        raise DatasetError(f"{path.name} has no sheet '{sheet_name}'.")
    sheet = book[sheet_name]
    header = [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]
    by_name = {columns[key]: key for key in COLUMN_KEYS if columns.get(key)}
    first = sheet.max_row + 1
    for row in rows:
        sheet.append([row.get(by_name.get(name, "")) if name in by_name else None for name in header])
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp.xlsx")
    try:
        book.save(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return first, first + len(rows) - 1


def add_cases(
    shared: hub.Hub,
    cases: list[str],
    *,
    by: str,
    sequences: dict[str, dict] | None = None,
    machine: str | None = None,
) -> list[str]:
    """Append a case entry for each case and log it.  Returns what was added.

    The headers are read first, outside the lock, so the lock is held only
    while the workbook and the log are written.  Under it the log *and the
    workbook* are read again: a case another PC added meanwhile is skipped,
    and a case already in the workbook but missing from the log -- an earlier
    add that lost the share between the two writes -- is only logged, never
    given a second row (a second case entry would keep the case from ever
    turning green).
    """

    config = dataset_config.validate(shared.dataset_config or {})
    sequences = sequences or config["sequences"]
    scan = FolderScan(work=shared.root, data=shared.data_root)
    folders = [shared.data_root / case for case in sorted(set(cases))]
    _scan_cases(shared.data_root, [folder for folder in folders if folder.is_dir()], sequences, scan)
    prepared = {row["case_id"]: row for row in _entries(scan, sorted(scan.cases), sequences)}
    if not prepared:
        return []
    with _case_lock(shared.root, by, machine):
        log = read_case_log(shared.root)
        if log is None:
            raise DatasetError(f"{shared.root} has no {CASES_FILE}; its case list is not managed here.")
        logged = _added(log)
        try:
            in_workbook = {row["case_id"] for row in _read_rows(shared.workbook, config)}
        except OSError as exc:
            raise hub.HubUnavailable(f"Could not read {shared.workbook}: {exc}") from exc
        wanted = sorted(set(prepared) - logged)
        appended = [case for case in wanted if case not in in_workbook]
        extra: dict[str, Any] = {"case_entries": appended}
        if appended:
            try:
                first, last = _append_rows(shared.workbook, config, [prepared[case] for case in appended])
            except DatasetError:
                raise
            except OSError as exc:
                raise DatasetError(
                    f"The workbook {shared.workbook} could not be written (is it open in Excel?). "
                    f"Nothing was added; try again later.\n\n{exc}"
                ) from exc
            extra["workbook_rows"] = [first, last]
        if not wanted:
            return []
        try:
            extra["workbook_sha256"] = _sha256(shared.workbook)
            _append_batch(shared.root, log, _batch("added", by, machine, wanted, **extra))
        except (OSError, hub.HubError) as exc:
            raise DatasetError(
                f"The cases were added to the workbook but cases.json could not be updated: {exc}\n\n"
                "Adding them again records them without adding them twice."
            ) from exc
        return wanted


def decline_cases(shared: hub.Hub, cases: list[str], *, by: str, machine: str | None = None) -> None:
    """Write down that these cases were left out, so nobody is asked again."""

    if not cases:
        return
    with _case_lock(shared.root, by, machine):
        log = read_case_log(shared.root)
        if log is None:
            return
        _append_batch(shared.root, log, _batch("declined", by, machine, list(cases)))


def change_is_ours(shared: hub.Hub, workbook_copy: Path) -> bool:
    """Whether this copy of the workbook is the one the case log last wrote.

    Then a reader's store can take the new rows without asking: they came
    from adding cases, not from somebody editing findings by hand.
    """

    try:
        log = read_case_log(shared.root)
    except hub.HubError:
        return False
    if log is None:
        return False
    stamps = [batch.get("workbook_sha256") for batch in log["batches"] if batch.get("workbook_sha256")]
    if not stamps:
        return False
    try:
        return _sha256(Path(workbook_copy)) == stamps[-1]
    except OSError:
        return False
