"""A shared database made from a folder of cases, and case entries.

Synthetic throughout: each case is a folder of tiny NIfTI files named the way
the configured sequences expect, so nothing here needs the study's data.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

import nibabel as nib
import numpy as np
from openpyxl import Workbook, load_workbook

VIEWER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VIEWER_DIR))

import dataset_builder  # noqa: E402
import dataset_config  # noqa: E402
import hub  # noqa: E402
import review_store  # noqa: E402

CONFIG = dataset_config.validate({})
SEQUENCES = CONFIG["sequences"]
AFFINE = np.array(
    [[2.0, 0.0, 0.0, -10.0], [0.0, 3.0, 0.0, 20.0], [0.0, 0.0, 4.0, -30.0], [0.0, 0.0, 0.0, 1.0]]
)


def write_case(data: Path, case_id: str, keys=("swi", "qsm", "mip")) -> Path:
    folder = data / case_id
    folder.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.zeros((4, 6, 8), dtype=np.float32), AFFINE)
    for key in keys:
        nib.save(image, str(folder / f"{case_id}-20200101{SEQUENCES[key]['suffix']}"))
    return folder


def write_findings(path: Path, rows: list[tuple[str, float, float, float]]) -> None:
    columns = CONFIG["workbook"]["columns"]
    book = Workbook()
    sheet = book.active
    sheet.title = CONFIG["workbook"]["sheet"]
    header = [columns[key] for key in dataset_config.DEFAULTS["workbook"]["columns"]]
    sheet.append(header)
    for case_id, l, p, s in rows:
        values = {columns["case_id"]: case_id, columns["ras_l"]: l, columns["ras_p"]: p, columns["ras_s"]: s}
        sheet.append([values.get(name) for name in header])
    book.save(path)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = Path(tempfile.mkdtemp(prefix="microbleed_builder_test_"))
        self.addCleanup(shutil.rmtree, self.temp, True)
        self.addCleanup(review_store.configure, None)
        review_store.configure(CONFIG)
        self.work = self.temp / "testset"
        self.data = self.work / "Data"
        for case_id in ("A001", "A002", "B003"):
            write_case(self.data, case_id)

    def create(self, existing=None) -> hub.Hub:
        scan = dataset_builder.scan_folder(self.work, SEQUENCES)
        return dataset_builder.create_database(
            scan, CONFIG, existing_workbook=existing, created_by="tester", machine="PC1"
        )

    def store(self, shared: hub.Hub, name: str = "store") -> Path:
        db = self.temp / name / "work.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        review_store.initialize_store(shared.workbook, shared.data_root, db)
        return db


class LocateTests(Fixture):
    def test_work_folder_with_a_data_folder(self) -> None:
        self.assertEqual(dataset_builder.locate(self.work), (self.work, self.data))

    def test_lower_case_data_folder(self) -> None:
        other = self.temp / "other"
        write_case(other / "data", "C001")
        self.assertEqual(dataset_builder.locate(other), (other, other / "data"))

    def test_picking_the_data_folder_itself(self) -> None:
        self.assertEqual(dataset_builder.locate(self.data), (self.work, self.data))

    def test_a_case_folder_parent_not_named_data(self) -> None:
        images = self.temp / "study" / "images"
        write_case(images, "C001")
        self.assertEqual(dataset_builder.locate(images), (images.parent, images))

    def test_a_hub_is_not_a_dataset_folder(self) -> None:
        (self.work / "hub.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(dataset_builder.locate(self.work))

    def test_an_empty_folder_is_not_a_dataset_folder(self) -> None:
        empty = self.temp / "empty"
        empty.mkdir()
        self.assertIsNone(dataset_builder.locate(empty))
        with self.assertRaises(dataset_builder.DatasetError):
            dataset_builder.scan_folder(empty, SEQUENCES)


class ScanTests(Fixture):
    def test_cases_matches_and_skipped(self) -> None:
        write_case(self.data, "C004", keys=("swi",))  # no QSM, which is required
        write_case(self.data, "C005", keys=("swi", "qsm"))  # no MIP, which is optional
        scan = dataset_builder.scan_folder(self.work, SEQUENCES)
        self.assertEqual(sorted(scan.cases), ["A001", "A002", "B003", "C005"])
        self.assertEqual(scan.skipped, {"C004": ["QSM"]})
        self.assertEqual(scan.matches, {"swi": 5, "qsm": 4, "mip": 3})
        self.assertEqual(scan.folders, 5)
        self.assertTrue(scan.cases["A001"]["swi"].name.endswith(SEQUENCES["swi"]["suffix"]))

    def test_grid_centre_comes_from_the_header(self) -> None:
        scan = dataset_builder.scan_folder(self.work, SEQUENCES)
        centre = dataset_builder.grid_centre(scan.cases["A001"]["swi"])
        # (shape - 1) / 2 = (1.5, 2.5, 3.5) through the affine.
        self.assertEqual(tuple(round(v, 6) for v in centre), (-7.0, 27.5, -16.0))


class CreateTests(Fixture):
    def test_from_scratch_every_case_gets_a_case_entry(self) -> None:
        shared = self.create()
        self.assertEqual(hub.Hub.open(self.work).hub_id, shared.hub_id)
        # No findings in it, so not called findings.
        self.assertEqual(shared.workbook, self.work / "case_list.xlsx")
        self.assertEqual(shared.info["data_root"], "Data")
        db = self.store(shared)
        cases = review_store.list_cases(db, "r", 1)
        self.assertEqual([item["case_id"] for item in cases], ["A001", "A002", "B003"])
        targets = review_store.list_targets(db, "A001", "r", 1)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0]["source_readers"], dataset_builder.CASE_ENTRY)
        self.assertEqual(tuple(round(v, 3) for v in targets[0]["ras"]), (-7.0, 27.5, -16.0))
        log = dataset_builder.read_case_log(self.work)
        batch = log["batches"][0]
        self.assertEqual(batch["kind"], "initial")
        self.assertEqual(batch["by"], "tester")
        self.assertEqual(batch["machine"], "PC1")
        self.assertEqual(batch["cases"], ["A001", "A002", "B003"])
        self.assertEqual(batch["case_entries"], ["A001", "A002", "B003"])
        self.assertEqual(batch["workbook_rows"], [2, 4])
        self.assertEqual(batch["workbook_sha256"], sha(shared.workbook))
        self.assertEqual(shared.dataset_config["sequences"]["swi"]["suffix"], SEQUENCES["swi"]["suffix"])
        self.assertNotIn("paths", shared.dataset_config)
        for name in ("readers", "labels", "exports"):
            self.assertTrue((self.work / name).is_dir())

    def test_existing_findings_are_kept_and_the_original_is_not_touched(self) -> None:
        original = self.work / "findings.xlsx"
        write_findings(original, [("A002", 1.0, 2.0, 3.0), ("A002", 4.0, 5.0, 6.0), ("Z999", 0.0, 0.0, 0.0)])
        before = sha(original)
        found = dataset_builder.find_workbooks(self.work)
        self.assertEqual([(item["path"], item["findings"], item["cases"]) for item in found], [(original, 3, 2)])
        shared = self.create(existing=original)
        self.assertEqual(sha(original), before)
        self.assertEqual(shared.workbook, self.work / "findings_review.xlsx")
        db = self.store(shared)
        self.assertEqual(
            [item["case_id"] for item in review_store.list_cases(db, "r", 1)], ["A001", "A002", "B003", "Z999"]
        )
        a002 = review_store.list_targets(db, "A002", "r", 1)
        self.assertEqual([t["source_readers"] for t in a002], [None, None])
        self.assertEqual(
            [t["source_readers"] for t in review_store.list_targets(db, "A001", "r", 1)], [dataset_builder.CASE_ENTRY]
        )
        batch = dataset_builder.read_case_log(self.work)["batches"][0]
        self.assertEqual(batch["cases"], ["A001", "A002", "B003", "Z999"])
        self.assertEqual(batch["case_entries"], ["A001", "B003"])
        self.assertEqual(batch["existing_workbook"], "findings.xlsx")

    def test_a_case_list_never_overwrites_a_file_of_that_name(self) -> None:
        (self.work / "case_list.xlsx").write_bytes(b"someone else's")
        shared = self.create()
        self.assertEqual(shared.workbook, self.work / "case_list_2.xlsx")
        self.assertEqual((self.work / "case_list.xlsx").read_bytes(), b"someone else's")

    def test_workbooks_that_do_not_fit_are_not_offered(self) -> None:
        (self.work / "~$findings.xlsx").write_bytes(b"lock")
        book = Workbook()
        book.active.title = CONFIG["workbook"]["sheet"]
        book.active.append(["subjectid", "something"])
        book.save(self.work / "notes.xlsx")
        self.assertEqual(dataset_builder.find_workbooks(self.work), [])

    def test_a_failed_create_leaves_nothing_behind(self) -> None:
        scan = dataset_builder.scan_folder(self.work, SEQUENCES)
        with unittest.mock.patch.object(hub.Hub, "create", side_effect=hub.HubUnavailable("no rights")):
            with self.assertRaises(hub.HubError):
                dataset_builder.create_database(scan, CONFIG, existing_workbook=None, created_by="t")
        self.assertEqual(sorted(path.name for path in self.work.iterdir()), ["Data"])
        self.assertEqual(dataset_builder.find_workbooks(self.work), [])

    def test_creating_where_a_hub_already_is_is_refused(self) -> None:
        self.create()
        with self.assertRaises(hub.HubError):
            self.create()


class NewCaseTests(Fixture):
    def test_a_hub_without_a_case_log_is_never_scanned(self) -> None:
        workbook = self.temp / "main.xlsx"
        write_findings(workbook, [("A001", 1.0, 2.0, 3.0)])
        shared = hub.Hub.create(self.temp / "mainhub", workbook=workbook, data_root=self.data)
        self.assertIsNone(dataset_builder.find_new_cases(shared))

    def test_a_new_complete_folder_is_found_and_an_incomplete_one_is_not(self) -> None:
        shared = self.create()
        self.assertEqual(dataset_builder.find_new_cases(shared), [])
        write_case(self.data, "C004")
        write_case(self.data, "C005", keys=("swi",))
        self.assertEqual(dataset_builder.find_new_cases(shared), ["C004"])

    def test_adding_appends_rows_and_keeps_every_existing_id(self) -> None:
        shared = self.create()
        db = self.store(shared)
        before = {t["target_id"]: t["case_id"] for c in ("A001", "A002", "B003") for t in review_store.list_targets(db, c, "r", 1)}
        write_case(self.data, "C004")
        added = dataset_builder.add_cases(shared, ["C004"], by="Reader One", machine="PC2")
        self.assertEqual(added, ["C004"])
        review_store.reimport_source(db, shared.workbook)
        review_store.refresh_inventory_store(db, shared.data_root)
        after = {t["target_id"]: t["case_id"] for c in ("A001", "A002", "B003") for t in review_store.list_targets(db, c, "r", 1)}
        self.assertEqual(after, before)
        self.assertIn("C004", [item["case_id"] for item in review_store.list_cases(db, "r", 1)])
        self.assertEqual([t["target_id"] for t in review_store.list_targets(db, "C004", "r", 1)], ["source:5"])
        batch = dataset_builder.read_case_log(self.work)["batches"][-1]
        self.assertEqual((batch["kind"], batch["by"], batch["machine"], batch["cases"]), ("added", "Reader One", "PC2", ["C004"]))
        self.assertEqual(batch["workbook_rows"], [5, 5])
        self.assertEqual(dataset_builder.find_new_cases(shared), [])

    def test_adding_the_same_case_twice_adds_it_once(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        dataset_builder.add_cases(shared, ["C004"], by="One")
        self.assertEqual(dataset_builder.add_cases(shared, ["C004"], by="Two"), [])
        self.assertEqual(len(review_store._read_source_rows(shared.workbook)), 4)

    def test_a_fresh_lock_stops_a_second_pc(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        (self.work / dataset_builder.LOCK_FILE).write_text("{}", encoding="utf-8")
        with self.assertRaises(dataset_builder.DatasetError):
            dataset_builder.add_cases(shared, ["C004"], by="One")
        self.assertEqual(len(review_store._read_source_rows(shared.workbook)), 3)

    def test_a_stale_lock_is_taken_over_and_released(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        lock = self.work / dataset_builder.LOCK_FILE
        lock.write_text("{}", encoding="utf-8")
        old = time.time() - 600
        os.utime(lock, (old, old))
        self.assertEqual(dataset_builder.add_cases(shared, ["C004"], by="One"), ["C004"])
        self.assertFalse(lock.exists())

    def test_declined_cases_are_not_offered_again_but_can_be_added(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        dataset_builder.decline_cases(shared, ["C004"], by="One")
        self.assertEqual(dataset_builder.find_new_cases(shared), [])
        log = dataset_builder.read_case_log(self.work)
        self.assertEqual(dataset_builder.declined_cases(log), ["C004"])
        self.assertEqual(log["batches"][-1]["kind"], "declined")
        self.assertEqual(dataset_builder.add_cases(shared, ["C004"], by="Two"), ["C004"])
        self.assertEqual(dataset_builder.declined_cases(dataset_builder.read_case_log(self.work)), [])

    def test_a_workbook_that_cannot_be_written_records_nothing(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        before = (self.work / dataset_builder.CASES_FILE).read_bytes()
        with unittest.mock.patch.object(dataset_builder.os, "replace", side_effect=PermissionError("locked")):
            with self.assertRaises(dataset_builder.DatasetError):
                dataset_builder.add_cases(shared, ["C004"], by="One")
        self.assertEqual((self.work / dataset_builder.CASES_FILE).read_bytes(), before)
        self.assertFalse((self.work / dataset_builder.LOCK_FILE).exists())

    def test_a_case_in_the_workbook_but_not_in_the_log_is_logged_not_added_twice(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        with unittest.mock.patch.object(dataset_builder, "_append_batch", side_effect=hub.HubUnavailable("share gone")):
            with self.assertRaises(dataset_builder.DatasetError):
                dataset_builder.add_cases(shared, ["C004"], by="One")
        self.assertEqual(len(review_store._read_source_rows(shared.workbook)), 4)
        self.assertEqual(dataset_builder.find_new_cases(shared), ["C004"])
        self.assertEqual(dataset_builder.add_cases(shared, ["C004"], by="One"), ["C004"])
        self.assertEqual(len(review_store._read_source_rows(shared.workbook)), 4)
        batch = dataset_builder.read_case_log(self.work)["batches"][-1]
        self.assertEqual((batch["cases"], batch["case_entries"]), (["C004"], []))
        self.assertEqual(dataset_builder.find_new_cases(shared), [])

    def test_a_fresh_lock_stays_fresh_whatever_this_pcs_clock_says(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        (self.work / dataset_builder.LOCK_FILE).write_text("{}", encoding="utf-8")
        later = time.time() + 3600
        with unittest.mock.patch.object(dataset_builder.time, "time", return_value=later):
            with self.assertRaises(dataset_builder.DatasetError):
                dataset_builder.add_cases(shared, ["C004"], by="One")

    def test_change_is_ours_only_for_the_workbook_the_log_wrote(self) -> None:
        shared = self.create()
        copy = self.temp / "copy.xlsx"
        write_case(self.data, "C004")
        dataset_builder.add_cases(shared, ["C004"], by="One")
        shutil.copy2(shared.workbook, copy)
        self.assertTrue(dataset_builder.change_is_ours(shared, copy))
        write_findings(copy, [("A001", 1.0, 1.0, 1.0)])
        self.assertFalse(dataset_builder.change_is_ours(shared, copy))

    def test_case_info_names_the_batch(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        dataset_builder.add_cases(shared, ["C004"], by="Reader One")
        info = dataset_builder.case_info(dataset_builder.read_case_log(self.work))
        self.assertEqual(info["A001"]["case_batch"], "initial")
        self.assertEqual(info["A001"]["case_added_by"], "tester")
        self.assertEqual((info["C004"]["case_batch"], info["C004"]["case_added_by"]), ("added", "Reader One"))
        self.assertEqual(dataset_builder.case_info(None), {})


class CaseEntryStoreTests(Fixture):
    def test_is_case_entry(self) -> None:
        self.assertTrue(review_store.is_case_entry({"source_readers": " Case Entry "}))
        self.assertTrue(review_store.is_case_entry({"source_readers": "case entry\t"}))
        self.assertFalse(review_store.is_case_entry({"source_readers": "earlier read"}))
        self.assertFalse(review_store.is_case_entry({"source_readers": None}))
        self.assertFalse(review_store.is_case_entry({}))

    def test_case_list_counts_entries_and_a_verdict_on_one_reads_the_case(self) -> None:
        shared = self.create()
        db = self.store(shared)
        review_store.register_reader(db, "r")
        item = review_store.list_cases(db, "r", 1)[0]
        self.assertEqual((item["finding_count"], item["case_entry_count"]), (1, 1))
        self.assertEqual(item["reader_review_status"], "Unreviewed")
        entry = review_store.list_targets(db, "A001", "r", 1)[0]
        review_store.save_review(db, target_id=entry["target_id"], case_id="A001", reader_id="r", review_round=1, verify=0, comment="")
        self.assertEqual(review_store.list_cases(db, "r", 1)[0]["reader_review_status"], "Reviewed")

    def test_the_entry_comes_first_and_is_named_whole_scan(self) -> None:
        shared = self.create()
        db = self.store(shared)
        review_store.register_reader(db, "r")
        review_store.add_manual_annotation(db, case_id="A001", ras=(1.0, 2.0, 3.0), reader_id="r", review_round=1)
        targets = review_store.list_targets(db, "A001", "r", 1)
        self.assertEqual([t["is_case_entry"] for t in targets], [True, False])
        self.assertEqual(targets[0]["label"], "Whole scan")

    def test_export_marks_entries_and_the_batch_at_the_end(self) -> None:
        shared = self.create()
        write_case(self.data, "C004")
        dataset_builder.add_cases(shared, ["C004"], by="Reader One")
        out = self.temp / "results.xlsx"
        hub.export_all(shared, out)
        book = load_workbook(out, read_only=True)
        rows = list(book["findings"].iter_rows(values_only=True))
        book.close()
        header = list(rows[0])
        self.assertEqual(header[-4:], review_store.CASE_EXPORT_COLUMNS)
        self.assertEqual(header[:3], ["case_id", "target_id", "origin"])
        by_case = {row[0]: dict(zip(header, row)) for row in rows[1:]}
        self.assertEqual(by_case["A001"]["is_case_entry"], "yes")
        self.assertEqual(by_case["A001"]["case_batch"], "initial")
        self.assertEqual(by_case["C004"]["case_batch"], "added")
        self.assertEqual(by_case["C004"]["case_added_by"], "Reader One")
        self.assertTrue(by_case["C004"]["case_added_at"])


if __name__ == "__main__":
    unittest.main()
