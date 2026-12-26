import csv
import tempfile
import unittest
from pathlib import Path

from scripts.make_3d_table import make_table


class Make3DTableTests(unittest.TestCase):
    def _write_scores(
        self, results_dir, intrinsics_source=None,
        filename="lk_depth_tapvid3d_test.csv", sequence="juggle_5",
    ):
        path = results_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            columns = ["name", "3D-AJ", "APD_3D", "OA"]
            if intrinsics_source is not None:
                columns.append("intrinsics_source")
            writer = csv.writer(file)
            writer.writerow(columns)
            row = [sequence, 0.8, 0.7, 0.9]
            if intrinsics_source is not None:
                row.append(intrinsics_source)
            writer.writerow(row)

    def _table_rows(self, results_dir, root):
        subset = root / "subset.txt"
        subset.write_text("juggle_5\n", encoding="utf-8")
        output = results_dir / "table.csv"
        make_table(results_dir, subset, output)
        with output.open(newline="", encoding="utf-8") as file:
            return [
                row
                for row in csv.DictReader(file)
                if row["tracker"] == "lk_depth"
            ]

    def test_unversioned_results_stay_pending(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(results_dir)

            rows = self._table_rows(results_dir, root)

        self.assertTrue(all(row["status"] == "pending" for row in rows))
        self.assertTrue(all(not row["3D-AJ"] for row in rows))

    def test_wrong_intrinsics_source_stays_pending(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(results_dir, "estimated")

            rows = self._table_rows(results_dir, root)

        self.assertTrue(all(row["status"] == "pending" for row in rows))

    def test_current_dataset_intrinsics_results_complete(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(results_dir, "dataset")

            rows = self._table_rows(results_dir, root)

        self.assertTrue(all(row["status"] == "complete" for row in rows))

    def test_corrected_juggle_csv_fills_only_its_q10_sequence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(
                results_dir,
                "dataset",
                "lk_depth_vggt_juggle_5.csv",
            )
            subset = root / "subset.txt"
            subset.write_text(
                "Apartment_release_clean_seq148_7\njuggle_5\n",
                encoding="utf-8",
            )
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)
            with output.open(newline="", encoding="utf-8") as file:
                rows = [
                    row
                    for row in csv.DictReader(file)
                    if row["tracker"] == "lk_depth"
                ]

        juggle_row = next(row for row in rows if row["sequence"] == "juggle_5")
        apartment_row = next(
            row for row in rows
            if row["sequence"] == "Apartment_release_clean_seq148_7"
        )
        mean_row = next(row for row in rows if row["sequence"] == "mean")
        self.assertEqual(juggle_row["status"], "complete")
        self.assertEqual(juggle_row["3D-AJ"], "0.8")
        self.assertEqual(juggle_row["source_csv"], "lk_depth_vggt_juggle_5.csv")
        self.assertEqual(apartment_row["status"], "pending")
        self.assertEqual(mean_row["status"], "pending")

    def test_juggle_cotracker_ablation_csv_is_reusable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(
                results_dir,
                "estimated",
                "cotracker3_depth_vggt_k_vggt_juggle_5.csv",
            )
            subset = root / "subset.txt"
            subset.write_text("juggle_5\n", encoding="utf-8")
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)
            with output.open(newline="", encoding="utf-8") as file:
                rows = [
                    row
                    for row in csv.DictReader(file)
                    if row["tracker"] == "cotracker3_depth_vggt_k"
                ]

        juggle_row = next(row for row in rows if row["sequence"] == "juggle_5")
        self.assertEqual(juggle_row["status"], "complete")
        self.assertEqual(juggle_row["source_csv"], "cotracker3_depth_vggt_k_vggt_juggle_5.csv")

    def test_separate_adt_output_path_is_a_q10_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            self._write_scores(
                results_dir,
                "dataset",
                "adt_apartment/lk_depth.csv",
                "Apartment_release_clean_seq148_7",
            )
            subset = root / "subset.txt"
            subset.write_text(
                "Apartment_release_clean_seq148_7\njuggle_5\n",
                encoding="utf-8",
            )
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)
            with output.open(newline="", encoding="utf-8") as file:
                rows = [
                    row
                    for row in csv.DictReader(file)
                    if row["tracker"] == "lk_depth"
                ]

        apartment_row = next(
            row for row in rows
            if row["sequence"] == "Apartment_release_clean_seq148_7"
        )
        self.assertEqual(apartment_row["status"], "complete")
        self.assertEqual(apartment_row["source_csv"], "lk_depth.csv")

    def test_historical_vggt_juggle_csv_does_not_complete_q10(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            results_dir.mkdir()
            with (results_dir / "vggt_3d_vggt_juggle_5.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow(("name", "3D-AJ", "APD_3D", "OA"))
                writer.writerow(("juggle_5", 0.9, 0.9, 0.9))

            subset = root / "subset.txt"
            subset.write_text("juggle_5\n", encoding="utf-8")
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)

            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            vggt_rows = [row for row in rows if row["tracker"] == "vggt_3d"]

        self.assertEqual(len(vggt_rows), 2)
        self.assertTrue(all(row["status"] == "pending" for row in vggt_rows))
        self.assertTrue(
            all(
                not row[metric]
                for row in vggt_rows
                for metric in ("3D-AJ", "APD_3D", "OA")
            )
        )
