import csv
import tempfile
import unittest
from pathlib import Path

from scripts.make_3d_table import make_table


class Make3DTableTests(unittest.TestCase):
    def _write_scores(self, path, sequence, scores, intrinsics_source=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            columns = ["name", "3D-AJ", "APD_3D", "OA"]
            row = [sequence, *scores]
            if intrinsics_source is not None:
                columns.append("intrinsics_source")
                row.append(intrinsics_source)
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerow(row)

    def _read_tracker_rows(self, output, tracker):
        with output.open(newline="", encoding="utf-8") as file:
            return [
                row for row in csv.DictReader(file) if row["tracker"] == tracker
            ]

    def test_adt_evaluations_fill_apartment_rows_with_matching_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            apartment = "Apartment_release_clean_seq148_7"
            adt_files = {
                "lk_depth": ("dataset", (0.1, 0.2, 0.9)),
                "dino_sim_depth": ("dataset", (0.2, 0.3, 0.8)),
                "dino_cv_3d": ("dataset", (0.3, 0.4, 0.7)),
                "lk_dino_depth": ("dataset", (0.4, 0.5, 0.6)),
                "cotracker3_depth": ("dataset", (0.5, 0.6, 0.5)),
                "cotracker3_depth_vggt_k": ("estimated", (0.6, 0.7, 0.4)),
            }
            for tracker, (provenance, scores) in adt_files.items():
                self._write_scores(
                    results_dir / "adt_apartment" / f"{tracker}.csv",
                    apartment,
                    scores,
                    provenance,
                )

            subset = root / "subset.txt"
            subset.write_text(f"{apartment}\njuggle_5\n", encoding="utf-8")
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)

            for tracker in adt_files:
                apartment_row = next(
                    row
                    for row in self._read_tracker_rows(output, tracker)
                    if row["sequence"] == apartment
                )
                self.assertEqual(apartment_row["status"], "complete", tracker)
                self.assertEqual(apartment_row["source_csv"], f"{tracker}.csv")
            cotracker_ablation = next(
                row
                for row in self._read_tracker_rows(
                    output, "cotracker3_depth_vggt_k"
                )
                if row["sequence"] == apartment
            )
            self.assertEqual(cotracker_ablation["3D-AJ"], "0.6")

    def test_adt_result_with_outdated_intrinsics_is_ignored(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            self._write_scores(
                results_dir / "adt_apartment" / "lk_depth.csv",
                "Apartment_release_clean_seq148_7",
                (0.9, 0.9, 0.9),
                "estimated",
            )
            subset = root / "subset.txt"
            subset.write_text("Apartment_release_clean_seq148_7\n", encoding="utf-8")
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)
            rows = self._read_tracker_rows(output, "lk_depth")

        self.assertTrue(all(row["status"] == "pending" for row in rows))
        self.assertTrue(all(not row["3D-AJ"] for row in rows))

    def test_named_vggt_intrinsics_ablation_without_provenance_is_kept(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            self._write_scores(
                results_dir / "cotracker3_depth_vggt_k_tapvid3d_test.csv",
                "juggle_5",
                (0.02, 0.03, 0.9),
            )
            subset = root / "subset.txt"
            subset.write_text("juggle_5\n", encoding="utf-8")
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)
            rows = self._read_tracker_rows(output, "cotracker3_depth_vggt_k")

        juggle_row = next(row for row in rows if row["sequence"] == "juggle_5")
        self.assertEqual(juggle_row["status"], "complete")
        self.assertEqual(
            juggle_row["source_csv"], "cotracker3_depth_vggt_k_tapvid3d_test.csv"
        )

    def test_corrected_juggle_baselines_and_d4rt_result_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_dir = root / "results"
            baselines = {
                "lk_depth": (0.12679018960638588, "lk_depth_vggt_juggle_5.csv"),
                "dino_sim_depth": (
                    0.10435361423937281,
                    "dino_sim_depth_vggt_juggle_5.csv",
                ),
                "dino_cv_3d": (
                    0.10462004126758977,
                    "dino_cv_3d_vggt_juggle_5.csv",
                ),
                "lk_dino_depth": (
                    0.1299804192873521,
                    "lk_dino_depth_vggt_juggle_5.csv",
                ),
                "cotracker3_depth": (
                    0.1603054339704582,
                    "cotracker3_depth_vggt_juggle_5.csv",
                ),
            }
            for tracker, (score, filename) in baselines.items():
                self._write_scores(
                    results_dir / filename,
                    "juggle_5",
                    (score, 0.2, 0.9),
                )
            self._write_scores(
                results_dir / "d4rt_stock_vggt_juggle_5.csv",
                "juggle_5",
                (0.09737664101002755, 0.14931005792687713, 0.9413304410701374),
            )
            subset = root / "subset.txt"
            subset.write_text(
                "Apartment_release_clean_seq148_7\njuggle_5\n", encoding="utf-8"
            )
            output = results_dir / "table.csv"
            make_table(results_dir, subset, output)

            for tracker, (score, filename) in baselines.items():
                juggle_row = next(
                    row
                    for row in self._read_tracker_rows(output, tracker)
                    if row["sequence"] == "juggle_5"
                )
                self.assertEqual(juggle_row["3D-AJ"], str(score))
                self.assertEqual(juggle_row["source_csv"], filename)
            d4rt_row = next(
                row
                for row in self._read_tracker_rows(output, "d4rt")
                if row["sequence"] == "juggle_5"
            )
            self.assertEqual(d4rt_row["3D-AJ"], "0.09737664101002755")
            self.assertEqual(d4rt_row["source_csv"], "d4rt_stock_vggt_juggle_5.csv")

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
