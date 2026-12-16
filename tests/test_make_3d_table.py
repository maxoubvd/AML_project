import csv
import tempfile
import unittest
from pathlib import Path

from scripts.make_3d_table import make_table


class Make3DTableTests(unittest.TestCase):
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
