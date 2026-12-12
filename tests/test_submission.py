import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.data import write_predictions


class SubmissionTest(unittest.TestCase):
    def test_exact_header_preserves_ids_and_prices(self):
        rows = [("007", "12,5"), ("005", "NONE")]
        with TemporaryDirectory() as work:
            path = Path(work) / "answer.csv"
            self.assertEqual(write_predictions(path, rows), len(rows))
            self.assertEqual(path.read_bytes().splitlines()[0], b"chat_id,target_price")
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                self.assertEqual(next(reader), ["chat_id", "target_price"])
                self.assertEqual(list(reader), [list(row) for row in rows])
