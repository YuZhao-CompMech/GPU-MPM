"""The acceptance checks of examples/validate.py must notice bad results. Uses the stored results, runs no solver."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import validate


def stored(name):
    return json.loads((ROOT / "results" / "validation" / f"{name}.json").read_text(encoding="utf8"))


class AcceptanceTests(unittest.TestCase):
    def test_published_results_pass_in_any_order(self):
        for name in validate.CASES:
            with self.subTest(case=name):
                self.assertEqual(validate.problems(name, stored(name)), [])
                self.assertEqual(validate.problems(name, stored(name)[::-1]), [])

    def test_known_blind_spots(self):
        """A wrong value in a row that is not the last, or a NaN next to valid numbers, must be noticed."""
        for name, row, key, value in (("yield", -2, "plateau_MPa", 12345.0), ("bar", -2, "energy_kept", 0.0),
                                      ("moving", -1, "flight", float("nan")), ("slab", -1, "rms", float("nan"))):
            with self.subTest(case=name):
                rows = stored(name)
                rows[row][key] = value
                self.assertTrue(validate.problems(name, rows))

    def test_every_measured_number_is_checked(self):
        """In every row: NaN and infinity in any number, and a wrong finite value in any result."""
        for name in validate.CASES:
            inputs = {"cells", "time", "precision", "particles", "steps"}
            for i, row in enumerate(stored(name)):
                for key in set(row) - {"cells", "time", "precision"}:
                    for value in (float("nan"), float("inf")) + (() if key in inputs else (-1e9, 1e9)):
                        if value == -1e9 and not key.endswith(("change", "MPa", "kept", "theory", "exact", "centre", "front")):
                            continue                            # an error norm cannot be negative
                        with self.subTest(case=name, row=i, key=key, value=value):
                            rows = copy.deepcopy(stored(name))
                            rows[i][key] = value
                            if name == "wave" and key == "fp32_textbook" and value == 1e9:
                                continue                        # meant to be bad
                            self.assertTrue(validate.problems(name, rows))

    def test_missing_and_repeated_runs(self):
        for name in validate.CASES:
            rows = stored(name)
            for i in range(len(rows)):
                with self.subTest(case=name, row=i):
                    self.assertTrue(validate.problems(name, rows[:i] + rows[i + 1:]))
                    self.assertTrue(validate.problems(name, rows + [rows[i]]))
            self.assertTrue(validate.problems(name, []))

    def test_command_fails_on_a_bad_result(self):
        good, bad = stored("slab"), stored("slab")
        bad[-1]["rms"] = float("nan")
        with tempfile.TemporaryDirectory() as out:
            for rows, fails in ((good, False), (bad, True)):
                with mock.patch.dict(validate.CASES, slab=lambda device, out: rows), \
                        mock.patch.object(sys, "argv", ["validate.py", "--only", "slab", "--device", "cpu", "--out", out]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    if not fails:
                        validate.main()
                        continue
                    with self.assertRaises(SystemExit) as stop:
                        validate.main()
                    self.assertNotIn(stop.exception.code, (None, 0))


if __name__ == "__main__":
    unittest.main()
