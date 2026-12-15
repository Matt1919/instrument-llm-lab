"""CPU-only checks for archived paired trials, sequence parity and mask diagnostics."""
import unittest

from prefix import check


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.data = check.load(check.HERE / "sweep.json")

    def test_duplicate_condition(self):
        arms = self.data["rows"][0]["arms"]
        arms[0] = arms[1]
        with self.assertRaisesRegex(ValueError, "Missing arm"):
            check.summarize(self.data)

    def test_negative_time(self):
        self.data["rows"][0]["arms"][0]["ms"] = -1
        with self.assertRaisesRegex(ValueError, "Invalid trial"):
            check.summarize(self.data)

    def test_mismatches_are_reported(self):
        row = self.data["rows"][0]
        arm = next(a for a in row["arms"] if a["prefix"] == 256)
        arm["token"] = (arm["token"] + 1) % 1000
        follow = self.data["audit"][0]
        follow["outputs"]["256"][0] = (follow["outputs"]["256"][0] + 1) % 1000
        result = check.summarize(self.data)["arms"][1]
        self.assertEqual(result["sequence_differences"], [follow["id"]])
        self.assertEqual(result["first_token_differences"], [[row["id"], row["round"]]])

    def test_mask_control(self):
        data = check.load(check.HERE / "control.json")
        arm = data["rows"][0]["arms"][0]
        arm["skipped_mask"] = not arm["skipped_mask"]
        with self.assertRaisesRegex(ValueError, "Invalid mask"):
            check.control(data)

    def test_use_question_as_sampling_unit(self):
        self.assertEqual(check.paired({"A": [1, 1, 500], "B": [3, 3, 3]}), [2, 1, 3])
