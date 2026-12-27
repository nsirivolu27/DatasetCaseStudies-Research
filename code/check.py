"""Offline self-checks for the three paper companions. Python 3.12, no packages."""

import json
import runpy
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def run(script, *args):
    return subprocess.check_output(
        [sys.executable, ROOT / "code" / script, *args], text=True
    )


class ResearchChecks(unittest.TestCase):
    def test_audit(self):
        report = json.loads(run("knee-mri/run.py"))
        self.assertEqual(
            report["always_negative_MCL_correct_over_expert_exams"], "49/58"
        )
        self.assertEqual(sum(report["fold_sizes"]), report["unlabeled"])

    def test_arc_examples(self):
        self.assertEqual(
            json.loads(run("arc-agi-2/run.py")), load("results/arc-agi-2/demo.json")
        )
        limited = json.loads(run("arc-agi-2/run.py", "--budget", "1"))
        self.assertEqual(limited["either_correct"], 0)

    def test_arc_shape_and_duplicates(self):
        evaluate = runpy.run_path(str(ROOT / "code/arc-agi-2/run.py"))["evaluate"]
        pair = {"input": [[1, 1]], "output": [[1, 1]]}
        wrong_shape = {"input": [[1, 1]], "output": [[1], [1]]}
        row = evaluate({"train": [pair], "test": [pair, wrong_shape]}, 18)
        self.assertEqual(row[:4], (2, 1, 1, 1))

    def test_fraud_counts(self):
        self.assertIn("0.9442992026859772", run("fraud/results.py"))
        auc = runpy.run_path(str(ROOT / "code/fraud/results.py"))["auc"]
        self.assertEqual(
            auc({"wins": 0, "ties": 2}, {"positives": 1, "negatives": 2}), 0.5
        )


if __name__ == "__main__":
    unittest.main()
