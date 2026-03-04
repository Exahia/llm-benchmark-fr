"""Smoke tests for the benchmark runner."""

from __future__ import annotations

from pathlib import Path
import contextlib
import io
import tempfile
import unittest
from unittest import mock

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_benchmark as rb  # noqa: E402


class BenchmarkRunnerTests(unittest.TestCase):
    def test_token_f1_exact_match(self) -> None:
        self.assertEqual(1.0, rb._token_f1("bonjour monde", "bonjour monde"))

    def test_token_f1_no_overlap(self) -> None:
        self.assertEqual(0.0, rb._token_f1("alpha beta", "gamma delta"))

    def test_rouge_l_f1_exact_match(self) -> None:
        self.assertEqual(1.0, rb._rouge_l_f1("bonjour monde", "bonjour monde"))

    def test_rouge_l_f1_partial_overlap(self) -> None:
        score = rb._rouge_l_f1("alpha beta gamma", "alpha gamma")
        self.assertAlmostEqual(0.8, score, places=4)

    def test_load_dataset(self) -> None:
        payload = (
            '{"id":"1","category":"juridique","prompt":"p","reference":"r"}\n'
            '{"id":"2","category":"finance","prompt":"p2","reference":"r2"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.jsonl"
            dataset.write_text(payload, encoding="utf-8")
            samples = rb._load_dataset(dataset)
        self.assertEqual(2, len(samples))
        self.assertEqual("juridique", samples[0].category)

    def test_dataset_overview_counts_categories(self) -> None:
        payload = (
            '{"id":"1","category":"juridique","prompt":"p","reference":"r"}\n'
            '{"id":"2","category":"finance","prompt":"p2","reference":"r2"}\n'
            '{"id":"3","category":"finance","prompt":"p3","reference":"r3"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.jsonl"
            dataset.write_text(payload, encoding="utf-8")
            samples = rb._load_dataset(dataset)
            overview = rb._dataset_overview(samples)
        self.assertEqual(3, overview["count"])
        self.assertEqual({"finance": 2, "juridique": 1}, overview["categories"])

    def test_main_validate_only(self) -> None:
        payload = (
            '{"id":"1","category":"juridique","prompt":"p","reference":"r"}\n'
            '{"id":"2","category":"finance","prompt":"p2","reference":"r2"}\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "dataset.jsonl"
            dataset.write_text(payload, encoding="utf-8")
            test_argv = [
                "run_benchmark.py",
                "--dataset",
                str(dataset),
                "--model",
                "mock-model",
                "--validate-only",
            ]
            with mock.patch.object(sys, "argv", test_argv):
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exit_code = rb.main()

        output = stdout.getvalue()
        self.assertEqual(0, exit_code)
        self.assertIn("Dataset validation OK.", output)
        self.assertIn("juridique", output)


if __name__ == "__main__":
    unittest.main()
