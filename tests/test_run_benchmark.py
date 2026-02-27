"""Smoke tests for the benchmark runner."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
