"""Run French business-task LLM benchmarks with reproducible outputs.

Input format: JSONL where each row includes:
{
  "id": "legal-001",
  "category": "juridique",
  "prompt": "...",
  "reference": "..."
}
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Iterable
import urllib.error
import urllib.request


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE)
    return text.strip()


def _token_f1(reference: str, prediction: str) -> float:
    ref_tokens = _normalize(reference).split()
    pred_tokens = _normalize(prediction).split()
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0

    ref_counts: dict[str, int] = defaultdict(int)
    pred_counts: dict[str, int] = defaultdict(int)
    for token in ref_tokens:
        ref_counts[token] += 1
    for token in pred_tokens:
        pred_counts[token] += 1

    overlap = sum(min(ref_counts[token], pred_counts[token]) for token in ref_counts)
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _exact_match(reference: str, prediction: str) -> bool:
    return _normalize(reference) == _normalize(prediction)


def _lcs_length(reference_tokens: list[str], prediction_tokens: list[str]) -> int:
    if not reference_tokens or not prediction_tokens:
        return 0
    rows = len(reference_tokens) + 1
    cols = len(prediction_tokens) + 1
    matrix = [[0] * cols for _ in range(rows)]
    for i, ref_token in enumerate(reference_tokens, start=1):
        for j, pred_token in enumerate(prediction_tokens, start=1):
            if ref_token == pred_token:
                matrix[i][j] = matrix[i - 1][j - 1] + 1
            else:
                matrix[i][j] = max(matrix[i - 1][j], matrix[i][j - 1])
    return matrix[-1][-1]


def _rouge_l_f1(reference: str, prediction: str) -> float:
    ref_tokens = _normalize(reference).split()
    pred_tokens = _normalize(prediction).split()
    if not ref_tokens and not pred_tokens:
        return 1.0
    if not ref_tokens or not pred_tokens:
        return 0.0
    lcs = _lcs_length(ref_tokens, pred_tokens)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    category: str
    prompt: str
    reference: str

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "BenchmarkSample":
        missing = [key for key in ("id", "category", "prompt", "reference") if key not in row]
        if missing:
            raise ValueError(f"Missing keys in dataset row: {', '.join(missing)}")
        return cls(
            sample_id=str(row["id"]),
            category=str(row["category"]),
            prompt=str(row["prompt"]),
            reference=str(row["reference"]),
        )


@dataclass(frozen=True)
class SampleResult:
    sample_id: str
    category: str
    model: str
    prompt: str
    reference: str
    prediction: str
    exact_match: bool
    token_f1: float
    rouge_l_f1: float
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _load_dataset(path: Path, max_samples: int | None = None) -> list[BenchmarkSample]:
    samples, errors = _parse_dataset(path, max_samples=max_samples)
    if errors:
        preview = "\n".join(f"- {err}" for err in errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n- ... and {len(errors) - 20} more error(s)"
        raise ValueError(f"Dataset validation failed:\n{preview}{suffix}")
    return samples


def _validate_row(row: object, line_number: int) -> list[str]:
    if not isinstance(row, dict):
        return [f"Line {line_number}: expected a JSON object."]
    errors: list[str] = []
    for field in ("id", "category", "prompt", "reference"):
        if field not in row:
            errors.append(f"Line {line_number}: missing required field '{field}'.")
            continue
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            errors.append(f"Line {line_number}: field '{field}' must be a non-empty string.")
    return errors


def _parse_dataset(
    path: Path, max_samples: int | None = None
) -> tuple[list[BenchmarkSample], list[str]]:
    samples: list[BenchmarkSample] = []
    errors: list[str] = []
    parsed_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parsed_rows += 1
            if max_samples and parsed_rows > max_samples:
                break
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_number}: invalid JSON ({exc.msg}).")
                continue

            row_errors = _validate_row(row, line_number)
            if row_errors:
                errors.extend(row_errors)
                continue

            samples.append(BenchmarkSample.from_row(row))

    if parsed_rows == 0:
        errors.append(f"Dataset is empty: {path}")
    return samples, errors


def _call_openai_compatible(
    *,
    model: str,
    prompt: str,
    base_url: str,
    api_key: str,
    temperature: float,
    timeout_seconds: int = 120,
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    request = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
    parsed = json.loads(body)
    return str(parsed["choices"][0]["message"]["content"])


def _predict(
    sample: BenchmarkSample,
    *,
    model: str,
    provider: str,
    base_url: str,
    api_key: str | None,
    temperature: float,
    mock_mode: str,
) -> tuple[str, str | None]:
    if mock_mode == "echo":
        return sample.prompt, None
    if mock_mode == "reference":
        return sample.reference, None

    if provider != "openai-compatible":
        return "", f"Unsupported provider: {provider}"

    if not api_key:
        return "", "Missing API key. Set --api-key or OPENAI_API_KEY."

    try:
        prediction = _call_openai_compatible(
            model=model,
            prompt=sample.prompt,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        return prediction, None
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return "", f"HTTP {exc.code}: {body}"
    except Exception as exc:  # noqa: BLE001
        return "", str(exc)


def _aggregate(results: Iterable[SampleResult]) -> dict[str, object]:
    rows = list(results)
    by_category: dict[str, list[SampleResult]] = defaultdict(list)
    for row in rows:
        by_category[row.category].append(row)

    def _summary(items: list[SampleResult]) -> dict[str, object]:
        non_error = [item for item in items if item.error is None]
        if not non_error:
            return {
                "count": len(items),
                "error_rate": 1.0,
                "exact_match_rate": 0.0,
                "token_f1_avg": 0.0,
                "rouge_l_f1_avg": 0.0,
                "latency_ms_avg": 0.0,
            }
        return {
            "count": len(items),
            "error_rate": 1.0 - (len(non_error) / len(items)),
            "exact_match_rate": sum(1 for item in non_error if item.exact_match) / len(non_error),
            "token_f1_avg": statistics.fmean(item.token_f1 for item in non_error),
            "rouge_l_f1_avg": statistics.fmean(item.rouge_l_f1 for item in non_error),
            "latency_ms_avg": statistics.fmean(item.latency_ms for item in non_error),
        }

    overall = _summary(rows)
    categories = {category: _summary(items) for category, items in sorted(by_category.items())}
    return {"overall": overall, "categories": categories}


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_markdown_report(path: Path, model: str, dataset: Path, aggregate: dict[str, object]) -> None:
    overall = aggregate["overall"]
    categories = aggregate["categories"]
    lines = [
        "# Benchmark Summary",
        "",
        f"- Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"- Model: `{model}`",
        f"- Dataset: `{dataset}`",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Samples | {overall['count']} |",
        f"| Error rate | {overall['error_rate'] * 100:.2f}% |",
        f"| Exact match | {overall['exact_match_rate'] * 100:.2f}% |",
        f"| Token F1 | {overall['token_f1_avg']:.4f} |",
        f"| ROUGE-L F1 | {overall['rouge_l_f1_avg']:.4f} |",
        f"| Latency (ms) | {overall['latency_ms_avg']:.2f} |",
        "",
        "## By Category",
        "",
        "| Category | Samples | Error rate | Exact match | Token F1 | ROUGE-L F1 | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, summary in categories.items():
        lines.append(
            f"| {category} | {summary['count']} | {summary['error_rate'] * 100:.2f}% | "
            f"{summary['exact_match_rate'] * 100:.2f}% | {summary['token_f1_avg']:.4f} | "
            f"{summary['rouge_l_f1_avg']:.4f} | "
            f"{summary['latency_ms_avg']:.2f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM benchmarks on French business tasks.")
    parser.add_argument("--dataset", required=True, help="Path to dataset JSONL file.")
    parser.add_argument("--model", required=True, help="Model name sent to the provider API.")
    parser.add_argument(
        "--provider",
        default="openai-compatible",
        choices=["openai-compatible"],
        help="LLM provider adapter.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="Base URL for OpenAI-compatible API.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY"),
        help="API key. Defaults to OPENAI_API_KEY env var.",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit number of samples.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate dataset schema and exit without running inference.",
    )
    parser.add_argument(
        "--mock",
        choices=["none", "reference", "echo"],
        default="none",
        help="Mock prediction mode for local testing.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where benchmark artifacts are written. Default: results/runs/<timestamp>.",
    )
    return parser.parse_args()


def main() -> int:
    args = _build_args()
    dataset_path = Path(args.dataset).resolve()
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 2

    samples, dataset_errors = _parse_dataset(dataset_path, max_samples=args.max_samples)
    if dataset_errors:
        print("Dataset validation failed:", file=sys.stderr)
        for error in dataset_errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    if args.validate_only:
        print(f"Dataset is valid: {len(samples)} samples.")
        return 0

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else Path("results/runs").resolve() / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[SampleResult] = []
    for index, sample in enumerate(samples, start=1):
        started = time.perf_counter()
        prediction, error = _predict(
            sample,
            model=args.model,
            provider=args.provider,
            base_url=args.base_url,
            api_key=args.api_key,
            temperature=args.temperature,
            mock_mode=args.mock,
        )
        latency_ms = (time.perf_counter() - started) * 1000

        if error is None:
            exact_match = _exact_match(sample.reference, prediction)
            token_f1 = _token_f1(sample.reference, prediction)
            rouge_l_f1 = _rouge_l_f1(sample.reference, prediction)
        else:
            exact_match = False
            token_f1 = 0.0
            rouge_l_f1 = 0.0

        result = SampleResult(
            sample_id=sample.sample_id,
            category=sample.category,
            model=args.model,
            prompt=sample.prompt,
            reference=sample.reference,
            prediction=prediction,
            exact_match=exact_match,
            token_f1=token_f1,
            rouge_l_f1=rouge_l_f1,
            latency_ms=latency_ms,
            error=error,
        )
        results.append(result)

        status = "ok" if error is None else f"error={error}"
        print(f"[{index}/{len(samples)}] {sample.sample_id} ({sample.category}) -> {status}")

    aggregate = _aggregate(results)

    _write_jsonl(output_dir / "predictions.jsonl", (row.to_dict() for row in results))
    (output_dir / "summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_markdown_report(output_dir / "summary.md", args.model, dataset_path, aggregate)

    print("")
    print(f"Benchmark completed. Artifacts written to: {output_dir}")
    print(f"- predictions: {output_dir / 'predictions.jsonl'}")
    print(f"- summary    : {output_dir / 'summary.json'}")
    print(f"- report     : {output_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
