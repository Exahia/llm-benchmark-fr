# Contributing to llm-benchmark-fr

## Local Validation

Run the benchmark runner in mock mode before opening a PR:

```bash
python3 scripts/run_benchmark.py \
  --dataset benchmarks/datasets/sample-fr.jsonl \
  --model mock-model \
  --mock reference
```

Also run tests:

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

This must produce artifacts under `results/runs/<timestamp>/` without errors.

## Contribution Types

- New benchmark datasets by domain
- Better evaluation metrics
- Provider adapters
- Quality fixes (parsing, reproducibility, reporting)

## PR Requirements

1. Describe the change and why it matters.
2. Add or update sample data/tests when relevant.
3. Include exact command(s) used for validation.
4. Keep benchmark inputs anonymized (no real personal data).

## Dataset Guidelines

- Use JSONL with explicit `id`, `category`, `prompt`, `reference`.
- Keep prompts stable to preserve comparability.
- Document language and domain scope in PR description.

## Security and Privacy

- Never commit API keys.
- Never publish customer documents.
- Use sanitized examples only.
