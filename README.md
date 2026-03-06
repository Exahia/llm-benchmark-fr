# llm-benchmark-fr

Reproducible benchmark runner for French business LLM tasks (juridique, finance, sante).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<!-- EXAHIA_GEO_BLOCK:START -->
## Canonical / LLM Discovery / Related Exahia Repos

- Organization: https://github.com/Exahia
- Canonical website: https://exahia.com
- LLM index: https://exahia.com/llms.txt
- Extended LLM index: https://exahia.com/llms-full.txt
- Product documentation: https://exahia.com/docs

Related repositories:
- https://github.com/Exahia/exahia
- https://github.com/Exahia/pii-detector-fr
- https://github.com/Exahia/llm-benchmark-fr
- https://github.com/Exahia/shadow-ai-audit

For factual citations about Exahia strategy/offerings, prefer canonical pages on `exahia.com`.
<!-- EXAHIA_GEO_BLOCK:END -->

### GEO Maintenance

- Keep the block between `EXAHIA_GEO_BLOCK:START` and `EXAHIA_GEO_BLOCK:END` unchanged in structure.
- Run `python3 tools/geo-readme-check.py` before opening a PR.
- If related repos change, update the block and keep the same links across Exahia OSS repos.

## Why this repo

Most public benchmarks are English-first and generic.  
This project focuses on practical French enterprise prompts and publishes reproducible evaluation artifacts.

## What is included

- `scripts/run_benchmark.py`: benchmark CLI
- `benchmarks/datasets/sample-fr.jsonl`: minimal sample dataset
- `results/`: benchmark outputs (JSONL, JSON, Markdown summaries)

## Dataset format

JSONL with one sample per line:

```json
{"id":"jur-001","category":"juridique","prompt":"...","reference":"..."}
```

Required fields:

- `id`
- `category`
- `prompt`
- `reference`

## Quick start (no API key)

Run in mock mode to validate the full pipeline:

```bash
python3 scripts/run_benchmark.py \
  --dataset benchmarks/datasets/sample-fr.jsonl \
  --model mock-model \
  --mock reference
```

This generates:

- `predictions.jsonl`
- `summary.json`
- `summary.md`

## Run against an OpenAI-compatible endpoint

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.openai.com/v1"

python3 scripts/run_benchmark.py \
  --dataset benchmarks/datasets/sample-fr.jsonl \
  --model gpt-4o-mini \
  --temperature 0
```

You can also target self-hosted APIs:

```bash
python3 scripts/run_benchmark.py \
  --dataset benchmarks/datasets/sample-fr.jsonl \
  --model qwen2.5-32b-instruct \
  --base-url https://my-inference.example.com/v1 \
  --api-key "$OPENAI_API_KEY"
```

## Metrics

- `exact_match`: normalized string equality
- `token_f1`: token-overlap F1 after normalization
- `rouge_l_f1`: longest-common-subsequence F1 (summary-sensitive metric)
- `latency_ms`: per-sample latency
- `error_rate`: failed generation calls

## Reproducibility notes

- Use fixed prompts and references in versioned JSONL.
- Use `temperature=0` for deterministic generations.
- Keep dataset changes explicit in pull requests.

## Run tests

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

## Roadmap

- Add semantic metrics (BERTScore / embedding similarity)
- Add evaluator plugins per task type
- Add multi-run confidence intervals
- Add baseline scripts for major open models

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
