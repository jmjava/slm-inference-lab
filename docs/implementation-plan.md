# Implementation plan

## In this tree

1. Registry compatible with `slm-kiln` `models.json` and the extended YAML fields.
2. Fornax, llama.cpp, and OpenAI-compatible adapters. Unsupported switches are skipped or recorded unavailable.
3. Full, lexical, Graphify, hybrid, and minimal context providers. Embedding retrieval refuses.
4. Matrix runner for cells A–L, with budget and concurrency expansion.
5. Task JSON loader and `javac` plus regex checks.
6. JSON, CSV, Markdown, and HTML reports.
7. `slm-fornax` commands: doctor, models, index, benchmark, hardware, cache.

## Later

- Run cells on the GEEKOM A9 Mega after GGUFs are imported. This environment does not contain those weights.
- Point `--tasks` at `embabel-slm/benchmark/specs` and score with that repo's compile classpath.
- Draft-model experiments after Fornax exposes them ([fornax-gaps.md](fornax-gaps.md)).
- A second Ryzen node: independent sessions with an explicit base URL, then any real model-parallel support Fornax adds. No RPC layer is included now.
