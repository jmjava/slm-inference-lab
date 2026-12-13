# Benchmark methodology

Every report names the project, Fornax coordinate, Java version, dataset string from the matrix, hardware probe, model id, and experiment cell.

## What is measured

- Model load time, from the `LlamaModel` constructor or the llama.cpp `--help` probe.
- Time to first non-empty streamed piece, on Fornax.
- `Result.promptTokens` and `Result.generatedTokens`, on Fornax.
- llama.cpp `prompt eval time` and `eval time` lines, when present.
- Remote `usage.prompt_tokens`, `usage.completion_tokens`, and `usage.prompt_tokens_details.cached_tokens` when those fields are present.
- Retrieval and Graphify index wall time.
- Character counts of scanned source and of the retrieved section. A reduction percentage computed from those counts is **derived**, and the note says it is not a tokenizer count.
- `/proc` memory and processor count, DRM card count, and RAPL energy when those files exist.

## What is unavailable

- Fornax cache-hit counters and draft-acceptance counters.
- Token reduction. Character reduction is not relabeled as tokens.
- Percentiles when the sample has fewer than 20 latencies.
- GPU memory, power, and temperature when the corresponding sensor file is absent.
- Embedding retrieval. No embedding index is bundled.
- Compilation against Embabel or Drivine jars. `javac` runs on extracted sources with the platform classpath only. A failure is recorded. Resource-limit cgroups are not applied; the note says so.

## Cache cells

`cold` constructs a new model via `resetCache` and records that Fornax has no prefix cache to clear.

`warm` runs the same prompt twice. The first duration is warmup. It is not a cache hit. Cached token fields stay unavailable.

`disabled` does not prime and does not pass a cache flag the backend does not advertise.

## Speculation cells

If the backend cannot speculative-decode, the cell is skipped. Fornax cannot. llama.cpp can only when `--model-draft` appears in `--help` and a draft file is configured. Acceptance counts stay unavailable unless stdout contains a parsed count. No parser for an unverified acceptance line is invented.

## Context budgets

The matrix lists 2048, 4096, 8192, 16384, 32768, and 65536. A budget above the registry `context_window` is skipped. The character cap used while gathering files is `budget * 4` and is labeled a heuristic. The measured prompt size is the engine token count when the engine reports one.

## Tasks

Pass `--tasks` to a directory of embabel-slm spec JSON, drivine-slm task JSON, or `slm-test-gen` exam folders (`exam-N/candidate.json`). Every file is a separate prompt. This repo does not copy held-out prompts.

A `file_equals` check compares the model text with `expected_content` after stripping each line and dropping blank lines. Indentation and blank lines still pass. A changed token fails. Regex `structure_checks` and optional `javac` still run when the task asks for them.

## Order

The expanded matrix is shuffled with the matrix seed before execution. Repetitions, backends, budgets, and concurrency are part of the expansion.
