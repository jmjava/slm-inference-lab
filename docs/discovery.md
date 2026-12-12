# Discovery

Inspected on 12 December 2026 (America/New_York). slm-fornax calls Fornax4j. It does not vendor llama.cpp and it does not depend on the Kiln Maven coordinates still referenced by `jmjava/slm-kiln`.

There is no GitHub repository named `slm-embabel`. Training lives in `jmjava/embabel-slm`.

## Repositories

| Repository | Commit | What it actually is |
| --- | --- | --- |
| [liberation-data/fornax4j](https://github.com/liberation-data/fornax4j) | `df886df38a18b4724d7ed93e74d726628a50eb31` (12 Dec 2026, 7:29 a.m. ET) | JVM engine. Maven artifact used here is `org.fornax4j:fornax-llama:0.3.15`, whose sources were read. HEAD is not assumed to match that jar. |
| [jmjava/slm-kiln](https://github.com/jmjava/slm-kiln) | `a1042217eb206aff465f55db0419409d8184d114` (25 Nov 2026, 10:05 p.m. ET) | Previous runner. Composite-builds `org.liberationdata.kiln:kiln-llama:0.1.0-SNAPSHOT` and imports `org.liberationdata.kiln.llama.LlamaModel`. |
| [jmjava/embabel-slm](https://github.com/jmjava/embabel-slm) | `2e85a6ad7fd1fa431208d88846cf2a6eeeabd8c4` (6 Dec 2026, 2:15 p.m. ET) | Embabel training program, M0.5 tasks E01–E20, runner `python3 -m runner`. Weights are not in git. The latest commit says no holdout row was scored. |
| [jmjava/drivine-slm](https://github.com/jmjava/drivine-slm) | `71587fb4f6f6d9da88277a0477a4868176c3415d` (27 Nov 2026, 9:32 p.m. ET) | Drivine corpus and pilot tasks. Confirmatory 371-task holdout is not in the repo; pilot tasks must not support confirmatory claims. |
| [jmjava/slm-setup](https://github.com/jmjava/slm-setup) | `67b62587ced1b6551c1bc4709a67a893743f99f5` (27 Nov 2026, 12:35 a.m. ET) | stdio MCP bridge to Ollama (`local_code`, `local_refactor`, `local_generate_tests`, `local_explain`, `local_review`, `local_status`). |
| [Graphify-Labs/graphify](https://github.com/Graphify-Labs/graphify) | `464e551a0dea57f821965c5b2085ab0aa99dfc53` (12 Dec 2026, 1:51 a.m. ET) | Local code graph. Package name on PyPI is `graphifyy`. |

## Fornax4j interfaces that exist

`org.liberationdata.fornax.llama.LlamaModel` in fornax-llama 0.3.15:

- Constructors `(path)`, `(path, gpuLayers, contextSize)`, and `(path, gpuLayers, contextSize, slots)`. `slots` is 1–256. A path that exists is a file. A Hugging Face `owner/repo:QUANT` or a catalogue alias such as `qwen3-coder-30b` downloads on first use.
- `chat(List<Message>, Options, Consumer<String>)` streams pieces. Empty pieces are polls and are not the first token.
- `Options` fields are `maxTokens`, `temperature`, `topP`, `minP`, `seed`, `thinking`, `reasoningEffort`. `seed` of `-1` is random. There is no cache-policy field and no draft-model field.
- `Result` is `(text, promptTokens, generatedTokens, reasoning)`.
- `kvCacheBytes(gguf, contextTokens)` is a header estimate of F16 key/value bytes. It is not a live allocation reading, and calling it loads the engine library.
- GPU backends published as natives include Linux x86_64 Vulkan. ROCm/HIP, CUDA, and CPU are not separate artifacts in the 0.3.15 coordinates this project pins. `fornax-jitllm` is a different engine (TornadoVM: CUDA, OpenCL, Metal) and is not wired here.
- Each `chat` starts from an empty context. The model object keeps weights resident until `close()`.

## Fornax4j interfaces that do not exist

Searched `LlamaModel.java` from the 0.3.15 sources jar:

- No speculative decoding, draft model, n-gram speculation, or multi-token prediction parameter.
- No cached-token counter, cache-hit percentage, or prefix-cache reset.
- No separated prefill and decode timers on `Result`.

slm-fornax records those metrics as unavailable. It does not estimate them. Cells with speculation enabled are skipped on the Fornax backend.

`kvCacheBytes` may be stored as **derived** when the call succeeds, with a note that it is a header estimate.

## Training artifacts and tasks

`embabel-slm/models/README.md` says weights stay off git. `slm-kiln/config/models.example.json` points at `models/embabel-base.gguf`, `models/embabel-lora-merged.gguf`, and `models/drivine-lora-merged.gguf`. Those paths are the registry entries. Importing a file records a SHA-256 and does not commit the bytes.

Held-out Embabel prompts are `benchmark/specs/E01.json`–`E20.json` plus `KB01.json` (`task_id`, `prompt`, `checks.compile`, `structure_checks`). They are not copied into this repo. Point `--tasks` at a checkout.

Drivine pilot tasks use `task_spec_version`, `prompt`, and `checks`. The pilot set is not the 371-task confirmatory holdout. Package and JVM oracles stay in `drivine-slm`.

`slm-setup` remains an Ollama MCP bridge. slm-fornax does not replace it and does not route Cursor traffic.

## Graphify

Code-only extraction is local tree-sitter and needs no API key:

- `graphify extract <root> --code-only`
- `graphify update <root> --code-only`
- `graphify query "<question>" --budget N --depth N` (defaults documented as budget 2000 and depth 2)

Queries read `graph.json` locally. Documents, PDFs, and images need a configured LLM unless `--code-only` is set. slm-fornax always passes `--code-only` for indexing.

`--graphify-client python` is optional. It runs `python/graphify_client.py` against the `graphify` import from PyPI package `graphifyy` 0.9.129 (the release at the commit above). Indexing calls `extract`, `build_from_json`, and `to_json`. Query calls `graphify.serve._query_graph_text`, the same function the CLI uses. The script does not implement its own traversal. Index update on this path is a full code re-extract (`incremental: false`), not `graphify update`. The CLI stays the default.

Cited paths that are not files on disk are dropped, and the file bytes are read after the query. Graphify is not treated as the current source. `GRAPHIFY_CLAUDE_PROMPT_CACHE` is an extraction-backend switch for Claude. It is not Fornax prompt-cache instrumentation.

Graphify's tree-sitter edges are calls, imports, and inheritance. There is no separate Spring DI, Spring Security, or Embabel-agent extractor. Lexical search can match those words when they occur in source text. That is labeled as lexical overlap.

## Integration points

| Concern | Owner |
| --- | --- |
| GGUF inference | Fornax4j, called by slm-fornax |
| Training and held-out task definitions | embabel-slm, drivine-slm |
| Code graph | Graphify CLI by default; optional Python client `graphifyy` 0.9.129 |
| MCP to Cursor | slm-setup (Ollama), unchanged |
| Experiment matrix, telemetry, reports | slm-fornax |

## Proposed Fornax changes

Tracked in [fornax-gaps.md](fornax-gaps.md). They are not implemented inside this repository.
