# slm-inference-lab

Local inference and benchmark runner for Embabel and Drivine GGUFs. Inference goes through Fornax4j (`org.fornax4j:fornax-llama:0.3.15`, class `org.liberationdata.fornax.llama.LlamaModel`). Training stays in [embabel-slm](https://github.com/jmjava/embabel-slm) and [drivine-slm](https://github.com/jmjava/drivine-slm). Graphify, when installed, is the code graph. [slm-setup](https://github.com/jmjava/slm-setup) remains the Ollama MCP bridge.

`jmjava/slm-kiln` is the previous runner. It still imports `org.liberationdata.kiln`. This project calls Fornax instead.

Java sources are in `com.jmjava.slm.inference`. The entry point is `com.jmjava.slm.inference.FornaxCli`. Fornax, llama.cpp, and HTTP adapters are in `com.jmjava.slm.inference.engine`. The Gradle project name, and the name written on reports, is `slm-fornax`.

## Requirements

- Java 22 or newer (Fornax's FFM API)
- A local GGUF registered with `./gradlew run --args='models import --id ID --gguf PATH'` (weights are not committed)
- Optional: `graphify` on `PATH`, or the Python client (`pip install -r python/requirements.txt`, package `graphifyy` 0.9.129). `llama-cli` on `PATH` is also optional.

Linux x86_64 Vulkan natives are on the `run` classpath only (`org.fornax4j:fornax-natives-linux-x86_64-vulkan:0.3.15`). Tests do not download that jar.

## Commands

```bash
./gradlew run --args='doctor'
./gradlew run --args='models list'
./gradlew run --args='models import --id embabel-trained --gguf /path/to/model.gguf'
./gradlew run --args='benchmark run --matrix configs/experiments/research.yaml --out results/latest'
./gradlew run --args='hardware discover'
./gradlew run --args='cache inspect'
```

`configs/experiments/research.yaml` is the A–L matrix. Cells whose GGUF is missing are skipped and the reason is written into the report. Speculation cells are skipped on Fornax because fornax-llama 0.3.15 has no speculative-decoding API. Cache-hit counters stay unavailable. See [docs/discovery.md](docs/discovery.md).

Graphify defaults to the `graphify` executable. `--graphify-client python` calls `python/graphify_client.py` instead. That client uses the `graphify` library: public `extract` / `build_from_json` / `to_json` for the index, and `graphify.serve._query_graph_text` for the query. Both index build and index update re-extract the code corpus. The CLI incremental updater is not used on that path. `doctor` reports the installed `graphifyy` version and still succeeds when the package is absent.

Held-out prompts are not copied here. Score a checkout with `--tasks /path/to/embabel-slm/benchmark/specs`.

## Tests

```bash
./gradlew test
```

The scripted backend is for tests. Pass `--allow-scripted` or the run is refused. Those rows are marked synthetic.
