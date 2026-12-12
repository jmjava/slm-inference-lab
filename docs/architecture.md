# Architecture

slm-fornax is one Java process. It loads a model registry, builds a prompt in a fixed section order, calls one inference backend, and writes a report.

```text
matrix yaml + registry + task json
        |  retrieval (full, lexical, graphify, hybrid, minimal)
        v
   prompt sections: system, domain, repository, retrieved, request
        |
        +-- fornax    org.liberationdata.fornax.llama.LlamaModel
        +-- llamacpp  llama-cli subprocess, flags only if --help lists them
        +-- remote    OpenAI-compatible HTTP, counters only if the JSON has them
        +-- scripted  tests only, with --allow-scripted
        v
   report.json / report.csv / report.md / report.html
```

`jmjava/slm-kiln` is the previous runner. Its `KilnModelRunner` constructed `LlamaModel(path, gpuLayers, context)` and called `chat`. slm-fornax uses that call shape against `org.liberationdata.fornax` and the Maven coordinates `org.fornax4j:fornax-llama:0.3.15`.

The scripted backend exists so orchestration tests run without a GPU or a GGUF. Its rows are marked `synthetic: true`. A research matrix that names `scripted` is refused unless `--allow-scripted` is passed.

Benchmark runs do not download catalogue weights unless `--allow-download` is set. A missing local GGUF is a skip.

Distributed execution across two Ryzen AI Max+ 395 machines is not implemented. Two machines do not become one memory pool, and a second machine is not assumed to double single-request speed.
