# slm-fornax

Compare specialized Embabel and Drivine GGUFs with a larger general model on held-out software tasks. Optimize for task completion, latency, accuracy, memory, and tokens, and record each one only when it was measured.

- Fornax4j owns inference. slm-fornax orchestrates experiments.
- embabel-slm and drivine-slm own training and the held-out task definitions.
- Graphify owns the code graph. Code indexing is `--code-only`.
- slm-setup owns the existing Ollama MCP bridge.

The previous runner is `jmjava/slm-kiln` at `a1042217eb206aff465f55db0419409d8184d114`, which still calls Kiln. slm-fornax calls `org.fornax4j:fornax-llama:0.3.15`.

Speculation, prompt-cache counters, and live GPU memory are reported only when the backend or the host exposes them. Missing weights and unsupported cells are skips with a reason.

Distributed inference across two machines is a later milestone.
