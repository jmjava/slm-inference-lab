# Fornax gaps

These are missing from `org.liberationdata.fornax.llama.LlamaModel` in fornax-llama 0.3.15. slm-fornax does not reimplement them.

1. Report cached prompt tokens and freshly processed prompt tokens on `Result`, from the engine, not from a second identical call.
2. A prefix-cache reset that does not require constructing a new `LlamaModel`.
3. A draft-model or other speculative-decoding parameter, plus accepted and rejected draft counts.
4. Separated prefill and decode durations.
5. A live KV-cache allocation reading. `kvCacheBytes` is a header estimate.

Until those exist, speculation cells are skipped, and cache-hit fields stay unavailable.
