# slm-fornax

Inference calls Fornax4j (`org.liberationdata.fornax.llama.LlamaModel`). Do not add a Kiln dependency (`org.kiln4j`, `org.liberationdata.kiln`).

Do not commit GGUF files. Do not copy embabel-slm or drivine-slm holdout prompts into this repo.

Do not report a cache hit, a draft-acceptance rate, or a GPU-memory figure unless the engine or sensor returned it. Unavailable stays unavailable.

The scripted backend is a test double. Research runs do not use it.

Graphify output is not the current source. Read the cited file from disk, and drop paths that are not files.
