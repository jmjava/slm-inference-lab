package com.jmjava.slm.inference.engine;

import com.jmjava.slm.inference.Quantity;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;

import java.util.List;

/**
 * Test double. Its token counts are fixtures. Reports say {@code synthetic: true} and never
 * invent cache-hit or draft-acceptance numbers.
 */
public final class ScriptedEngine implements Inference.Engine {
    private ModelRecord model;
    private boolean loaded;

    @Override
    public String id() {
        return "scripted";
    }

    @Override
    public Inference.EngineCapabilities capabilities() {
        return new Inference.EngineCapabilities(
                id(),
                false,
                false,
                true,
                8,
                false,
                List.of("speculative decoding", "prompt-cache counters", "GPU memory")
        );
    }

    @Override
    public long load(ModelRecord model, int contextSize, int slots) {
        this.model = model;
        this.loaded = true;
        return 0L;
    }

    @Override
    public Inference.Generation generate(
            Inference.Prompt prompt,
            Inference.Sampling sampling,
            Inference.CachePolicy cache,
            Inference.Speculation speculation
    ) {
        if (!loaded || model == null) {
            throw new IllegalStateException("scripted model is not loaded");
        }
        if (speculation == Inference.Speculation.ON) {
            throw new UnsupportedOperationException("scripted backend cannot speculative-decode");
        }
        String text = model.scriptedResponse() == null ? "" : model.scriptedResponse();
        long started = System.nanoTime();
        long elapsed = Math.max(0L, (System.nanoTime() - started) / 1_000_000L);
        return new Inference.Generation(
                text,
                Quantity.derived(Math.max(1, prompt.flat().length() / 4), "tokens",
                        "scripted fixture: character length / 4, not a tokenizer count"),
                Quantity.derived(Math.max(1, text.length() / 4), "tokens",
                        "scripted fixture: character length / 4, not a tokenizer count"),
                Quantity.unavailable("scripted backend does not stream tokens"),
                Quantity.measured(elapsed, "ms", "wall clock of the scripted double, not model inference"),
                Quantity.unavailable("scripted backend has no prompt cache"),
                Quantity.unavailable("scripted backend has no prompt cache"),
                Quantity.unavailable("cache hit percentage is not measured"),
                Quantity.unavailable("scripted backend has no KV cache"),
                Quantity.unavailable("speculation is not supported"),
                Quantity.unavailable("speculation is not supported"),
                Quantity.unavailable("speculation is not supported"),
                Quantity.unavailable("no separated prefill timer"),
                Quantity.unavailable("no decode timer"),
                List.of("synthetic backend; do not read these rows as Fornax measurements"),
                true
        );
    }

    @Override
    public String resetCache() {
        return "scripted backend has no cache";
    }

    @Override
    public void close() {
        loaded = false;
    }
}
