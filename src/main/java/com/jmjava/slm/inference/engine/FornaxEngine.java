package com.jmjava.slm.inference.engine;

import com.jmjava.slm.inference.Quantity;
import com.jmjava.slm.inference.Versions;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;
import org.liberationdata.fornax.llama.LlamaModel;

import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * In-process Fornax4j {@link LlamaModel} for slm-fornax.
 * {@code slm-kiln} called the same shape as {@code org.liberationdata.kiln.llama.LlamaModel}
 * before the library rename.
 *
 * <p>Fornax 0.3.15 {@code Result} exposes {@code promptTokens} and {@code generatedTokens} only.
 * Each {@code chat} starts from an empty context. There is no draft-model or speculative-decoding
 * parameter on {@code LlamaModel}. Those requests are rejected here rather than ignored.
 */
public final class FornaxEngine implements Inference.Engine {
    private LlamaModel model;
    private ModelRecord loaded;
    private int contextSize;
    private int slots;
    private String location;

    @Override
    public String id() {
        return "fornax";
    }

    @Override
    public Inference.EngineCapabilities capabilities() {
        return new Inference.EngineCapabilities(
                id(),
                false,
                false,
                true,
                256,
                false,
                List.of(
                        "speculative decoding (no LlamaModel parameter in fornax-llama " + Versions.FORNAX + ")",
                        "prompt-cache hit counters (Result has promptTokens and generatedTokens only)",
                        "prefix-cache reset distinct from constructing a new LlamaModel",
                        "separated prefill and decode timers"
                )
        );
    }

    @Override
    public long load(ModelRecord modelRecord, int contextSize, int slots) {
        close();
        this.loaded = modelRecord;
        this.contextSize = contextSize;
        this.slots = Math.max(1, slots);
        int gpuLayers = modelRecord.gpuLayers() == null ? -1 : modelRecord.gpuLayers();
        this.location = resolveLocation(modelRecord);
        long started = System.nanoTime();
        if (this.slots > 1) {
            model = new LlamaModel(location, gpuLayers, contextSize, this.slots);
        } else {
            model = new LlamaModel(location, gpuLayers, contextSize);
        }
        return (System.nanoTime() - started) / 1_000_000L;
    }

    @Override
    public Inference.Generation generate(
            Inference.Prompt prompt,
            Inference.Sampling sampling,
            Inference.CachePolicy cache,
            Inference.Speculation speculation
    ) {
        if (model == null) {
            throw new IllegalStateException("Fornax model is not loaded");
        }
        if (speculation == Inference.Speculation.ON) {
            throw new UnsupportedOperationException(
                    "Fornax " + Versions.FORNAX + " LlamaModel has no speculative-decoding parameter; refusing to run without it"
            );
        }
        List<LlamaModel.Message> messages = messages(prompt);
        LlamaModel.Options options = new LlamaModel.Options(
                sampling.maxTokens(),
                sampling.temperature(),
                sampling.topP(),
                sampling.minP(),
                sampling.seed(),
                sampling.thinking()
        );
        AtomicLong firstTokenAt = new AtomicLong(-1);
        long started = System.nanoTime();
        LlamaModel.Result result = model.chat(messages, options, piece -> {
            if (piece != null && !piece.isEmpty()) {
                firstTokenAt.compareAndSet(-1, System.nanoTime());
            }
        });
        long finished = System.nanoTime();
        long ttft = firstTokenAt.get() < 0 ? finished : firstTokenAt.get();
        Quantity kv = kvEstimate();
        Inference.Generation generation = Inference.withoutCacheOrSpeculation(
                result.text() == null ? "" : result.text(),
                result.promptTokens(),
                result.generatedTokens(),
                (ttft - started) / 1_000_000L,
                (finished - started) / 1_000_000L,
                List.of(
                        "fornax " + Versions.FORNAX + " chat starts from an empty context",
                        "cache policy " + cache + " changes runner repetition only; Fornax has no cache switch",
                        "kv cache figure is LlamaModel.kvCacheBytes header estimate when it succeeds, else unavailable"
                ),
                false
        );
        if (kv.availability() == Quantity.Availability.UNAVAILABLE) {
            return generation;
        }
        return new Inference.Generation(
                generation.text(),
                generation.promptTokens(),
                generation.generatedTokens(),
                generation.timeToFirstTokenMs(),
                generation.totalDurationMs(),
                generation.cachedTokens(),
                generation.freshPromptTokens(),
                generation.cacheHitPercent(),
                kv,
                generation.acceptedDraftTokens(),
                generation.rejectedDraftTokens(),
                generation.acceptancePercent(),
                generation.promptTokensPerSecond(),
                generation.outputTokensPerSecond(),
                generation.notes(),
                false
        );
    }

    @Override
    public String resetCache() {
        if (loaded == null) {
            return "no Fornax model is resident in this process";
        }
        load(loaded, contextSize, slots);
        return "constructed a new LlamaModel for " + location
                + "; Fornax " + Versions.FORNAX + " does not expose a prefix cache to clear";
    }

    @Override
    public void close() {
        if (model != null) {
            model.close();
            model = null;
        }
    }

    static String resolveLocation(ModelRecord model) {
        if (model.artifactFilePresent()) {
            return model.artifact();
        }
        if (model.fornaxRef() != null && !model.fornaxRef().isBlank()) {
            return model.fornaxRef();
        }
        throw new IllegalStateException("model '" + model.id() + "' has no local GGUF and no fornax_ref");
    }

    private static List<LlamaModel.Message> messages(Inference.Prompt prompt) {
        String system = join(prompt.system(), prompt.domain(), prompt.repositoryInfo());
        String user = join(prompt.retrieved(), prompt.request());
        if (system.isBlank()) {
            return List.of(LlamaModel.Message.user(user.isBlank() ? " " : user));
        }
        return List.of(
                LlamaModel.Message.system(system),
                LlamaModel.Message.user(user.isBlank() ? " " : user)
        );
    }

    private static String join(String... parts) {
        StringBuilder builder = new StringBuilder();
        for (String part : parts) {
            if (part == null || part.isBlank()) {
                continue;
            }
            if (!builder.isEmpty()) {
                builder.append("\n\n");
            }
            builder.append(part.trim());
        }
        return builder.toString();
    }

    private Quantity kvEstimate() {
        try {
            long bytes = LlamaModel.kvCacheBytes(location, contextSize * slots);
            return Quantity.derived(
                    bytes,
                    "bytes",
                    "LlamaModel.kvCacheBytes header estimate for F16 keys and values, not a live allocation reading"
            );
        } catch (RuntimeException | UnsatisfiedLinkError e) {
            return Quantity.unavailable("LlamaModel.kvCacheBytes failed: " + e.getClass().getSimpleName());
        }
    }
}
