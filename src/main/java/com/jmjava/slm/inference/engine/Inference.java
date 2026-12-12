package com.jmjava.slm.inference.engine;

import com.jmjava.slm.inference.Quantity;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;

import java.util.ArrayList;
import java.util.List;

public final class Inference {
    private Inference() {
    }

    public enum CachePolicy {
        DISABLED,
        COLD,
        WARM;

        public static CachePolicy parse(String raw) {
            return CachePolicy.valueOf(raw.trim().toUpperCase());
        }
    }

    public enum Speculation {
        OFF,
        ON;

        public static Speculation parse(String raw) {
            return Speculation.valueOf(raw.trim().toUpperCase());
        }
    }

    public record Sampling(int maxTokens, float temperature, float topP, float minP, int seed, boolean thinking) {
        public static Sampling deterministic(int maxTokens, int seed) {
            return new Sampling(maxTokens, 0f, 1f, 0f, seed, false);
        }
    }

    /**
     * Stable prefix first, task-specific text last. Engines that cannot pin a prefix still receive
     * the sections in this order.
     */
    public record Prompt(String system, String domain, String repositoryInfo, String retrieved, String request) {
        public List<Section> sections() {
            return List.of(
                    new Section("system", system),
                    new Section("domain", domain),
                    new Section("repository", repositoryInfo),
                    new Section("retrieved", retrieved),
                    new Section("request", request)
            );
        }

        public String flat() {
            StringBuilder builder = new StringBuilder();
            for (Section section : sections()) {
                if (section.text() == null || section.text().isBlank()) {
                    continue;
                }
                if (!builder.isEmpty()) {
                    builder.append("\n\n");
                }
                builder.append("[").append(section.name()).append("]\n").append(section.text().trim());
            }
            return builder.toString();
        }
    }

    public record Section(String name, String text) {
    }

    public record EngineCapabilities(
            String backend,
            boolean speculation,
            boolean reportsCacheCounters,
            boolean concurrentSlots,
            int maxSlots,
            boolean prefixCacheReset,
            List<String> unsupported
    ) {
    }

    public record Generation(
            String text,
            Quantity promptTokens,
            Quantity generatedTokens,
            Quantity timeToFirstTokenMs,
            Quantity totalDurationMs,
            Quantity cachedTokens,
            Quantity freshPromptTokens,
            Quantity cacheHitPercent,
            Quantity kvCacheBytes,
            Quantity acceptedDraftTokens,
            Quantity rejectedDraftTokens,
            Quantity acceptancePercent,
            Quantity promptTokensPerSecond,
            Quantity outputTokensPerSecond,
            List<String> notes,
            boolean synthetic
    ) {
    }

    public interface Engine extends AutoCloseable {
        String id();

        EngineCapabilities capabilities();

        /** @return load duration in milliseconds */
        long load(ModelRecord model, int contextSize, int slots);

        Generation generate(Prompt prompt, Sampling sampling, CachePolicy cache, Speculation speculation);

        /** What was actually cleared. Throws if this backend cannot reset. */
        String resetCache();

        @Override
        void close();
    }

    public static Generation withoutCacheOrSpeculation(
            String text,
            int promptTokens,
            int generatedTokens,
            long ttftMs,
            long totalMs,
            List<String> notes,
            boolean synthetic
    ) {
        List<String> all = new ArrayList<>(notes);
        all.add("cached prompt tokens are not reported by this backend");
        all.add("speculative-decoding counters are not reported by this backend");
        return new Generation(
                text,
                Quantity.measured(promptTokens, "tokens"),
                Quantity.measured(generatedTokens, "tokens"),
                Quantity.measured(ttftMs, "ms"),
                Quantity.measured(totalMs, "ms"),
                Quantity.unavailable("backend does not report cached prompt tokens"),
                Quantity.unavailable("fresh prompt tokens require a cache counter this backend does not report"),
                Quantity.unavailable("cache hit percentage is not measured"),
                Quantity.unavailable("live KV cache bytes are not reported"),
                Quantity.unavailable("speculation is off or not instrumented"),
                Quantity.unavailable("speculation is off or not instrumented"),
                Quantity.unavailable("speculation is off or not instrumented"),
                derivedRate(promptTokens, ttftMs, "includes only the wait until the first streamed token, not a separated prefill timer"),
                derivedRate(generatedTokens, Math.max(0, totalMs - ttftMs), "derived from generated tokens and time after the first token; not a hardware counter"),
                List.copyOf(all),
                synthetic
        );
    }

    private static Quantity derivedRate(int tokens, long millis, String note) {
        if (millis <= 0) {
            return Quantity.unavailable("duration was zero; rate not derived");
        }
        double perSecond = tokens * 1000.0 / millis;
        return Quantity.derived(perSecond, "tokens/s", note);
    }
}
