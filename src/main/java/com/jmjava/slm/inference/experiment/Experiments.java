package com.jmjava.slm.inference.experiment;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;
import com.jmjava.slm.inference.Quantity;
import com.jmjava.slm.inference.catalog.ModelRegistry;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;
import com.jmjava.slm.inference.context.Contexts;
import com.jmjava.slm.inference.context.Contexts.Bundle;
import com.jmjava.slm.inference.context.Contexts.Mode;
import com.jmjava.slm.inference.context.Contexts.Provider;
import com.jmjava.slm.inference.engine.Inference;
import com.jmjava.slm.inference.engine.Inference.CachePolicy;
import com.jmjava.slm.inference.engine.Inference.Engine;
import com.jmjava.slm.inference.engine.Inference.Generation;
import com.jmjava.slm.inference.engine.Inference.Sampling;
import com.jmjava.slm.inference.engine.Inference.Speculation;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

public final class Experiments {
    private Experiments() {
    }

    public record Cell(
            String id,
            String model,
            Mode retrieval,
            CachePolicy cache,
            Speculation speculation
    ) {
    }

    public record Matrix(
            String dataset,
            long seed,
            int repetitions,
            int maxTokens,
            List<Integer> contextBudgets,
            List<Integer> concurrency,
            List<String> backends,
            List<Cell> cells
    ) {
        public static Matrix load(Path path) throws IOException {
            ObjectMapper mapper = path.toString().endsWith(".json")
                    ? new ObjectMapper()
                    : new ObjectMapper(new YAMLFactory());
            JsonNode root = mapper.readTree(Files.readString(path));
            List<Cell> cells = new ArrayList<>();
            for (JsonNode node : root.withArray("experiments")) {
                cells.add(new Cell(
                        node.path("id").asText(),
                        node.path("model").asText(),
                        Mode.parse(scalar(node, "retrieval")),
                        CachePolicy.parse(scalar(node, "cache")),
                        Speculation.parse(scalar(node, "speculation"))
                ));
            }
            return new Matrix(
                    root.path("dataset").asText("unspecified"),
                    root.path("seed").asLong(1),
                    root.path("repetitions").asInt(1),
                    root.path("max_tokens").asInt(256),
                    ints(root, "context_budgets"),
                    ints(root, "concurrency"),
                    strings(root, "backends"),
                    List.copyOf(cells)
            );
        }

        public List<Planned> expand() {
            List<Planned> planned = new ArrayList<>();
            for (String backend : backends) {
                for (Cell cell : cells) {
                    for (int budget : contextBudgets) {
                        for (int parallel : concurrency) {
                            for (int rep = 1; rep <= repetitions; rep++) {
                                planned.add(new Planned(cell, backend, budget, parallel, rep));
                            }
                        }
                    }
                }
            }
            List<Planned> shuffled = new ArrayList<>(planned);
            Collections.shuffle(shuffled, new Random(seed));
            return List.copyOf(shuffled);
        }

        private static String scalar(JsonNode node, String field) {
            JsonNode value = node.get(field);
            if (value == null || value.isNull()) {
                throw new IllegalArgumentException("matrix cell missing " + field);
            }
            // YAML 1.1 treats on/off as booleans.
            if (value.isBoolean()) {
                return value.asBoolean() ? "on" : "off";
            }
            return value.asText();
        }

        private static List<Integer> ints(JsonNode root, String field) {
            List<Integer> values = new ArrayList<>();
            root.withArray(field).forEach(node -> values.add(node.asInt()));
            return values.isEmpty() ? List.of(2048) : List.copyOf(values);
        }

        private static List<String> strings(JsonNode root, String field) {
            List<String> values = new ArrayList<>();
            root.withArray(field).forEach(node -> values.add(node.asText()));
            return List.copyOf(values);
        }
    }

    public record Planned(Cell cell, String backend, int contextBudget, int concurrency, int repetition) {
    }

    public interface EngineFactory {
        Engine create(String backend);
    }

    public interface ProviderFactory {
        Provider create(Mode mode);
    }

    public static final class Runner {
        private final EngineFactory engines;
        private final ProviderFactory providers;
        private final boolean allowDownload;

        public Runner(EngineFactory engines, ProviderFactory providers, boolean allowDownload) {
            this.engines = engines;
            this.providers = providers;
            this.allowDownload = allowDownload;
        }

        public List<Map<String, Object>> run(
                Matrix matrix,
                ModelRegistry registry,
                Path repository,
                String taskId,
                String question,
                Map<String, Object> hardware
        ) {
            List<Map<String, Object>> trials = new ArrayList<>();
            for (Planned planned : matrix.expand()) {
                trials.add(runOne(matrix, planned, registry, repository, taskId, question, hardware));
            }
            return trials;
        }

        private Map<String, Object> runOne(
                Matrix matrix,
                Planned planned,
                ModelRegistry registry,
                Path repository,
                String taskId,
                String question,
                Map<String, Object> hardware
        ) {
            Map<String, Object> row = base(matrix, planned, taskId, hardware);
            ModelRecord model = registry.find(planned.cell().model()).orElse(null);
            if (model == null) {
                return skip(row, "model id is not in the registry");
            }
            row.put("model_version", model.version());
            row.put("model_checksum", model.checksum());
            row.put("training_dataset", model.trainingDataset());
            if (model.contextWindow() != null && planned.contextBudget() > model.contextWindow()) {
                return skip(row, "context budget " + planned.contextBudget()
                        + " exceeds registry context_window " + model.contextWindow());
            }
            if (!"scripted".equals(planned.backend()) && !model.artifactFilePresent() && !allowDownload) {
                String ref = model.fornaxRef() == null ? "" : " catalogue ref " + model.fornaxRef() + " was not downloaded";
                return skip(row, "local GGUF is not on disk;" + ref);
            }
            if (planned.cell().speculation() == Speculation.ON && planned.cell().retrieval() != null) {
                // capability check happens after the engine exists
            }
            Engine engine;
            try {
                engine = engines.create(planned.backend());
            } catch (RuntimeException e) {
                return skip(row, "backend could not be created: " + e.getMessage());
            }
            try (engine) {
                if (planned.cell().speculation() == Speculation.ON && !engine.capabilities().speculation()) {
                    return skip(row, "speculation is not supported by backend " + planned.backend()
                            + ": " + String.join("; ", engine.capabilities().unsupported()));
                }
                if (planned.concurrency() > 1 && !engine.capabilities().concurrentSlots()) {
                    return skip(row, "concurrency " + planned.concurrency() + " requested; backend does not run concurrent slots");
                }
                if (planned.concurrency() > engine.capabilities().maxSlots()) {
                    return skip(row, "concurrency " + planned.concurrency() + " exceeds backend max slots "
                            + engine.capabilities().maxSlots());
                }
                Provider provider;
                try {
                    provider = providers.create(planned.cell().retrieval());
                } catch (RuntimeException e) {
                    return skip(row, "retrieval " + planned.cell().retrieval() + " is unavailable: " + e.getMessage());
                }
                Bundle bundle;
                try {
                    bundle = provider.retrieve(repository, question, planned.contextBudget());
                } catch (RuntimeException e) {
                    return skip(row, "retrieval failed: " + e.getMessage());
                }
                int context = model.contextWindow() == null
                        ? Math.max(planned.contextBudget(), 512)
                        : model.contextWindow();
                if (model.contextWindow() == null) {
                    row.put("context_size_note", "registry has no context_window; loaded " + context);
                }
                long loadMs;
                try {
                    loadMs = engine.load(model, context, Math.max(1, planned.concurrency()));
                } catch (RuntimeException e) {
                    return fail(row, "model load failed: " + e.getMessage());
                }
                row.put("model_load_ms", Quantity.measured(loadMs, "ms").toMap());
                String resetNote = "";
                if (planned.cell().cache() == CachePolicy.COLD) {
                    resetNote = engine.resetCache();
                }
                row.put("cache_reset", resetNote);
                Inference.Prompt prompt = new Inference.Prompt(
                        "You are a coding assistant. Return only the requested code.",
                        "Domain instructions stay in this section so a prefix cache could reuse them.",
                        "Repository identity is stable across tasks.",
                        bundle.text(),
                        question
                );
                Sampling sampling = Sampling.deterministic(matrix.maxTokens(), (int) (matrix.seed() % Integer.MAX_VALUE));
                if (planned.cell().cache() == CachePolicy.WARM) {
                    try {
                        long warmStarted = System.nanoTime();
                        engine.generate(prompt, sampling, planned.cell().cache(), planned.cell().speculation());
                        row.put("warmup_ms", Quantity.measured((System.nanoTime() - warmStarted) / 1_000_000L, "ms",
                                "repeated identical prompt; not evidence of a cache hit").toMap());
                    } catch (RuntimeException e) {
                        return fail(row, "warm-up call failed: " + e.getMessage());
                    }
                } else {
                    row.put("warmup_ms", Quantity.unavailable("cache policy is " + planned.cell().cache()).toMap());
                }
                try {
                    Batch batch = generateConcurrent(engine, prompt, sampling, planned);
                    fillGeneration(row, batch.generation(), bundle);
                    row.put("request_latency_ms", batch.latencies());
                    if (batch.latencies().size() >= 20) {
                        row.put("latency_p50_ms", Quantity.measured(percentile(batch.latencies(), 50), "ms").toMap());
                        row.put("latency_p95_ms", Quantity.measured(percentile(batch.latencies(), 95), "ms").toMap());
                        row.put("latency_p99_ms", Quantity.measured(percentile(batch.latencies(), 99), "ms").toMap());
                    } else {
                        String note = "sample size " + batch.latencies().size() + " is below 20";
                        row.put("latency_p50_ms", Quantity.unavailable(note).toMap());
                        row.put("latency_p95_ms", Quantity.unavailable(note).toMap());
                        row.put("latency_p99_ms", Quantity.unavailable(note).toMap());
                    }
                    row.put("status", "RAN");
                    return row;
                } catch (RuntimeException e) {
                    return fail(row, e.getMessage());
                }
            }
        }

        private record Batch(Generation generation, List<Long> latencies) {
        }

        private record Timed(Generation generation, long latencyMs) {
        }

        private static Batch generateConcurrent(
                Engine engine,
                Inference.Prompt prompt,
                Sampling sampling,
                Planned planned
        ) {
            if (planned.concurrency() <= 1) {
                Timed timed = time(engine, prompt, sampling, planned);
                return new Batch(timed.generation(), List.of(timed.latencyMs()));
            }
            ExecutorService pool = Executors.newFixedThreadPool(planned.concurrency());
            try {
                List<Future<Timed>> futures = new ArrayList<>();
                for (int i = 0; i < planned.concurrency(); i++) {
                    futures.add(pool.submit(() -> time(engine, prompt, sampling, planned)));
                }
                Generation first = null;
                List<Long> latencies = new ArrayList<>();
                for (Future<Timed> future : futures) {
                    Timed timed = future.get();
                    latencies.add(timed.latencyMs());
                    if (first == null) {
                        first = timed.generation();
                    }
                }
                return new Batch(first, List.copyOf(latencies));
            } catch (ExecutionException e) {
                Throwable cause = e.getCause() == null ? e : e.getCause();
                throw new IllegalStateException(cause.getMessage(), cause);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(e);
            } finally {
                pool.shutdownNow();
            }
        }

        private static Timed time(Engine engine, Inference.Prompt prompt, Sampling sampling, Planned planned) {
            long started = System.nanoTime();
            Generation generation = engine.generate(prompt, sampling, planned.cell().cache(), planned.cell().speculation());
            return new Timed(generation, (System.nanoTime() - started) / 1_000_000L);
        }

        private static double percentile(List<Long> samples, int pct) {
            List<Long> sorted = new ArrayList<>(samples);
            Collections.sort(sorted);
            int index = (int) Math.ceil(pct / 100.0 * sorted.size()) - 1;
            index = Math.max(0, Math.min(sorted.size() - 1, index));
            return sorted.get(index);
        }

        private static void fillGeneration(Map<String, Object> row, Generation generation, Bundle bundle) {
            row.put("text", generation.text());
            row.put("synthetic", generation.synthetic());
            row.put("prompt_tokens", generation.promptTokens().toMap());
            row.put("generated_tokens", generation.generatedTokens().toMap());
            row.put("time_to_first_token_ms", generation.timeToFirstTokenMs().toMap());
            row.put("inference_ms", generation.totalDurationMs().toMap());
            row.put("cached_tokens", generation.cachedTokens().toMap());
            row.put("fresh_prompt_tokens", generation.freshPromptTokens().toMap());
            row.put("cache_hit_percent", generation.cacheHitPercent().toMap());
            row.put("kv_cache_bytes", generation.kvCacheBytes().toMap());
            row.put("accepted_draft_tokens", generation.acceptedDraftTokens().toMap());
            row.put("rejected_draft_tokens", generation.rejectedDraftTokens().toMap());
            row.put("acceptance_percent", generation.acceptancePercent().toMap());
            row.put("prompt_tokens_per_second", generation.promptTokensPerSecond().toMap());
            row.put("output_tokens_per_second", generation.outputTokensPerSecond().toMap());
            row.put("notes", generation.notes());
            row.put("original_chars", Quantity.measured(bundle.originalChars(), "chars",
                    "scanned source characters, not tokens").toMap());
            row.put("retrieved_chars", Quantity.measured(bundle.retrievedChars(), "chars",
                    "characters placed in the retrieved section").toMap());
            if (bundle.originalChars() > 0) {
                double reduction = 100.0 * (1.0 - (double) bundle.retrievedChars() / bundle.originalChars());
                row.put("context_reduction_percent", Quantity.derived(reduction, "percent",
                        "from character counts, not from tokenizer counts").toMap());
            } else {
                row.put("context_reduction_percent", Quantity.unavailable("original character count was zero").toMap());
            }
            row.put("retrieval_ms", Quantity.measured(bundle.retrievalMs(), "ms").toMap());
            row.put("index_ms", bundle.indexMs() == null
                    ? Quantity.unavailable("this retrieval mode has no separate index step").toMap()
                    : Quantity.measured(bundle.indexMs(), "ms").toMap());
            row.put("provenance", bundle.provenance());
            row.put("graph_fresh", bundle.graphFresh() == null ? "unavailable" : bundle.graphFresh());
            row.put("context_notes", bundle.notes());
        }

        private static Map<String, Object> base(Matrix matrix, Planned planned, String taskId, Map<String, Object> hardware) {
            Map<String, Object> row = new LinkedHashMap<>();
            row.put("experiment", planned.cell().id());
            row.put("model", planned.cell().model());
            row.put("retrieval", planned.cell().retrieval().name().toLowerCase());
            row.put("cache", planned.cell().cache().name().toLowerCase());
            row.put("speculation", planned.cell().speculation().name().toLowerCase());
            row.put("backend", planned.backend());
            row.put("context_budget_tokens_heuristic", planned.contextBudget());
            row.put("concurrency", planned.concurrency());
            row.put("repetition", planned.repetition());
            row.put("dataset", matrix.dataset());
            row.put("seed", matrix.seed());
            row.put("task_id", taskId);
            row.put("hardware", hardware);
            return row;
        }

        private static Map<String, Object> skip(Map<String, Object> row, String reason) {
            row.put("status", "SKIPPED");
            row.put("reason", reason);
            markAbsent(row);
            return row;
        }

        private static Map<String, Object> fail(Map<String, Object> row, String reason) {
            row.put("status", "FAILED");
            row.put("reason", reason);
            markAbsent(row);
            return row;
        }

        private static void markAbsent(Map<String, Object> row) {
            for (String field : List.of(
                    "prompt_tokens", "generated_tokens", "cached_tokens", "time_to_first_token_ms",
                    "inference_ms", "acceptance_percent")) {
                row.putIfAbsent(field, Quantity.unavailable("trial did not run").toMap());
            }
        }
    }
}
