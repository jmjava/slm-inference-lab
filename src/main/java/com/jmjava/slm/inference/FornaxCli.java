package com.jmjava.slm.inference;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.jmjava.slm.inference.catalog.ModelRegistry;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;
import com.jmjava.slm.inference.context.Contexts;
import com.jmjava.slm.inference.evaluation.Evaluation;
import com.jmjava.slm.inference.evaluation.Evaluation.TaskCase;
import com.jmjava.slm.inference.experiment.Experiments;
import com.jmjava.slm.inference.experiment.Experiments.EngineFactory;
import com.jmjava.slm.inference.experiment.Experiments.Matrix;
import com.jmjava.slm.inference.experiment.Experiments.Runner;
import com.jmjava.slm.inference.engine.ExternalEngines.LlamaCppEngine;
import com.jmjava.slm.inference.engine.ExternalEngines.ProcessCommandRunner;
import com.jmjava.slm.inference.engine.ExternalEngines.RemoteEngine;
import com.jmjava.slm.inference.engine.FornaxEngine;
import com.jmjava.slm.inference.engine.Inference;
import com.jmjava.slm.inference.engine.ScriptedEngine;
import com.jmjava.slm.inference.reporting.Reports;
import com.jmjava.slm.inference.telemetry.HardwareProbe;

import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Command line for slm-fornax. Subcommands match the lab operations in the research plan. */
public final class FornaxCli {
    private FornaxCli() {
    }

    public static void main(String[] args) {
        int code = execute(args, System.out, System.err);
        if (code != 0) {
            System.exit(code);
        }
    }

    public static int execute(String[] args, PrintStream out, PrintStream err) {
        try {
            return run(args, out, err);
        } catch (Exception e) {
            err.println(e.getMessage() == null ? e.toString() : e.getMessage());
            return 1;
        }
    }

    private static int run(String[] args, PrintStream out, PrintStream err) throws Exception {
        if (args.length == 0) {
            usage(out);
            return 2;
        }
        Args parsed = Args.parse(args);
        String command = parsed.positionals().isEmpty() ? "" : String.join(" ", parsed.positionals());
        Path registryPath = Path.of(parsed.option("registry", "configs/models/registry.yaml"));
        return switch (command) {
            case "doctor" -> doctor(registryPath, out);
            case "models list" -> modelsList(registryPath, out);
            case "models import" -> modelsImport(parsed, registryPath, out);
            case "index build" -> index(parsed, false, out);
            case "index update" -> index(parsed, true, out);
            case "benchmark run" -> benchmarkRun(parsed, registryPath, out);
            case "benchmark compare" -> benchmarkCompare(parsed, out);
            case "benchmark report" -> benchmarkReport(parsed, out);
            case "hardware discover" -> hardware(out);
            case "cache inspect" -> cacheInspect(out);
            case "cache reset" -> cacheReset(out);
            default -> {
                usage(out);
                yield 2;
            }
        };
    }

    private static int doctor(Path registryPath, PrintStream out) throws IOException {
        out.println("project: " + Versions.NAME + " " + Versions.VERSION);
        out.println("fornax: " + Versions.FORNAX_GROUP + ":fornax-llama:" + Versions.FORNAX);
        out.println("previous runner: " + Versions.PREVIOUS_RUNNER_REPO + "@" + Versions.PREVIOUS_RUNNER_COMMIT);
        int java = Runtime.version().feature();
        out.println("java: " + System.getProperty("java.version") + (java >= 22 ? "" : " (Fornax requires 22+)"));
        try {
            Class.forName("org.liberationdata.fornax.llama.LlamaModel");
            out.println("fornax-llama classes: present");
        } catch (ClassNotFoundException e) {
            out.println("fornax-llama classes: absent");
        }
        out.println("graphify: " + (binaryOnPath("graphify") ? "on PATH" : "absent"));
        out.println("graphify python: " + graphifyPythonStatus());
        out.println("llama-cli: " + (binaryOnPath("llama-cli") ? "on PATH" : "absent"));
        if (Files.isRegularFile(registryPath)) {
            ModelRegistry registry = ModelRegistry.load(registryPath);
            for (ModelRecord model : registry.models()) {
                out.println("model " + model.id() + ": " + (model.artifactFilePresent() ? "file present" : "file absent"));
            }
        } else {
            out.println("registry: absent at " + registryPath);
        }
        return java >= 22 ? 0 : 1;
    }

    private static int modelsList(Path registryPath, PrintStream out) throws IOException {
        ModelRegistry registry = ModelRegistry.load(registryPath);
        for (ModelRecord model : registry.models()) {
            out.println(model.id() + "\t" + (model.role() == null ? "" : model.role())
                    + "\t" + (model.artifactFilePresent() ? "present" : "absent")
                    + "\t" + (model.artifact() == null ? "" : model.artifact()));
        }
        return 0;
    }

    private static int modelsImport(Args parsed, Path registryPath, PrintStream out) throws IOException {
        String id = required(parsed, "id");
        Path gguf = Path.of(required(parsed, "gguf"));
        if (!Files.isRegularFile(gguf)) {
            throw new IllegalArgumentException("GGUF not found: " + gguf);
        }
        ModelRegistry registry = Files.isRegularFile(registryPath) ? ModelRegistry.load(registryPath) : ModelRegistry.empty();
        String checksum = ModelRegistry.sha256(gguf);
        ModelRecord existing = registry.find(id).orElse(null);
        ModelRecord record = new ModelRecord(
                id,
                parsed.option("role", existing == null ? null : existing.role()),
                existing == null ? null : existing.version(),
                parsed.option("source-repo", existing == null ? null : existing.sourceRepo()),
                existing == null ? null : existing.sourceCommit(),
                existing == null ? null : existing.trainingDataset(),
                existing == null ? null : existing.evaluationDataset(),
                existing == null ? null : existing.architecture(),
                existing == null ? null : existing.parameterCount(),
                existing == null ? null : existing.activeParameterCount(),
                existing == null ? null : existing.parameterCountNote(),
                existing == null ? null : existing.quantization(),
                existing == null ? null : existing.tokenizer(),
                existing == null ? null : existing.chatTemplate(),
                existing == null ? null : existing.contextWindow(),
                gguf.toString(),
                checksum,
                existing == null ? null : existing.fornaxRef(),
                existing == null ? List.of("fornax", "llamacpp") : existing.backends(),
                existing == null ? null : existing.draftModel(),
                existing == null ? -1 : existing.gpuLayers(),
                existing == null ? "imported by slm-fornax" : existing.provenance(),
                null
        );
        registry.upsert(record);
        registry.save(registryPath);
        out.println(id + " " + checksum);
        return 0;
    }

    private static int index(Args parsed, boolean update, PrintStream out) {
        Path root = Path.of(parsed.option("root", "."));
        var provider = graphifyProvider(parsed, update);
        Contexts.Bundle bundle = provider.retrieve(root, parsed.option("question", "main types"), 2000);
        out.println("index_ms=" + bundle.indexMs());
        out.println("retrieval_ms=" + bundle.retrievalMs());
        out.println("files=" + bundle.provenance().size());
        out.println("graph_fresh=" + (bundle.graphFresh() == null ? "unavailable" : bundle.graphFresh()));
        return 0;
    }

    private static int benchmarkRun(Args parsed, Path registryPath, PrintStream out) throws IOException {
        Path matrixPath = Path.of(required(parsed, "matrix"));
        Path output = Path.of(parsed.option("out", "results/latest"));
        boolean allowScripted = parsed.has("allow-scripted");
        boolean allowDownload = parsed.has("allow-download");
        Matrix matrix = Matrix.load(matrixPath);
        if (matrix.backends().contains("scripted") && !allowScripted) {
            throw new IllegalArgumentException("scripted backend requires --allow-scripted and is not a Fornax measurement");
        }
        ModelRegistry registry = ModelRegistry.load(registryPath);
        Path repository = Path.of(parsed.option("root", "."));
        String question = parsed.option("prompt", "Write a Java greeting method.");
        String taskId = "prompt";
        List<TaskCase> tasks = Evaluation.load(parsed.has("tasks") ? Path.of(parsed.option("tasks", "")) : null);
        EngineFactory engines = backend -> createEngine(backend, allowScripted, parsed);
        var providers = providerFactory(parsed);
        List<Map<String, Object>> trials = runTasks(
                new Runner(engines, providers, allowDownload),
                matrix,
                registry,
                repository,
                tasks,
                taskId,
                question,
                HardwareProbe.capture()
        );
        boolean synthetic = trials.stream().anyMatch(trial -> Boolean.TRUE.equals(trial.get("synthetic")));
        Map<String, Object> document = new LinkedHashMap<>();
        document.put("header", Reports.header(matrix.dataset(), HardwareProbe.capture()));
        document.put("synthetic", synthetic);
        document.put("trials", trials);
        Reports.writeAll(output, document);
        long ran = trials.stream().filter(trial -> "RAN".equals(trial.get("status"))).count();
        long skipped = trials.stream().filter(trial -> "SKIPPED".equals(trial.get("status"))).count();
        out.println("wrote " + output + " ran=" + ran + " skipped=" + skipped);
        return 0;
    }

    static List<Map<String, Object>> runTasks(
            Runner runner,
            Matrix matrix,
            ModelRegistry registry,
            Path repository,
            List<TaskCase> tasks,
            String taskId,
            String question,
            Map<String, Object> hardware
    ) {
        if (tasks.isEmpty()) {
            return runner.run(matrix, registry, repository, taskId, question, hardware);
        }
        List<Map<String, Object>> trials = new ArrayList<>();
        for (TaskCase task : tasks) {
            for (Map<String, Object> trial : runner.run(matrix, registry, repository, task.taskId(), task.prompt(), hardware)) {
                if ("RAN".equals(trial.get("status"))) {
                    trial.put("score", Evaluation.score(task, String.valueOf(trial.get("text"))));
                } else {
                    trial.put("score", Map.of("task_id", task.taskId(), "passed", false, "reason", "trial did not run"));
                }
                trials.add(trial);
            }
        }
        return trials;
    }

    private static int benchmarkCompare(Args parsed, PrintStream out) throws IOException {
        Map<String, Object> document = readReport(Path.of(required(parsed, "report")));
        String markdown = Reports.compare(document, required(parsed, "left"), required(parsed, "right"));
        if (parsed.has("out")) {
            Files.writeString(Path.of(parsed.option("out", "")), markdown);
        }
        out.print(markdown);
        return 0;
    }

    private static int benchmarkReport(Args parsed, PrintStream out) throws IOException {
        Path input = Path.of(required(parsed, "in"));
        Path output = Path.of(parsed.option("out", input.getParent() == null ? "results/report" : input.getParent().toString()));
        Reports.writeAll(output, readReport(input));
        out.println("wrote " + output);
        return 0;
    }

    private static int hardware(PrintStream out) throws IOException {
        new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(out, HardwareProbe.capture());
        out.println();
        return 0;
    }

    private static int cacheInspect(PrintStream out) {
        Inference.EngineCapabilities capabilities = new FornaxEngine().capabilities();
        out.println("backend: " + capabilities.backend());
        out.println("reports_cache_counters: " + capabilities.reportsCacheCounters());
        out.println("prefix_cache_reset: " + capabilities.prefixCacheReset());
        out.println("speculation: " + capabilities.speculation());
        for (String gap : capabilities.unsupported()) {
            out.println("unsupported: " + gap);
        }
        out.println("cached_tokens: unavailable");
        return 0;
    }

    private static int cacheReset(PrintStream out) {
        out.println("no Fornax model is resident in this process");
        out.println("Fornax " + Versions.FORNAX + " does not expose a prefix cache to clear");
        out.println("a cold benchmark cell constructs a new LlamaModel instead");
        return 0;
    }

    private static Inference.Engine createEngine(String backend, boolean allowScripted, Args parsed) {
        return switch (backend) {
            case "fornax" -> new FornaxEngine();
            case "llamacpp" -> new LlamaCppEngine(new ProcessCommandRunner(), parsed.option("llama-cli", "llama-cli"));
            case "remote" -> new RemoteEngine(required(parsed, "remote"), parsed.option("remote-model", "remote"));
            case "scripted" -> {
                if (!allowScripted) {
                    throw new IllegalArgumentException("scripted backend requires --allow-scripted and is not a Fornax measurement");
                }
                yield new ScriptedEngine();
            }
            default -> throw new IllegalArgumentException("unknown backend " + backend);
        };
    }

    private static Experiments.ProviderFactory providerFactory(Args parsed) {
        return mode -> switch (mode) {
            case FULL -> new Contexts.FullProvider();
            case LEXICAL -> new Contexts.LexicalProvider();
            case EMBEDDING -> new Contexts.EmbeddingProvider();
            case MINIMAL -> new Contexts.MinimalProvider();
            case GRAPHIFY -> graphifyProvider(parsed, false);
            case HYBRID -> new Contexts.HybridProvider(graphifyProvider(parsed, false));
        };
    }

    private static Contexts.Provider graphifyProvider(Args parsed, boolean update) {
        String client = parsed.option("graphify-client", "cli");
        if ("cli".equals(client)) {
            return new Contexts.GraphifyProvider(new ProcessCommandRunner(), parsed.option("graphify", "graphify"), update);
        }
        if ("python".equals(client)) {
            return new Contexts.GraphifyPythonProvider(
                    new ProcessCommandRunner(),
                    parsed.option("python", "python3"),
                    Path.of(parsed.option("graphify-client-script", "python/graphify_client.py")),
                    update);
        }
        throw new IllegalArgumentException("unknown --graphify-client " + client + " (cli or python)");
    }

    private static String graphifyPythonStatus() {
        try {
            var result = new ProcessCommandRunner().run(List.of(
                    "python3", "-c",
                    "import importlib.metadata as m; print(m.version('graphifyy'), end='')"
            ), 20);
            if (result.exitCode() == 0 && !result.stdout().isBlank()) {
                return "graphifyy " + result.stdout().trim();
            }
        } catch (IOException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
        }
        return "absent (" + Versions.GRAPHIFY_PYTHON + ")";
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> readReport(Path path) throws IOException {
        return new ObjectMapper().readValue(path.toFile(), Map.class);
    }

    private static boolean binaryOnPath(String name) {
        String path = System.getenv("PATH");
        if (path == null) {
            return false;
        }
        for (String dir : path.split(":")) {
            if (Files.isExecutable(Path.of(dir).resolve(name))) {
                return true;
            }
        }
        return false;
    }

    private static String required(Args parsed, String name) {
        String value = parsed.option(name, null);
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("missing --" + name);
        }
        return value;
    }

    private static void usage(PrintStream out) {
        out.println("""
                slm-fornax doctor
                slm-fornax models list
                slm-fornax models import --id ID --gguf PATH
                slm-fornax index build --root PATH [--graphify-client python]
                slm-fornax index update --root PATH [--graphify-client python]
                slm-fornax benchmark run --matrix FILE [--tasks DIR] [--out DIR]
                slm-fornax benchmark compare --report FILE --left ID --right ID
                slm-fornax benchmark report --in FILE
                slm-fornax hardware discover
                slm-fornax cache inspect
                slm-fornax cache reset
                """);
    }

    record Args(List<String> positionals, Map<String, String> options) {
        static Args parse(String[] args) {
            List<String> positionals = new ArrayList<>();
            Map<String, String> options = new LinkedHashMap<>();
            for (int i = 0; i < args.length; i++) {
                String arg = args[i];
                if (arg.startsWith("--")) {
                    String body = arg.substring(2);
                    int eq = body.indexOf('=');
                    if (eq >= 0) {
                        options.put(body.substring(0, eq), body.substring(eq + 1));
                    } else if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                        options.put(body, args[++i]);
                    } else {
                        options.put(body, "true");
                    }
                } else {
                    positionals.add(arg);
                }
            }
            return new Args(List.copyOf(positionals), options);
        }

        String option(String name, String fallback) {
            return options.getOrDefault(name, fallback);
        }

        boolean has(String name) {
            return options.containsKey(name);
        }
    }
}
