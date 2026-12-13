package com.jmjava.slm.inference;

import com.jmjava.slm.inference.catalog.ModelRegistry;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;
import com.jmjava.slm.inference.context.Contexts;
import com.jmjava.slm.inference.evaluation.Evaluation;
import com.jmjava.slm.inference.experiment.Experiments;
import com.jmjava.slm.inference.experiment.Experiments.Matrix;
import com.jmjava.slm.inference.engine.ExternalEngines.CommandResult;
import com.jmjava.slm.inference.engine.ExternalEngines.CommandRunner;
import com.jmjava.slm.inference.engine.ExternalEngines.LlamaCppEngine;
import com.jmjava.slm.inference.engine.ExternalEngines.RemoteEngine;
import com.jmjava.slm.inference.engine.FornaxEngine;
import com.jmjava.slm.inference.engine.Inference;
import com.jmjava.slm.inference.reporting.Reports;
import com.jmjava.slm.inference.telemetry.HardwareProbe;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OrchestrationTest {
    @TempDir
    Path temp;

    @Test
    void promptSectionsStayInCacheOrder() {
        Inference.Prompt prompt = new Inference.Prompt("system", "domain", "repo", "retrieved", "request");
        List<String> names = prompt.sections().stream().map(Inference.Section::name).toList();
        assertEquals(List.of("system", "domain", "repository", "retrieved", "request"), names);
    }

    @Test
    void unavailableQuantityRejectsANumber() {
        assertThrows(IllegalArgumentException.class,
                () -> new Quantity(Quantity.Availability.UNAVAILABLE, 0.0, "tokens", "no"));
    }

    @Test
    void fornaxDoesNotClaimSpeculationOrCacheCounters() {
        var capabilities = new FornaxEngine().capabilities();
        assertEquals("fornax", capabilities.backend());
        assertFalse(capabilities.speculation());
        assertFalse(capabilities.reportsCacheCounters());
        assertFalse(capabilities.prefixCacheReset());
    }

    @Test
    void kilnCatalogLoads() throws Exception {
        Path json = temp.resolve("models.json");
        Files.writeString(json, """
                {"host_class":"halo-395","backend":"vulkan","models":[
                  {"id":"embabel-base","source_repo":"jmjava/embabel-slm","gguf":"models/embabel-base.gguf","context":8192,"gpu_layers":-1}
                ]}
                """);
        ModelRegistry registry = ModelRegistry.load(json);
        ModelRecord model = registry.find("embabel-base").orElseThrow();
        assertEquals("jmjava/embabel-slm", model.sourceRepo());
        assertEquals(8192, model.contextWindow());
        assertFalse(model.artifactFilePresent());
    }

    @Test
    void scriptedMatrixSkipsSpeculationAndDoesNotInventCacheHits() throws Exception {
        Path repo = temp.resolve("repo");
        Files.createDirectories(repo.resolve("src"));
        Files.writeString(repo.resolve("src/Greeting.java"), "package demo;\npublic class Greeting { String greeting(){return \"hi\";} }\n");
        Path registryPath = temp.resolve("registry.yaml");
        Files.writeString(registryPath, """
                models:
                  - id: embabel-trained
                    role: trained
                    source_repo: jmjava/embabel-slm
                    context_window: 8192
                    scripted_response: |
                      ```java
                      public class Greeting {
                        public static String hello() { return "hi"; }
                      }
                      ```
                """);
        Path matrixPath = temp.resolve("matrix.yaml");
        Files.writeString(matrixPath, """
                dataset: synthetic-schema
                seed: 7
                repetitions: 1
                max_tokens: 64
                context_budgets: [2048, 65536]
                concurrency: [1]
                backends: [scripted]
                experiments:
                  - {id: B, model: embabel-trained, retrieval: lexical, cache: cold, speculation: off}
                  - {id: G, model: embabel-trained, retrieval: lexical, cache: cold, speculation: on}
                """);
        Path tasks = temp.resolve("tasks");
        Files.createDirectories(tasks);
        Files.writeString(tasks.resolve("T1.json"), """
                {"task_id":"T1","prompt":"Write a greeting class","checks":{"compile":true},"structure_checks":[
                  {"kind":"regex","pattern":"class Greeting","message":"missing type"}
                ]}
                """);
        Matrix matrix = Matrix.load(matrixPath);
        ModelRegistry registry = ModelRegistry.load(registryPath);
        var task = Evaluation.load(tasks).get(0);
        List<Map<String, Object>> trials = new Experiments.Runner(
                backend -> new com.jmjava.slm.inference.engine.ScriptedEngine(),
                mode -> new Contexts.LexicalProvider(),
                false
        ).run(matrix, registry, repo, task.taskId(), task.prompt(), HardwareProbe.capture());

        Map<String, Object> skippedBudget = trials.stream()
                .filter(row -> "B".equals(row.get("experiment")) && Integer.valueOf(65536).equals(row.get("context_budget_tokens_heuristic")))
                .findFirst().orElseThrow();
        assertEquals("SKIPPED", skippedBudget.get("status"));
        assertTrue(String.valueOf(skippedBudget.get("reason")).contains("context_window"));

        Map<String, Object> ran = trials.stream()
                .filter(row -> "B".equals(row.get("experiment")) && "RAN".equals(row.get("status")))
                .findFirst().orElseThrow();
        assertEquals("UNAVAILABLE", metric(ran, "cached_tokens"));
        assertEquals(true, ran.get("synthetic"));
        assertTrue(String.valueOf(ran.get("provenance")).contains("Greeting.java"));
        Map<String, Object> score = Evaluation.score(task, String.valueOf(ran.get("text")));
        assertEquals(true, score.get("passed"));

        Map<String, Object> speculation = trials.stream()
                .filter(row -> "G".equals(row.get("experiment"))
                        && Integer.valueOf(2048).equals(row.get("context_budget_tokens_heuristic")))
                .findFirst().orElseThrow();
        assertEquals("SKIPPED", speculation.get("status"));
        assertTrue(String.valueOf(speculation.get("reason")).contains("speculation"));
        assertEquals("UNAVAILABLE", metric(speculation, "acceptance_percent"));

        Map<String, Object> document = Map.of(
                "header", Reports.header("synthetic-schema", HardwareProbe.capture()),
                "synthetic", true,
                "trials", trials
        );
        String markdown = Reports.markdown(document);
        assertTrue(markdown.contains("slm-fornax"));
        assertTrue(markdown.contains("synthetic-schema"));
        assertTrue(markdown.contains("unavailable"));
        assertTrue(Reports.compare(document, "H", "J").contains("not measured"));
        Path out = temp.resolve("out");
        Reports.writeAll(out, document);
        assertTrue(Files.isRegularFile(out.resolve("report.json")));
        assertTrue(Files.readString(out.resolve("report.html")).contains("Cached-token chart is unavailable"));
    }

    @Test
    void graphifyCitationsMustExistOnDisk() throws Exception {
        Path repo = temp.resolve("repo");
        Files.createDirectories(repo.resolve("src"));
        Files.writeString(repo.resolve("src/Real.java"), "class Real {}\n");
        Contexts.Resolved resolved = Contexts.resolveCitations(repo, "see src/Real.java and src/Missing.java", 2000);
        assertEquals(List.of("src/Real.java"), resolved.provenance());
        assertTrue(resolved.text().contains("class Real"));
    }

    @Test
    void graphifyPythonClientDropsMissingFiles() throws Exception {
        Path repo = temp.resolve("repo");
        Files.createDirectories(repo.resolve("src"));
        Files.writeString(repo.resolve("src/Real.java"), "class Real {}\n");
        List<List<String>> calls = new java.util.ArrayList<>();
        CommandRunner runner = (command, timeoutSeconds) -> {
            calls.add(command);
            if ("query".equals(command.get(2))) {
                return new CommandResult(0, """
                        graphify library log
                        {"action":"query","query_text":"see src/Real.java","source_files":["src/Real.java","src/Missing.java"],"matched":true}
                        """, "");
            }
            return new CommandResult(0, "{\"action\":\"reindex\",\"incremental\":false}\n", "");
        };
        var provider = new Contexts.GraphifyPythonProvider(runner, "python3", Path.of("python/graphify_client.py"), true);
        Contexts.Bundle bundle = provider.retrieve(repo, "where is Real", 2000);
        assertEquals(List.of("src/Real.java"), bundle.provenance());
        assertTrue(bundle.text().contains("class Real"));
        assertEquals(List.of("python3", "python/graphify_client.py", "reindex"), calls.get(0).subList(0, 3));
        assertEquals("query", calls.get(1).get(2));
        assertEquals("2000", calls.get(1).get(calls.get(1).indexOf("--budget") + 1));
        assertTrue(bundle.notes().stream().anyMatch(note -> note.contains(Versions.GRAPHIFY_PYTHON)));
    }

    @Test
    void graphifyPythonClientUsageDoesNotImportTheLibrary() throws Exception {
        Process process = new ProcessBuilder("python3", "python/graphify_client.py")
                .redirectErrorStream(true)
                .start();
        String output = new String(process.getInputStream().readAllBytes());
        assertEquals(2, process.waitFor());
        assertFalse(output.toLowerCase().contains("modulenotfounderror"));
    }

    @Test
    void unknownGraphifyClientIsRefused() {
        int code = FornaxCli.execute(new String[]{
                "index", "build", "--root", temp.toString(), "--graphify-client", "library"
        }, new java.io.PrintStream(java.io.OutputStream.nullOutputStream()),
                new java.io.PrintStream(java.io.OutputStream.nullOutputStream()));
        assertEquals(1, code);
    }

    @Test
    void llamaCppParserDoesNotInventCacheHits() {
        String output = """
                hello
                prompt eval time =   10.00 ms /    4 tokens ( 2.50 ms per token, 400.00 tokens per second)
                eval time =   20.00 ms /    2 runs   ( 10.00 ms per token, 100.00 tokens per second)
                """;
        Inference.Generation generation = LlamaCppEngine.fromOutput(output, 30, List.of());
        assertEquals(Quantity.Availability.MEASURED, generation.promptTokens().availability());
        assertEquals(4.0, generation.promptTokens().value());
        assertEquals(Quantity.Availability.UNAVAILABLE, generation.cachedTokens().availability());
        assertEquals(Quantity.Availability.UNAVAILABLE, generation.acceptancePercent().availability());
    }

    @Test
    void remoteCacheCounterRequiresTheField() throws Exception {
        Inference.Generation missing = RemoteEngine.parse("""
                {"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}
                """, 5);
        assertEquals(Quantity.Availability.UNAVAILABLE, missing.cachedTokens().availability());
        Inference.Generation present = RemoteEngine.parse("""
                {"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}
                """, 5);
        assertEquals(Quantity.Availability.MEASURED, present.cachedTokens().availability());
        assertEquals(4.0, present.cachedTokens().value());
        assertEquals(Quantity.Availability.DERIVED, present.cacheHitPercent().availability());
    }

    @Test
    void cliRefusesScriptedUnlessAsked() throws Exception {
        Path registry = temp.resolve("registry.yaml");
        Files.writeString(registry, "models: [{id: embabel-trained, scripted_response: hi}]\n");
        Path matrix = temp.resolve("matrix.yaml");
        Files.writeString(matrix, """
                dataset: synthetic-schema
                experiments:
                  - {id: B, model: embabel-trained, retrieval: minimal, cache: cold, speculation: off}
                backends: [scripted]
                context_budgets: [128]
                concurrency: [1]
                repetitions: 1
                """);
        int code = FornaxCli.execute(new String[]{
                "benchmark", "run", "--matrix", matrix.toString(), "--registry", registry.toString(),
                "--out", temp.resolve("nope").toString(), "--root", temp.toString()
        }, new java.io.PrintStream(java.io.OutputStream.nullOutputStream()),
                new java.io.PrintStream(java.io.OutputStream.nullOutputStream()));
        assertEquals(1, code);
    }

    @Test
    void importRecordsChecksumWithoutCopyingBytes() throws Exception {
        Path gguf = temp.resolve("tiny.gguf");
        Files.writeString(gguf, "not-a-real-model");
        Path registry = temp.resolve("registry.yaml");
        Files.writeString(registry, "models: []\n");
        int code = FornaxCli.execute(new String[]{
                "models", "import", "--id", "embabel-trained", "--gguf", gguf.toString(),
                "--registry", registry.toString(), "--source-repo", "jmjava/embabel-slm"
        }, new java.io.PrintStream(java.io.OutputStream.nullOutputStream()),
                new java.io.PrintStream(java.io.OutputStream.nullOutputStream()));
        assertEquals(0, code);
        ModelRecord model = ModelRegistry.load(registry).find("embabel-trained").orElseThrow();
        assertEquals(64, model.checksum().length());
        assertEquals(gguf.toString(), model.artifact());
        assertTrue(Files.readString(registry).contains("jmjava/embabel-slm"));
    }

    @Test
    void hardwareProbeDoesNotInventGpuMemory() {
        Object gpuMemory = HardwareProbe.capture().get("gpu_memory");
        assertTrue(gpuMemory instanceof Map<?, ?>);
        assertEquals("UNAVAILABLE", ((Map<?, ?>) gpuMemory).get("availability"));
    }

    @Test
    void llamaHelpWithoutDraftIsNotSpeculation() {
        var engine = new LlamaCppEngine((command, timeout) -> new CommandResult(0, "usage: llama-cli -m model", ""), "llama-cli");
        engine.load(new ModelRecord(
                "base", null, null, null, null, null, null, null, null, null, null, null, null, null,
                1024, "missing.gguf", null, null, List.of(), null, -1, null, null
        ), 1024, 1);
        assertFalse(engine.capabilities().speculation());
    }

    @Test
    void everyExamTaskIsScoredAndFormattingIsNotAFailure() throws Exception {
        String answer = "public class Client {\n    public void run() { return; }\n}\n";
        Path registry = temp.resolve("registry.yaml");
        Files.writeString(registry, """
                models:
                  - id: qwen
                    role: generic
                    context_window: 8192
                    scripted_response: |
                      public class Client {
                          public void run() { return; }
                      }
                """);
        Path matrix = temp.resolve("matrix.yaml");
        Files.writeString(matrix, """
                dataset: sealed-exam
                seed: 1
                repetitions: 1
                max_tokens: 64
                context_budgets: [2048]
                concurrency: [1]
                backends: [scripted]
                experiments:
                  - {id: S, model: qwen, retrieval: minimal, cache: cold, speculation: off}
                """);
        Path tasks = temp.resolve("tasks");
        Files.createDirectories(tasks.resolve("exam-1"));
        Files.createDirectories(tasks.resolve("exam-2"));
        Files.writeString(tasks.resolve("exam-1/candidate.json"), """
                {"task_id":"exam-1","prompt":"Write Client.","spec":{"checks":[
                  {"type":"file_equals","path":"answer.txt","expected_content":"public class Client {\\n    public void run() { return; }\\n}\\n"}
                ]}}
                """);
        Files.writeString(tasks.resolve("exam-2/candidate.json"), """
                {"task_id":"exam-2","prompt":"Write Other.","spec":{"checks":[
                  {"type":"file_equals","path":"answer.txt","expected_content":"public class Other {}\\n"}
                ]}}
                """);
        assertTrue(Evaluation.sameText("\n    public class Client {\n        public void run() { return; }\n    }\n", answer));
        assertFalse(Evaluation.sameText(answer.replace("Client", "ClientBroken"), answer));
        List<Evaluation.TaskCase> loaded = Evaluation.load(tasks);
        assertEquals(List.of("exam-1", "exam-2"), loaded.stream().map(Evaluation.TaskCase::taskId).toList());
        assertEquals("slm-test-gen", loaded.get(0).source());

        Path out = temp.resolve("scores");
        int code = FornaxCli.execute(new String[]{
                "benchmark", "run",
                "--matrix", matrix.toString(),
                "--registry", registry.toString(),
                "--tasks", tasks.toString(),
                "--root", temp.toString(),
                "--out", out.toString(),
                "--allow-scripted"
        }, new java.io.PrintStream(java.io.OutputStream.nullOutputStream()),
                new java.io.PrintStream(java.io.OutputStream.nullOutputStream()));
        assertEquals(0, code);
        var document = new com.fasterxml.jackson.databind.ObjectMapper().readTree(out.resolve("report.json").toFile());
        var trials = document.get("trials");
        assertEquals(2, trials.size());
        assertEquals(true, trials.get(0).path("score").path("passed").asBoolean());
        assertEquals("exam-1", trials.get(0).path("score").path("task_id").asText());
        assertEquals(false, trials.get(1).path("score").path("passed").asBoolean());
        assertEquals("exam-2", trials.get(1).path("task_id").asText());
    }

    private static String metric(Map<String, Object> row, String field) {
        Object value = row.get(field);
        assertTrue(value instanceof Map<?, ?>, field);
        return String.valueOf(((Map<?, ?>) value).get("availability"));
    }
}
