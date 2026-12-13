package com.jmjava.slm.inference.evaluation;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jmjava.slm.inference.Quantity;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Scores model text against an embabel-slm spec ({@code task_id}, {@code prompt}, {@code checks},
 * {@code structure_checks}) or a drivine-slm task ({@code task_spec_version}, {@code checks}).
 * Confirmatory oracles stay in those repositories. This scorer runs regex checks and, when asked,
 * {@code javac} on extracted Java sources.
 */
public final class Evaluation {
    private static final Pattern JAVA_FENCE = Pattern.compile("```(?:java)?\\s*([\\s\\S]*?)```");
    private static final Pattern CLASS_NAME = Pattern.compile("(?:public\\s+)?(?:class|record|interface|enum)\\s+(\\w+)");

    private Evaluation() {
    }

    public record RegexCheck(String pattern, String message) {
    }

    public record TaskCase(
            String taskId,
            String source,
            String prompt,
            boolean compile,
            List<RegexCheck> structureChecks,
            List<String> expectedTexts
    ) {
    }

    public static List<TaskCase> load(Path directory) throws IOException {
        if (directory == null || !Files.isDirectory(directory)) {
            return List.of();
        }
        List<Path> files = new ArrayList<>();
        try (var stream = Files.list(directory)) {
            for (Path path : stream.toList()) {
                if (Files.isRegularFile(path) && path.getFileName().toString().endsWith(".json")) {
                    files.add(path);
                } else if (Files.isDirectory(path) && Files.isRegularFile(path.resolve("candidate.json"))) {
                    files.add(path.resolve("candidate.json"));
                }
            }
        }
        files.sort(java.util.Comparator.comparing(Path::toString));
        List<TaskCase> tasks = new ArrayList<>();
        ObjectMapper mapper = new ObjectMapper();
        for (Path file : files) {
            tasks.add(parse(mapper.readTree(file.toFile())));
        }
        return tasks;
    }

    static TaskCase parse(JsonNode node) {
        String taskId = text(node, "task_id");
        if (taskId == null) {
            throw new IllegalArgumentException("task json missing task_id");
        }
        String source = node.has("task_spec_version") ? "drivine-task" : node.has("spec") ? "slm-test-gen" : "embabel-spec";
        boolean compile = node.path("checks").isObject() && node.path("checks").path("compile").asBoolean(false);
        List<RegexCheck> checks = new ArrayList<>();
        for (JsonNode check : node.withArray("structure_checks")) {
            if ("regex".equals(check.path("kind").asText())) {
                checks.add(new RegexCheck(check.path("pattern").asText(), check.path("message").asText("regex failed")));
            }
        }
        List<String> expected = new ArrayList<>();
        collectExpected(node.get("checks"), expected);
        collectExpected(node.path("spec").get("checks"), expected);
        return new TaskCase(
                taskId,
                source,
                text(node, "prompt") == null ? "" : text(node, "prompt"),
                compile,
                List.copyOf(checks),
                List.copyOf(expected)
        );
    }

    /**
     * True when the texts differ only by formatting. Each line is stripped and blank lines are
     * dropped. A changed token is a different answer.
     */
    public static boolean sameText(String actual, String expected) {
        return formatted(actual).equals(formatted(expected));
    }

    public static Map<String, Object> score(TaskCase task, String modelText) {
        Map<String, Object> row = new LinkedHashMap<>();
        row.put("task_id", task.taskId());
        row.put("task_source", task.source());
        List<String> failures = new ArrayList<>();
        for (RegexCheck check : task.structureChecks()) {
            if (!Pattern.compile(check.pattern()).matcher(modelText == null ? "" : modelText).find()) {
                failures.add(check.message());
            }
        }
        row.put("structure_pass", failures.isEmpty());
        row.put("structure_failures", failures);
        List<String> textFailures = new ArrayList<>();
        for (String expected : task.expectedTexts()) {
            if (!sameText(modelText, expected)) {
                textFailures.add("answer differs by a token");
            }
        }
        row.put("text_pass", textFailures.isEmpty());
        row.put("text_failures", textFailures);
        boolean checksPass = failures.isEmpty() && textFailures.isEmpty();
        if (!task.compile()) {
            row.put("compilation", Quantity.unavailable("task does not request compilation").toMap());
            row.put("passed", checksPass);
            return row;
        }
        Compile compile = compileJava(modelText == null ? "" : modelText);
        row.put("compilation", compile.quantity().toMap());
        row.put("compiler_output", compile.output());
        row.put("passed", checksPass && compile.quantity().availability() == Quantity.Availability.MEASURED
                && compile.quantity().value() == 1.0);
        return row;
    }

    private static void collectExpected(JsonNode checks, List<String> expected) {
        if (checks == null || !checks.isArray()) {
            return;
        }
        for (JsonNode check : checks) {
            if ("file_equals".equals(check.path("type").asText()) && check.hasNonNull("expected_content")) {
                expected.add(check.get("expected_content").asText());
            }
        }
    }

    private static String formatted(String text) {
        String normalized = (text == null ? "" : text).replace("\r\n", "\n").replace("\r", "\n");
        StringBuilder out = new StringBuilder();
        for (String line : normalized.split("\n", -1)) {
            String stripped = line.strip();
            if (stripped.isEmpty()) {
                continue;
            }
            if (!out.isEmpty()) {
                out.append('\n');
            }
            out.append(stripped);
        }
        return out.toString();
    }

    private record Compile(Quantity quantity, String output) {
    }

    static Compile compileJava(String modelText) {
        Matcher matcher = JAVA_FENCE.matcher(modelText);
        String source = matcher.find() ? matcher.group(1) : modelText;
        Matcher named = CLASS_NAME.matcher(source);
        if (!named.find()) {
            return new Compile(Quantity.unavailable("no Java type declaration was found in the model text"), "");
        }
        String className = named.group(1);
        Path dir;
        try {
            dir = Files.createTempDirectory("slm-fornax-javac");
            Files.writeString(dir.resolve(className + ".java"), source, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return new Compile(Quantity.unavailable("could not write sources: " + e.getMessage()), "");
        }
        try {
            Process process = new ProcessBuilder("javac", className + ".java")
                    .directory(dir.toFile())
                    .redirectErrorStream(true)
                    .start();
            boolean finished = process.waitFor(60, TimeUnit.SECONDS);
            String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            if (!finished) {
                process.destroyForcibly();
                return new Compile(Quantity.unavailable("javac exceeded 60s"), output);
            }
            if (process.exitValue() == 0) {
                return new Compile(Quantity.measured(1, "pass", "javac exit 0; no resource-limit cgroup was applied"), output);
            }
            return new Compile(Quantity.measured(0, "pass", "javac exit " + process.exitValue()), output);
        } catch (IOException e) {
            return new Compile(Quantity.unavailable("javac was not runnable"), "");
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return new Compile(Quantity.unavailable("javac was interrupted"), "");
        }
    }

    private static String text(JsonNode node, String field) {
        JsonNode value = node.get(field);
        return value == null || value.isNull() ? null : value.asText();
    }
}
