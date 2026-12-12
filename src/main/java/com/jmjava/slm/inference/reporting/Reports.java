package com.jmjava.slm.inference.reporting;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.jmjava.slm.inference.Versions;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class Reports {
    private Reports() {
    }

    public static Map<String, Object> header(String dataset, Map<String, Object> hardware) {
        Map<String, Object> header = new LinkedHashMap<>();
        header.put("project", Versions.NAME);
        header.put("version", Versions.VERSION);
        header.put("fornax", Versions.FORNAX_GROUP + ":fornax-llama:" + Versions.FORNAX);
        header.put("previous_runner", Versions.PREVIOUS_RUNNER_REPO + "@" + Versions.PREVIOUS_RUNNER_COMMIT);
        header.put("dataset", dataset);
        header.put("java", System.getProperty("java.version"));
        header.put("hardware", hardware);
        return header;
    }

    public static void writeAll(Path directory, Map<String, Object> document) throws IOException {
        Files.createDirectories(directory);
        ObjectMapper mapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
        mapper.writeValue(directory.resolve("report.json").toFile(), document);
        Files.writeString(directory.resolve("report.csv"), csv(document));
        Files.writeString(directory.resolve("report.md"), markdown(document));
        Files.writeString(directory.resolve("report.html"), html(document));
    }

    @SuppressWarnings("unchecked")
    public static String markdown(Map<String, Object> document) {
        Map<String, Object> header = (Map<String, Object>) document.get("header");
        List<Map<String, Object>> trials = (List<Map<String, Object>>) document.get("trials");
        StringBuilder out = new StringBuilder();
        out.append("# ").append(header.get("project")).append(" benchmark\n\n");
        out.append("- Project: ").append(header.get("project")).append(" ").append(header.get("version")).append('\n');
        out.append("- Fornax: ").append(header.get("fornax")).append('\n');
        out.append("- Dataset: ").append(header.get("dataset")).append('\n');
        out.append("- Java: ").append(header.get("java")).append('\n');
        if (Boolean.TRUE.equals(document.get("synthetic"))) {
            out.append("- Instrumentation: synthetic scripted backend. These rows are not Fornax measurements.\n");
        }
        out.append("\n| Experiment | Model | Backend | Retrieval | Cache | Speculation | Status | Prompt tokens | Cached tokens | TTFT |\n");
        out.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for (Map<String, Object> trial : trials) {
            out.append("| ").append(trial.get("experiment"))
                    .append(" | ").append(trial.get("model"))
                    .append(" | ").append(trial.get("backend"))
                    .append(" | ").append(trial.get("retrieval"))
                    .append(" | ").append(trial.get("cache"))
                    .append(" | ").append(trial.get("speculation"))
                    .append(" | ").append(trial.get("status"))
                    .append(" | ").append(show(trial.get("prompt_tokens")))
                    .append(" | ").append(show(trial.get("cached_tokens")))
                    .append(" | ").append(show(trial.get("time_to_first_token_ms")))
                    .append(" |\n");
        }
        out.append("\n## Skips and failures\n\n");
        boolean any = false;
        for (Map<String, Object> trial : trials) {
            String status = String.valueOf(trial.get("status"));
            if ("RAN".equals(status)) {
                continue;
            }
            any = true;
            out.append("- ").append(trial.get("experiment")).append(" / ").append(trial.get("backend"))
                    .append(" context ").append(trial.get("context_budget_tokens_heuristic"))
                    .append(": ").append(status).append(" — ").append(trial.get("reason")).append('\n');
        }
        if (!any) {
            out.append("None.\n");
        }
        out.append("\nCached-token charts are omitted when every value is unavailable.\n");
        return out.toString();
    }

    @SuppressWarnings("unchecked")
    public static String compare(Map<String, Object> document, String leftId, String rightId) {
        List<Map<String, Object>> trials = (List<Map<String, Object>>) document.get("trials");
        Map<String, Object> left = findRan(trials, leftId);
        Map<String, Object> right = findRan(trials, rightId);
        StringBuilder out = new StringBuilder();
        out.append("# ").append(leftId).append(" compared with ").append(rightId).append("\n\n");
        if (left == null || right == null) {
            out.append("One or both cells did not run, so no comparison numbers are reported.\n");
            if (left == null) {
                out.append("- ").append(leftId).append(": not measured\n");
            }
            if (right == null) {
                out.append("- ").append(rightId).append(": not measured\n");
            }
            return out.toString();
        }
        out.append("| Metric | ").append(leftId).append(" | ").append(rightId).append(" |\n| --- | --- | --- |\n");
        for (String field : List.of("prompt_tokens", "cached_tokens", "inference_ms", "time_to_first_token_ms")) {
            out.append("| ").append(field).append(" | ").append(show(left.get(field))).append(" | ")
                    .append(show(right.get(field))).append(" |\n");
        }
        return out.toString();
    }

    @SuppressWarnings("unchecked")
    public static String csv(Map<String, Object> document) {
        List<Map<String, Object>> trials = (List<Map<String, Object>>) document.get("trials");
        StringBuilder out = new StringBuilder();
        out.append("experiment,model,backend,retrieval,cache,speculation,status,context_budget,concurrency,repetition,dataset,prompt_tokens,prompt_tokens_availability,cached_tokens,cached_tokens_availability,reason\n");
        for (Map<String, Object> trial : trials) {
            out.append(csv(trial.get("experiment"))).append(',')
                    .append(csv(trial.get("model"))).append(',')
                    .append(csv(trial.get("backend"))).append(',')
                    .append(csv(trial.get("retrieval"))).append(',')
                    .append(csv(trial.get("cache"))).append(',')
                    .append(csv(trial.get("speculation"))).append(',')
                    .append(csv(trial.get("status"))).append(',')
                    .append(csv(trial.get("context_budget_tokens_heuristic"))).append(',')
                    .append(csv(trial.get("concurrency"))).append(',')
                    .append(csv(trial.get("repetition"))).append(',')
                    .append(csv(trial.get("dataset"))).append(',')
                    .append(csv(valueOf(trial.get("prompt_tokens")))).append(',')
                    .append(csv(availabilityOf(trial.get("prompt_tokens")))).append(',')
                    .append(csv(valueOf(trial.get("cached_tokens")))).append(',')
                    .append(csv(availabilityOf(trial.get("cached_tokens")))).append(',')
                    .append(csv(trial.get("reason"))).append('\n');
        }
        return out.toString();
    }

    @SuppressWarnings("unchecked")
    public static String html(Map<String, Object> document) {
        StringBuilder out = new StringBuilder();
        out.append("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>")
                .append(escape(Versions.NAME))
                .append("</title></head><body><h1>")
                .append(escape(Versions.NAME))
                .append("</h1><pre>")
                .append(escape(markdown(document)))
                .append("</pre>");
        List<Map<String, Object>> trials = (List<Map<String, Object>>) document.get("trials");
        String chart = barChart("Inference duration (ms)", trials, "inference_ms");
        if (chart == null) {
            out.append("<p>Inference duration chart is unavailable because no measured durations were recorded.</p>");
        } else {
            out.append(chart);
        }
        if (barChart("Cached tokens", trials, "cached_tokens") == null) {
            out.append("<p>Cached-token chart is unavailable. Unavailable is not plotted as zero.</p>");
        }
        out.append("</body></html>\n");
        return out.toString();
    }

    @SuppressWarnings("unchecked")
    private static String barChart(String title, List<Map<String, Object>> trials, String field) {
        List<String> labels = new ArrayList<>();
        List<Double> values = new ArrayList<>();
        for (Map<String, Object> trial : trials) {
            if (!"RAN".equals(trial.get("status"))) {
                continue;
            }
            Object metric = trial.get(field);
            if (!(metric instanceof Map<?, ?> map)) {
                return null;
            }
            if (!"MEASURED".equals(String.valueOf(map.get("availability"))) && !"DERIVED".equals(String.valueOf(map.get("availability")))) {
                return null;
            }
            labels.add(String.valueOf(trial.get("experiment")));
            values.add(((Number) map.get("value")).doubleValue());
        }
        if (values.isEmpty()) {
            return null;
        }
        double max = values.stream().mapToDouble(Double::doubleValue).max().orElse(1);
        if (max <= 0) {
            max = 1;
        }
        StringBuilder svg = new StringBuilder();
        svg.append("<h2>").append(escape(title)).append("</h2><svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"")
                .append(40 + values.size() * 28).append("\">");
        for (int i = 0; i < values.size(); i++) {
            int y = 20 + i * 28;
            int width = (int) (400 * values.get(i) / max);
            svg.append("<text x=\"0\" y=\"").append(y + 12).append("\" font-size=\"12\">")
                    .append(escape(labels.get(i))).append("</text>");
            svg.append("<rect x=\"160\" y=\"").append(y).append("\" width=\"").append(width)
                    .append("\" height=\"16\" fill=\"#3b6ea5\"/>");
        }
        svg.append("</svg>");
        return svg.toString();
    }

    private static Map<String, Object> findRan(List<Map<String, Object>> trials, String id) {
        for (Map<String, Object> trial : trials) {
            if (id.equals(trial.get("experiment")) && "RAN".equals(trial.get("status"))) {
                return trial;
            }
        }
        return null;
    }

    @SuppressWarnings("unchecked")
    private static String show(Object metric) {
        if (!(metric instanceof Map<?, ?> map)) {
            return "unavailable";
        }
        String availability = String.valueOf(map.get("availability"));
        if ("UNAVAILABLE".equals(availability) || map.get("value") == null) {
            return "unavailable";
        }
        return map.get("value") + ("DERIVED".equals(availability) ? " derived" : "");
    }

    @SuppressWarnings("unchecked")
    private static Object valueOf(Object metric) {
        if (metric instanceof Map<?, ?> map && map.get("value") != null && !"UNAVAILABLE".equals(map.get("availability"))) {
            return map.get("value");
        }
        return "";
    }

    private static Object availabilityOf(Object metric) {
        if (metric instanceof Map<?, ?> map) {
            return map.get("availability");
        }
        return "UNAVAILABLE";
    }

    private static String csv(Object value) {
        String text = value == null ? "" : String.valueOf(value);
        if (text.contains(",") || text.contains("\"") || text.contains("\n")) {
            return "\"" + text.replace("\"", "\"\"") + "\"";
        }
        return text;
    }

    private static String escape(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
