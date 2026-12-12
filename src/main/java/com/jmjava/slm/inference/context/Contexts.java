package com.jmjava.slm.inference.context;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jmjava.slm.inference.Versions;
import com.jmjava.slm.inference.engine.ExternalEngines.CommandResult;
import com.jmjava.slm.inference.engine.ExternalEngines.CommandRunner;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class Contexts {
    private static final Set<String> EXTENSIONS = Set.of(
            "java", "kt", "kts", "xml", "gradle", "yml", "yaml", "md", "properties", "sql"
    );
    private static final Pattern PATH_TOKEN = Pattern.compile("(?:[\\w./-]+)\\.(?:java|kt|kts|xml|gradle|yml|yaml|properties|sql)");

    private Contexts() {
    }

    public enum Mode {
        FULL,
        LEXICAL,
        EMBEDDING,
        GRAPHIFY,
        HYBRID,
        MINIMAL;

        public static Mode parse(String raw) {
            return Mode.valueOf(raw.trim().toUpperCase().replace('-', '_'));
        }
    }

    public record Bundle(
            String text,
            List<String> provenance,
            long retrievalMs,
            Long indexMs,
            long originalChars,
            long retrievedChars,
            List<String> notes,
            Boolean graphFresh
    ) {
    }

    public interface Provider {
        Mode mode();

        Bundle retrieve(Path root, String question, int tokenBudgetHeuristic);
    }

    public static int heuristicCharBudget(int tokenBudget) {
        return Math.max(1, tokenBudget) * 4;
    }

    public static final class FullProvider implements Provider {
        @Override
        public Mode mode() {
            return Mode.FULL;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            long started = System.nanoTime();
            List<Path> files = sourceFiles(root);
            long original = 0;
            StringBuilder text = new StringBuilder();
            List<String> provenance = new ArrayList<>();
            int budget = heuristicCharBudget(tokenBudgetHeuristic);
            for (Path file : files) {
                String body = readLimited(file);
                original += body.length();
                if (text.length() >= budget) {
                    continue;
                }
                String chunk = body.substring(0, Math.min(body.length(), budget - text.length()));
                text.append("\n\n# ").append(root.relativize(file)).append("\n").append(chunk);
                provenance.add(root.relativize(file).toString());
            }
            long ms = (System.nanoTime() - started) / 1_000_000L;
            return new Bundle(text.toString().trim(), provenance, ms, null, original, text.length(),
                    List.of("character budget is tokenBudget * 4; it is not a tokenizer count",
                            "included files were read from disk; the graph is not consulted"),
                    null);
        }
    }

    public static final class LexicalProvider implements Provider {
        @Override
        public Mode mode() {
            return Mode.LEXICAL;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            long started = System.nanoTime();
            List<String> terms = terms(question);
            List<Path> files = sourceFiles(root);
            record Hit(Path file, int score, String body) {
            }
            List<Hit> hits = new ArrayList<>();
            long original = 0;
            for (Path file : files) {
                String body = readLimited(file);
                original += body.length();
                int score = score(body, terms);
                if (score > 0) {
                    hits.add(new Hit(file, score, body));
                }
            }
            hits.sort(Comparator.comparingInt(Hit::score).reversed());
            StringBuilder text = new StringBuilder();
            List<String> provenance = new ArrayList<>();
            int budget = heuristicCharBudget(tokenBudgetHeuristic);
            for (Hit hit : hits) {
                if (text.length() >= budget) {
                    break;
                }
                String chunk = hit.body().substring(0, Math.min(hit.body().length(), budget - text.length()));
                text.append("\n\n# ").append(root.relativize(hit.file())).append("\n").append(chunk);
                provenance.add(root.relativize(hit.file()).toString());
            }
            long ms = (System.nanoTime() - started) / 1_000_000L;
            return new Bundle(text.toString().trim(), provenance, ms, null, original, text.length(),
                    List.of("lexical overlap on source text; not an embedding index",
                            "Spring, Embabel, and Drivine names match only when those words occur in the file"),
                    null);
        }
    }

    public static final class MinimalProvider implements Provider {
        @Override
        public Mode mode() {
            return Mode.MINIMAL;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            long started = System.nanoTime();
            long original = 0;
            for (Path file : sourceFiles(root)) {
                original += readLimited(file).length();
            }
            long ms = (System.nanoTime() - started) / 1_000_000L;
            return new Bundle("", List.of(), ms, null, original, 0,
                    List.of("no repository text was attached",
                            "originalChars is the scanned source size in characters, not tokens"),
                    null);
        }
    }

    public static final class EmbeddingProvider implements Provider {
        @Override
        public Mode mode() {
            return Mode.EMBEDDING;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            throw new UnsupportedOperationException(
                    "no embedding index is configured; this lab does not invent one beside Graphify and lexical search"
            );
        }
    }

    public static final class GraphifyProvider implements Provider {
        private final CommandRunner commands;
        private final String binary;
        private final boolean update;

        public GraphifyProvider(CommandRunner commands, String binary, boolean update) {
            this.commands = commands;
            this.binary = binary;
            this.update = update;
        }

        @Override
        public Mode mode() {
            return Mode.GRAPHIFY;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            long indexStarted = System.nanoTime();
            List<String> command = update
                    ? List.of(binary, "update", root.toString(), "--code-only")
                    : List.of(binary, "extract", root.toString(), "--code-only");
            CommandResult indexed;
            try {
                indexed = commands.run(command, 600);
            } catch (IOException | InterruptedException e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                throw new IllegalStateException("graphify is not runnable (" + binary + ")", e);
            }
            if (indexed.exitCode() != 0) {
                throw new IllegalStateException("graphify exit " + indexed.exitCode() + ": " + tail(indexed.stderr()));
            }
            long indexMs = (System.nanoTime() - indexStarted) / 1_000_000L;
            long queryStarted = System.nanoTime();
            int depth = 2;
            CommandResult query;
            try {
                query = commands.run(List.of(
                        binary, "query", question,
                        "--budget", Integer.toString(tokenBudgetHeuristic),
                        "--depth", Integer.toString(depth)
                ), 120);
            } catch (IOException | InterruptedException e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                throw new IllegalStateException(e);
            }
            long queryMs = (System.nanoTime() - queryStarted) / 1_000_000L;
            Resolved resolved = resolveCitations(root, query.stdout() + "\n" + query.stderr(), tokenBudgetHeuristic);
            Boolean fresh = freshness(root);
            List<String> notes = new ArrayList<>();
            notes.add("graphify code extraction is local tree-sitter (--code-only); documents are not sent to a cloud model");
            notes.add("cited paths that are not files on disk were dropped");
            notes.add("Graphify is not treated as the current source; file bytes were read after the query");
            notes.add("query budget " + tokenBudgetHeuristic + " and depth " + depth + " were passed to the CLI");
            if (query.exitCode() != 0) {
                notes.add("graphify query exit " + query.exitCode() + "; retrieved only paths that still resolved");
            }
            return new Bundle(resolved.text(), resolved.provenance(), queryMs, indexMs,
                    resolved.originalChars(), resolved.text().length(), notes, fresh);
        }
    }

    /**
     * Graphify through its Python library ({@code graphifyy}), not the {@code graphify} executable.
     * Indexing calls the public extract/build API. Query calls {@code graphify.serve._query_graph_text},
     * the function the CLI uses. A missing package is a failed command, not an empty retrieval.
     */
    public static final class GraphifyPythonProvider implements Provider {
        private final CommandRunner commands;
        private final String python;
        private final Path script;
        private final boolean update;

        public GraphifyPythonProvider(CommandRunner commands, String python, Path script, boolean update) {
            this.commands = commands;
            this.python = python;
            this.script = script;
            this.update = update;
        }

        @Override
        public Mode mode() {
            return Mode.GRAPHIFY;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            long indexStarted = System.nanoTime();
            String indexCommand = update ? "reindex" : "index";
            CommandResult indexed = run(List.of(python, script.toString(), indexCommand, "--root", root.toString()), 600);
            if (indexed.exitCode() != 0) {
                throw new IllegalStateException("graphify python client exit " + indexed.exitCode() + ": " + tail(indexed.stderr()));
            }
            long indexMs = (System.nanoTime() - indexStarted) / 1_000_000L;
            long queryStarted = System.nanoTime();
            int depth = 2;
            CommandResult query = run(List.of(
                    python, script.toString(), "query",
                    "--root", root.toString(),
                    "--question", question,
                    "--budget", Integer.toString(tokenBudgetHeuristic),
                    "--depth", Integer.toString(depth)
            ), 120);
            long queryMs = (System.nanoTime() - queryStarted) / 1_000_000L;
            JsonNode payload = query.exitCode() == 0 ? clientPayload(query.stdout()) : null;
            String queryText = payload == null ? "" : payload.path("query_text").asText("");
            StringBuilder citations = new StringBuilder(queryText);
            if (payload != null) {
                for (JsonNode file : payload.withArray("source_files")) {
                    citations.append('\n').append(file.asText());
                }
            }
            Resolved resolved = resolveCitations(root, citations.toString(), tokenBudgetHeuristic);
            Boolean fresh = freshness(root);
            List<String> notes = new ArrayList<>();
            notes.add("graphify python client " + Versions.GRAPHIFY_PYTHON
                    + " (Graphify-Labs/graphify @" + Versions.GRAPHIFY_COMMIT + ")");
            notes.add("index uses graphify.extract, build_from_json, and to_json; no LLM backend is selected");
            notes.add("query uses graphify.serve._query_graph_text, the CLI query function");
            notes.add("reindex is a full code extract; the CLI incremental updater is not called");
            notes.add("cited paths that are not files on disk were dropped");
            notes.add("query budget " + tokenBudgetHeuristic + " and depth " + depth + " were passed to the client");
            if (query.exitCode() != 0) {
                notes.add("graphify python query exit " + query.exitCode() + "; retrieved only paths that still resolved");
            } else if (payload != null && !payload.path("matched").asBoolean(true)) {
                notes.add("graphify python query reported no match");
            }
            return new Bundle(resolved.text(), resolved.provenance(), queryMs, indexMs,
                    resolved.originalChars(), resolved.text().length(), notes, fresh);
        }

        private CommandResult run(List<String> command, long timeoutSeconds) {
            try {
                return commands.run(command, timeoutSeconds);
            } catch (IOException | InterruptedException e) {
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
                throw new IllegalStateException("graphify python client is not runnable (" + python + ")", e);
            }
        }
    }

    public static JsonNode clientPayload(String stdout) {
        String json = "";
        for (String line : stdout.split("\\R")) {
            if (line.startsWith("{")) {
                json = line;
            }
        }
        if (json.isEmpty()) {
            throw new IllegalStateException("graphify python client returned no JSON object");
        }
        try {
            return new ObjectMapper().readTree(json);
        } catch (IOException e) {
            throw new IllegalStateException("graphify python client returned unreadable JSON", e);
        }
    }

    public static final class HybridProvider implements Provider {
        private final Provider graphify;
        private final LexicalProvider lexical = new LexicalProvider();

        public HybridProvider(Provider graphify) {
            this.graphify = graphify;
        }

        @Override
        public Mode mode() {
            return Mode.HYBRID;
        }

        @Override
        public Bundle retrieve(Path root, String question, int tokenBudgetHeuristic) {
            Bundle graph = graphify.retrieve(root, question, tokenBudgetHeuristic);
            int usedTokens = Math.max(1, graph.text().length() / 4);
            int remaining = Math.max(0, tokenBudgetHeuristic - usedTokens);
            Bundle words = lexical.retrieve(root, question, Math.max(1, remaining));
            LinkedHashSet<String> provenance = new LinkedHashSet<>(graph.provenance());
            StringBuilder text = new StringBuilder(graph.text());
            int budget = heuristicCharBudget(tokenBudgetHeuristic);
            for (String path : words.provenance()) {
                if (provenance.contains(path) || text.length() >= budget) {
                    continue;
                }
                provenance.add(path);
                Path file = root.resolve(path);
                String body = Files.isRegularFile(file) ? readLimited(file) : "";
                String chunk = body.substring(0, Math.min(body.length(), Math.max(0, budget - text.length())));
                text.append("\n\n# ").append(path).append("\n").append(chunk);
            }
            List<String> notes = new ArrayList<>(graph.notes());
            notes.add("hybrid appended lexical paths that Graphify had not already cited");
            return new Bundle(text.toString().trim(), List.copyOf(provenance),
                    graph.retrievalMs() + words.retrievalMs(), graph.indexMs(),
                    Math.max(graph.originalChars(), words.originalChars()), text.length(), notes, graph.graphFresh());
        }
    }

    public record Resolved(String text, List<String> provenance, long originalChars) {
    }

    public static Resolved resolveCitations(Path root, String queryOutput, int tokenBudgetHeuristic) {
        LinkedHashSet<Path> cited = new LinkedHashSet<>();
        Matcher matcher = PATH_TOKEN.matcher(queryOutput);
        while (matcher.find()) {
            Path candidate = root.resolve(matcher.group()).normalize();
            if (candidate.startsWith(root) && Files.isRegularFile(candidate)) {
                cited.add(candidate);
            }
        }
        long original = 0;
        for (Path file : sourceFiles(root)) {
            original += readLimited(file).length();
        }
        StringBuilder text = new StringBuilder();
        List<String> provenance = new ArrayList<>();
        int budget = heuristicCharBudget(tokenBudgetHeuristic);
        for (Path file : cited) {
            if (text.length() >= budget) {
                break;
            }
            String body = readLimited(file);
            String chunk = body.substring(0, Math.min(body.length(), budget - text.length()));
            text.append("\n\n# ").append(root.relativize(file)).append("\n").append(chunk);
            provenance.add(root.relativize(file).toString());
        }
        return new Resolved(text.toString().trim(), provenance, original);
    }

    static Boolean freshness(Path root) {
        Path graph = root.resolve("graphify-out/graph.json");
        if (!Files.isRegularFile(graph)) {
            return null;
        }
        try {
            long graphTime = Files.getLastModifiedTime(graph).toMillis();
            long newest = 0;
            for (Path file : sourceFiles(root)) {
                newest = Math.max(newest, Files.getLastModifiedTime(file).toMillis());
            }
            return newest <= graphTime;
        } catch (IOException e) {
            return null;
        }
    }

    static List<Path> sourceFiles(Path root) {
        List<Path> files = new ArrayList<>();
        if (!Files.isDirectory(root)) {
            return files;
        }
        try {
            Files.walkFileTree(root, new SimpleFileVisitor<>() {
                @Override
                public FileVisitResult preVisitDirectory(Path dir, BasicFileAttributes attrs) {
                    String name = dir.getFileName() == null ? "" : dir.getFileName().toString();
                    if (dir.equals(root)) {
                        return FileVisitResult.CONTINUE;
                    }
                    if (name.startsWith(".") || name.equals("build") || name.equals("models")
                            || name.equals("graphify-out") || name.equals("node_modules")) {
                        return FileVisitResult.SKIP_SUBTREE;
                    }
                    return FileVisitResult.CONTINUE;
                }

                @Override
                public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) {
                    String name = file.getFileName().toString();
                    int dot = name.lastIndexOf('.');
                    if (dot > 0 && EXTENSIONS.contains(name.substring(dot + 1).toLowerCase(Locale.ROOT))) {
                        files.add(file);
                    }
                    return FileVisitResult.CONTINUE;
                }
            });
        } catch (IOException e) {
            throw new IllegalStateException("could not walk " + root, e);
        }
        files.sort(Comparator.comparing(Path::toString));
        return files;
    }

    static String readLimited(Path file) {
        try {
            byte[] bytes = Files.readAllBytes(file);
            int cap = Math.min(bytes.length, 200_000);
            return new String(bytes, 0, cap, StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "";
        }
    }

    static List<String> terms(String question) {
        String[] parts = question.toLowerCase(Locale.ROOT).split("[^a-z0-9_]+");
        List<String> terms = new ArrayList<>();
        for (String part : parts) {
            if (part.length() >= 3) {
                terms.add(part);
            }
        }
        return terms;
    }

    private static int score(String body, List<String> terms) {
        String lower = body.toLowerCase(Locale.ROOT);
        int score = 0;
        for (String term : terms) {
            int from = 0;
            while (from < lower.length()) {
                int at = lower.indexOf(term, from);
                if (at < 0) {
                    break;
                }
                score++;
                from = at + term.length();
            }
        }
        return score;
    }

    private static String tail(String text) {
        if (text == null) {
            return "";
        }
        return text.length() <= 400 ? text : text.substring(text.length() - 400);
    }
}
