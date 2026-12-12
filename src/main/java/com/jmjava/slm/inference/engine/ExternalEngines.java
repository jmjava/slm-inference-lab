package com.jmjava.slm.inference.engine;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.jmjava.slm.inference.Quantity;
import com.jmjava.slm.inference.catalog.ModelRegistry.ModelRecord;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Process and HTTP backends. Unsupported flags are omitted and the gap is recorded. */
public final class ExternalEngines {
    private ExternalEngines() {
    }

    public interface CommandRunner {
        CommandResult run(List<String> command, long timeoutSeconds) throws IOException, InterruptedException;
    }

    public record CommandResult(int exitCode, String stdout, String stderr) {
    }

    public static final class ProcessCommandRunner implements CommandRunner {
        @Override
        public CommandResult run(List<String> command, long timeoutSeconds) throws IOException, InterruptedException {
            Process process = new ProcessBuilder(command).redirectErrorStream(false).start();
            boolean finished = process.waitFor(timeoutSeconds, TimeUnit.SECONDS);
            if (!finished) {
                process.destroyForcibly();
                throw new IOException("timed out after " + timeoutSeconds + "s: " + command.get(0));
            }
            String stdout = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            String stderr = new String(process.getErrorStream().readAllBytes(), StandardCharsets.UTF_8);
            return new CommandResult(process.exitValue(), stdout, stderr);
        }
    }

    public static final class LlamaCppEngine implements Inference.Engine {
        private static final Pattern PROMPT_EVAL = Pattern.compile(
                "prompt eval time =\\s+([0-9.]+) ms /\\s+([0-9]+) tokens");
        private static final Pattern DECODE_EVAL = Pattern.compile(
                "eval time =\\s+([0-9.]+) ms /\\s+([0-9]+) runs");

        private final CommandRunner commands;
        private final String binary;
        private ModelRecord model;
        private int contextSize;
        private String help;
        private boolean binaryPresent;

        public LlamaCppEngine(CommandRunner commands, String binary) {
            this.commands = commands;
            this.binary = binary;
        }

        @Override
        public String id() {
            return "llamacpp";
        }

        @Override
        public Inference.EngineCapabilities capabilities() {
            String text = help == null ? "" : help;
            boolean draft = contains(text, "--model-draft");
            return new Inference.EngineCapabilities(
                    id(),
                    draft,
                    false,
                    false,
                    1,
                    contains(text, "--prompt-cache"),
                    unsupported(text, draft)
            );
        }

        @Override
        public long load(ModelRecord model, int contextSize, int slots) {
            this.model = model;
            this.contextSize = contextSize;
            long started = System.nanoTime();
            try {
                CommandResult result = commands.run(List.of(binary, "--help"), 30);
                help = result.stdout() + "\n" + result.stderr();
                binaryPresent = true;
            } catch (IOException e) {
                binaryPresent = false;
                help = "";
                throw new IllegalStateException("llama.cpp binary not runnable: " + binary, e);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(e);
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
            if (!binaryPresent || model == null || !model.artifactFilePresent()) {
                throw new IllegalStateException("llama.cpp model is not loaded from a local GGUF");
            }
            if (speculation == Inference.Speculation.ON && !capabilities().speculation()) {
                throw new UnsupportedOperationException("this llama.cpp binary's --help has no --model-draft");
            }
            List<String> command = new ArrayList<>();
            command.add(binary);
            command.add("-m");
            command.add(model.artifact());
            command.add("-p");
            command.add(prompt.flat());
            command.add("-n");
            command.add(Integer.toString(sampling.maxTokens()));
            command.add("--temp");
            command.add(Float.toString(sampling.temperature()));
            command.add("--seed");
            command.add(Integer.toString(sampling.seed()));
            command.add("-c");
            command.add(Integer.toString(contextSize));
            List<String> notes = new ArrayList<>();
            if (cache != Inference.CachePolicy.DISABLED && contains(help, "--prompt-cache")) {
                notes.add("passed --prompt-cache because --help lists it; hit counters are parsed only from stdout");
                command.add("--prompt-cache");
                command.add("prompt-cache.bin");
            } else if (cache != Inference.CachePolicy.DISABLED) {
                notes.add("cache policy " + cache + " requested; --prompt-cache is not in --help, so it was not passed");
            }
            if (speculation == Inference.Speculation.ON) {
                command.add("--model-draft");
                command.add(model.draftModel());
                notes.add("passed --model-draft; acceptance counters stay unavailable unless stdout contains a parsed count");
            }
            try {
                long started = System.nanoTime();
                CommandResult result = commands.run(command, 600);
                long totalMs = (System.nanoTime() - started) / 1_000_000L;
                if (result.exitCode() != 0) {
                    throw new IllegalStateException("llama.cpp exit " + result.exitCode() + ": " + tail(result.stderr()));
                }
                return fromOutput(result.stdout() + "\n" + result.stderr(), totalMs, notes);
            } catch (IOException e) {
                throw new IllegalStateException(e);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(e);
            }
        }

        public static Inference.Generation fromOutput(String output, long totalMs, List<String> notes) {
            Matcher prompt = PROMPT_EVAL.matcher(output);
            Matcher decode = DECODE_EVAL.matcher(output);
            Quantity promptMs = Quantity.unavailable("llama.cpp stdout had no 'prompt eval time' line");
            Quantity promptTokens = Quantity.unavailable("llama.cpp stdout had no prompt token count");
            Quantity decodeMs = Quantity.unavailable("llama.cpp stdout had no 'eval time' line");
            Quantity generated = Quantity.unavailable("llama.cpp stdout had no generated token count");
            if (prompt.find()) {
                promptMs = Quantity.measured(Double.parseDouble(prompt.group(1)), "ms", "llama.cpp prompt eval time line");
                promptTokens = Quantity.measured(Integer.parseInt(prompt.group(2)), "tokens", "llama.cpp prompt eval time line");
            }
            if (decode.find()) {
                decodeMs = Quantity.measured(Double.parseDouble(decode.group(1)), "ms", "llama.cpp eval time line");
                generated = Quantity.measured(Integer.parseInt(decode.group(2)), "tokens", "llama.cpp eval time line");
            }
            String text = output;
            return new Inference.Generation(
                    text,
                    promptTokens,
                    generated,
                    promptMs,
                    Quantity.measured(totalMs, "ms", "process wall clock"),
                    Quantity.unavailable("no prompt-cache hit count was parsed from llama.cpp stdout"),
                    Quantity.unavailable("fresh prompt tokens require a parsed cache counter"),
                    Quantity.unavailable("cache hit percentage was not parsed"),
                    Quantity.unavailable("llama.cpp stdout did not include a parsed KV cache byte count"),
                    Quantity.unavailable("draft acceptance was not parsed from stdout"),
                    Quantity.unavailable("draft rejection was not parsed from stdout"),
                    Quantity.unavailable("draft acceptance percentage was not parsed from stdout"),
                    rate(promptTokens, promptMs, "from llama.cpp prompt eval line"),
                    rate(generated, decodeMs, "from llama.cpp eval line"),
                    List.copyOf(notes),
                    false
            );
        }

        @Override
        public String resetCache() {
            try {
                Files.deleteIfExists(Path.of("prompt-cache.bin"));
            } catch (IOException e) {
                return "could not delete prompt-cache.bin: " + e.getMessage();
            }
            return "deleted prompt-cache.bin if it existed; this does not prove llama.cpp held a prefix cache";
        }

        @Override
        public void close() {
            binaryPresent = false;
        }

        private static List<String> unsupported(String help, boolean draft) {
            List<String> gaps = new ArrayList<>();
            if (!draft) {
                gaps.add("--model-draft is not in this binary's --help");
            }
            if (!contains(help, "--prompt-cache")) {
                gaps.add("--prompt-cache is not in this binary's --help");
            }
            gaps.add("parsed cache-hit counters");
            return List.copyOf(gaps);
        }

        private static boolean contains(String help, String flag) {
            return help != null && help.toLowerCase(Locale.ROOT).contains(flag.toLowerCase(Locale.ROOT));
        }

        private static Quantity rate(Quantity tokens, Quantity millis, String note) {
            if (tokens.availability() != Quantity.Availability.MEASURED || millis.availability() != Quantity.Availability.MEASURED) {
                return Quantity.unavailable("rate needs measured tokens and milliseconds");
            }
            if (millis.value() <= 0) {
                return Quantity.unavailable("measured duration was zero");
            }
            return Quantity.derived(tokens.value() * 1000.0 / millis.value(), "tokens/s", note);
        }

        private static String tail(String text) {
            if (text == null) {
                return "";
            }
            return text.length() <= 500 ? text : text.substring(text.length() - 500);
        }
    }

    public static final class RemoteEngine implements Inference.Engine {
        private final HttpClient http;
        private final URI chatCompletions;
        private final String remoteModel;
        private boolean open;

        public RemoteEngine(String baseUrl, String remoteModel) {
            this.http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
            String root = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
            this.chatCompletions = URI.create(root + "/chat/completions");
            this.remoteModel = remoteModel;
        }

        @Override
        public String id() {
            return "remote";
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
                    List.of(
                            "speculative decoding is not requested; the endpoint would ignore unknown fields",
                            "cache counters only when the response includes usage.prompt_tokens_details.cached_tokens"
                    )
            );
        }

        @Override
        public long load(ModelRecord model, int contextSize, int slots) {
            open = true;
            return 0L;
        }

        @Override
        public Inference.Generation generate(
                Inference.Prompt prompt,
                Inference.Sampling sampling,
                Inference.CachePolicy cache,
                Inference.Speculation speculation
        ) {
            if (!open) {
                throw new IllegalStateException("remote engine is not open");
            }
            if (speculation == Inference.Speculation.ON) {
                throw new UnsupportedOperationException(
                        "remote adapter does not send speculative-decoding fields; configure them on the server or skip this cell"
                );
            }
            String body = requestBody(remoteModel, prompt, sampling);
            HttpRequest request = HttpRequest.newBuilder(chatCompletions)
                    .timeout(Duration.ofMinutes(10))
                    .header("content-type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body))
                    .build();
            long started = System.nanoTime();
            try {
                HttpResponse<String> response = http.send(request, HttpResponse.BodyHandlers.ofString());
                long total = (System.nanoTime() - started) / 1_000_000L;
                if (response.statusCode() / 100 != 2) {
                    throw new IllegalStateException("remote HTTP " + response.statusCode());
                }
                return parse(response.body(), total);
            } catch (IOException e) {
                throw new IllegalStateException(e);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException(e);
            }
        }

        static String requestBody(String model, Inference.Prompt prompt, Inference.Sampling sampling) {
            return "{\"model\":" + jsonString(model)
                    + ",\"temperature\":" + sampling.temperature()
                    + ",\"max_tokens\":" + sampling.maxTokens()
                    + ",\"seed\":" + sampling.seed()
                    + ",\"messages\":[{\"role\":\"system\",\"content\":" + jsonString(joinSystem(prompt))
                    + "},{\"role\":\"user\",\"content\":" + jsonString(joinUser(prompt)) + "}]}";
        }

        public static Inference.Generation parse(String json, long totalMs) throws IOException {
            JsonNode root = new ObjectMapper().readTree(json);
            String text = root.path("choices").path(0).path("message").path("content").asText("");
            JsonNode usage = root.path("usage");
            Quantity promptTokens = number(usage, "prompt_tokens", "usage.prompt_tokens");
            Quantity generated = number(usage, "completion_tokens", "usage.completion_tokens");
            JsonNode cached = usage.path("prompt_tokens_details").path("cached_tokens");
            Quantity cachedTokens = cached.isNumber()
                    ? Quantity.measured(cached.asDouble(), "tokens", "usage.prompt_tokens_details.cached_tokens")
                    : Quantity.unavailable("response has no usage.prompt_tokens_details.cached_tokens");
            Quantity fresh = Quantity.unavailable("fresh prompt tokens are not a separate field");
            if (promptTokens.availability() == Quantity.Availability.MEASURED && cached.isNumber()) {
                fresh = Quantity.derived(
                        promptTokens.value() - cached.asDouble(),
                        "tokens",
                        "prompt_tokens minus cached_tokens"
                );
            }
            Quantity hit = Quantity.unavailable("cache hit percentage was not a response field");
            if (promptTokens.availability() == Quantity.Availability.MEASURED && cached.isNumber() && promptTokens.value() > 0) {
                hit = Quantity.derived(100.0 * cached.asDouble() / promptTokens.value(), "percent",
                        "cached_tokens / prompt_tokens");
            }
            return new Inference.Generation(
                    text,
                    promptTokens,
                    generated,
                    Quantity.unavailable("non-streaming remote call has no time to first token"),
                    Quantity.measured(totalMs, "ms", "HTTP round trip"),
                    cachedTokens,
                    fresh,
                    hit,
                    Quantity.unavailable("remote endpoint did not report KV cache bytes"),
                    Quantity.unavailable("remote adapter does not request speculative decoding"),
                    Quantity.unavailable("remote adapter does not request speculative decoding"),
                    Quantity.unavailable("remote adapter does not request speculative decoding"),
                    Quantity.unavailable("remote response did not split prefill time"),
                    Quantity.unavailable("remote response did not split decode time"),
                    List.of("cache policy is not sent; only counters present in the JSON are recorded"),
                    false
            );
        }

        @Override
        public String resetCache() {
            return "remote adapter has no local KV cache to reset; the server was not called";
        }

        @Override
        public void close() {
            open = false;
        }

        private static Quantity number(JsonNode node, String field, String label) {
            JsonNode value = node.get(field);
            if (value != null && value.isNumber()) {
                return Quantity.measured(value.asDouble(), "tokens", label);
            }
            return Quantity.unavailable("response has no " + label);
        }

        private static String joinSystem(Inference.Prompt prompt) {
            return Optional.of(String.join("\n\n", nonempty(prompt.system()), nonempty(prompt.domain()), nonempty(prompt.repositoryInfo())))
                    .map(String::trim).orElse("");
        }

        private static String joinUser(Inference.Prompt prompt) {
            return (nonempty(prompt.retrieved()) + "\n\n" + nonempty(prompt.request())).trim();
        }

        private static String nonempty(String value) {
            return value == null ? "" : value;
        }

        static String jsonString(String value) {
            StringBuilder builder = new StringBuilder("\"");
            for (int i = 0; i < value.length(); i++) {
                char c = value.charAt(i);
                switch (c) {
                    case '\\' -> builder.append("\\\\");
                    case '"' -> builder.append("\\\"");
                    case '\n' -> builder.append("\\n");
                    case '\r' -> builder.append("\\r");
                    case '\t' -> builder.append("\\t");
                    default -> builder.append(c);
                }
            }
            return builder.append('"').toString();
        }
    }
}
