package com.jmjava.slm.inference.catalog;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.fasterxml.jackson.dataformat.yaml.YAMLFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;

/**
 * Model metadata. GGUF bytes stay outside git. A {@code slm-kiln} {@code models.json}
 * (id, gguf, context, gpu_layers, source_repo) loads as a catalog and is stored with the
 * same unknown fields left empty rather than invented.
 */
public final class ModelRegistry {
    private final List<ModelRecord> models;
    private String hostClass;
    private String preferredBackend;

    public ModelRegistry(List<ModelRecord> models) {
        this.models = new ArrayList<>(models);
    }

    public static ModelRegistry empty() {
        return new ModelRegistry(List.of());
    }

    public List<ModelRecord> models() {
        return List.copyOf(models);
    }

    public Optional<ModelRecord> find(String id) {
        return models.stream().filter(model -> model.id().equals(id)).findFirst();
    }

    public String hostClass() {
        return hostClass;
    }

    public String preferredBackend() {
        return preferredBackend;
    }

    public void upsert(ModelRecord record) {
        models.removeIf(model -> model.id().equals(record.id()));
        models.add(record);
    }

    public static ModelRegistry load(Path path) throws IOException {
        ObjectMapper mapper = mapperFor(path);
        JsonNode root = mapper.readTree(Files.readString(path));
        ModelRegistry registry = new ModelRegistry(new ArrayList<>());
        registry.hostClass = text(root, "host_class");
        registry.preferredBackend = text(root, "backend");
        JsonNode models = root.get("models");
        if (models != null && models.isArray()) {
            for (JsonNode node : models) {
                registry.models.add(ModelRecord.fromJson(node));
            }
        }
        return registry;
    }

    public void save(Path path) throws IOException {
        ObjectMapper mapper = mapperFor(path);
        ObjectNode root = mapper.createObjectNode();
        if (hostClass != null) {
            root.put("host_class", hostClass);
        }
        if (preferredBackend != null) {
            root.put("backend", preferredBackend);
        }
        ArrayNode array = root.putArray("models");
        for (ModelRecord model : models) {
            array.add(model.toJson(mapper));
        }
        Files.createDirectories(path.getParent() == null ? Path.of(".") : path.getParent());
        mapper.writerWithDefaultPrettyPrinter().writeValue(path.toFile(), root);
    }

    public static String sha256(Path file) throws IOException {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = Files.newInputStream(file);
                 DigestInputStream hashed = new DigestInputStream(in, digest)) {
                hashed.transferTo(java.io.OutputStream.nullOutputStream());
            }
            return HexFormat.of().formatHex(digest.digest());
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static ObjectMapper mapperFor(Path path) {
        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        if (name.endsWith(".yaml") || name.endsWith(".yml")) {
            return new ObjectMapper(new YAMLFactory());
        }
        return new ObjectMapper();
    }

    private static String text(JsonNode node, String field) {
        JsonNode value = node.get(field);
        return value == null || value.isNull() ? null : value.asText();
    }

    public record ModelRecord(
            String id,
            String role,
            String version,
            String sourceRepo,
            String sourceCommit,
            String trainingDataset,
            String evaluationDataset,
            String architecture,
            Long parameterCount,
            Long activeParameterCount,
            String parameterCountNote,
            String quantization,
            String tokenizer,
            String chatTemplate,
            Integer contextWindow,
            String artifact,
            String checksum,
            String fornaxRef,
            List<String> backends,
            String draftModel,
            Integer gpuLayers,
            String provenance,
            String scriptedResponse
    ) {
        public ModelRecord {
            backends = backends == null ? List.of() : List.copyOf(backends);
        }

        public boolean artifactFilePresent() {
            return artifact != null && !artifact.isBlank() && Files.isRegularFile(Path.of(artifact));
        }

        public static ModelRecord fromJson(JsonNode node) {
            String artifact = firstText(node, "artifact", "gguf");
            return new ModelRecord(
                    required(node, "id"),
                    text(node, "role"),
                    text(node, "version"),
                    firstText(node, "source_repo", "sourceRepo"),
                    firstText(node, "source_commit", "sourceCommit"),
                    firstText(node, "training_dataset", "trainingDataset"),
                    firstText(node, "evaluation_dataset", "evaluationDataset"),
                    text(node, "architecture"),
                    longOrNull(node, "parameter_count"),
                    longOrNull(node, "active_parameter_count"),
                    firstText(node, "parameter_count_note", "parameterCountNote"),
                    text(node, "quantization"),
                    text(node, "tokenizer"),
                    firstText(node, "chat_template", "chatTemplate"),
                    intOrNull(node, "context_window", "context"),
                    artifact,
                    text(node, "checksum"),
                    firstText(node, "fornax_ref", "fornaxRef"),
                    strings(node.get("backends")),
                    firstText(node, "draft_model", "draftModel"),
                    intOrNull(node, "gpu_layers", "gpuLayers"),
                    firstText(node, "provenance", "note"),
                    firstText(node, "scripted_response", "scriptedResponse")
            );
        }

        ObjectNode toJson(ObjectMapper mapper) {
            ObjectNode node = mapper.createObjectNode();
            put(node, "id", id);
            put(node, "role", role);
            put(node, "version", version);
            put(node, "source_repo", sourceRepo);
            put(node, "source_commit", sourceCommit);
            put(node, "training_dataset", trainingDataset);
            put(node, "evaluation_dataset", evaluationDataset);
            put(node, "architecture", architecture);
            if (parameterCount != null) {
                node.put("parameter_count", parameterCount);
            }
            if (activeParameterCount != null) {
                node.put("active_parameter_count", activeParameterCount);
            }
            put(node, "parameter_count_note", parameterCountNote);
            put(node, "quantization", quantization);
            put(node, "tokenizer", tokenizer);
            put(node, "chat_template", chatTemplate);
            if (contextWindow != null) {
                node.put("context_window", contextWindow);
            }
            put(node, "artifact", artifact);
            put(node, "checksum", checksum);
            put(node, "fornax_ref", fornaxRef);
            if (!backends.isEmpty()) {
                ArrayNode array = node.putArray("backends");
                backends.forEach(array::add);
            }
            put(node, "draft_model", draftModel);
            if (gpuLayers != null) {
                node.put("gpu_layers", gpuLayers);
            }
            put(node, "provenance", provenance);
            put(node, "scripted_response", scriptedResponse);
            return node;
        }

        public Map<String, Object> summary() {
            Map<String, Object> map = new LinkedHashMap<>();
            map.put("id", id);
            map.put("role", role);
            map.put("artifact", artifact);
            map.put("artifact_present", artifactFilePresent());
            map.put("checksum", checksum);
            map.put("fornax_ref", fornaxRef);
            map.put("context_window", contextWindow);
            map.put("draft_model", draftModel);
            return map;
        }

        private static void put(ObjectNode node, String field, String value) {
            if (value != null && !value.isBlank()) {
                node.put(field, value);
            }
        }

        private static String required(JsonNode node, String field) {
            String value = text(node, field);
            if (value == null || value.isBlank()) {
                throw new IllegalArgumentException("model entry missing " + field);
            }
            return value;
        }

        private static String text(JsonNode node, String field) {
            JsonNode value = node.get(field);
            if (value == null || value.isNull()) {
                return null;
            }
            String text = value.asText();
            return text.isBlank() ? null : text;
        }

        private static String firstText(JsonNode node, String... fields) {
            for (String field : fields) {
                String value = text(node, field);
                if (value != null) {
                    return value;
                }
            }
            return null;
        }

        private static Integer intOrNull(JsonNode node, String... fields) {
            for (String field : fields) {
                JsonNode value = node.get(field);
                if (value != null && value.isNumber()) {
                    return value.asInt();
                }
            }
            return null;
        }

        private static Long longOrNull(JsonNode node, String field) {
            JsonNode value = node.get(field);
            if (value != null && value.isNumber()) {
                return value.asLong();
            }
            return null;
        }

        private static List<String> strings(JsonNode node) {
            if (node == null || !node.isArray()) {
                return List.of();
            }
            List<String> values = new ArrayList<>();
            node.forEach(item -> values.add(item.asText()));
            return List.copyOf(values);
        }
    }
}
