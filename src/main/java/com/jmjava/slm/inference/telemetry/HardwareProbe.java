package com.jmjava.slm.inference.telemetry;

import com.jmjava.slm.inference.Quantity;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Reads local hardware. Missing sensors stay unavailable. Nothing is filled in from the machine spec. */
public final class HardwareProbe {
    private HardwareProbe() {
    }

    public static Map<String, Object> capture() {
        Map<String, Object> snapshot = new LinkedHashMap<>();
        snapshot.put("os", System.getProperty("os.name") + " " + System.getProperty("os.version"));
        snapshot.put("arch", System.getProperty("os.arch"));
        snapshot.put("java", System.getProperty("java.version"));
        snapshot.put("available_processors", Quantity.measured(Runtime.getRuntime().availableProcessors(), "cores").toMap());
        snapshot.put("memory_total_kib", readMemTotal());
        snapshot.put("cpu_model", readCpuModel());
        snapshot.put("gpu", readGpu());
        snapshot.put("power", readPower());
        snapshot.put("gpu_memory", Quantity.unavailable("no live GPU memory counter was read").toMap());
        snapshot.put("temperature", Quantity.unavailable("no thermal sensor was read").toMap());
        return snapshot;
    }

    private static Map<String, Object> readMemTotal() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/meminfo"))) {
                if (line.startsWith("MemTotal:")) {
                    String[] parts = line.trim().split("\\s+");
                    return Quantity.measured(Long.parseLong(parts[1]), "KiB", "/proc/meminfo MemTotal").toMap();
                }
            }
        } catch (IOException | RuntimeException ignored) {
            // fall through
        }
        return Quantity.unavailable("/proc/meminfo MemTotal was not readable").toMap();
    }

    private static Object readCpuModel() {
        try {
            for (String line : Files.readAllLines(Path.of("/proc/cpuinfo"))) {
                if (line.toLowerCase(Locale.ROOT).startsWith("model name")) {
                    int colon = line.indexOf(':');
                    return colon < 0 ? line.trim() : line.substring(colon + 1).trim();
                }
            }
        } catch (IOException ignored) {
            // fall through
        }
        return "unavailable";
    }

    private static Object readGpu() {
        Path pci = Path.of("/proc/bus/pci/devices");
        Path drm = Path.of("/sys/class/drm");
        if (!Files.isDirectory(drm) && !Files.isRegularFile(pci)) {
            return Quantity.unavailable("no /sys/class/drm or PCI device list was readable").toMap();
        }
        try {
            if (Files.isDirectory(drm)) {
                List<Path> cards = Files.list(drm).filter(path -> path.getFileName().toString().startsWith("card")).toList();
                return Quantity.measured(cards.size(), "drm-cards", "/sys/class/drm card entries").toMap();
            }
        } catch (IOException e) {
            return Quantity.unavailable("listing /sys/class/drm failed").toMap();
        }
        return Quantity.unavailable("GPU model string was not read").toMap();
    }

    private static Map<String, Object> readPower() {
        Path rapl = Path.of("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj");
        if (!Files.isRegularFile(rapl)) {
            return Quantity.unavailable("no RAPL energy_uj file was present").toMap();
        }
        try {
            long microjoules = Long.parseLong(Files.readString(rapl).trim());
            return Quantity.measured(microjoules, "uJ", "point sample, not energy per task").toMap();
        } catch (IOException | RuntimeException e) {
            return Quantity.unavailable("RAPL energy_uj was not readable").toMap();
        }
    }
}
