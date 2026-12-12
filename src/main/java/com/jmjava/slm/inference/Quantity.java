package com.jmjava.slm.inference;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A metric that is either measured, derived from measured inputs, or explicitly unavailable.
 * Unavailable values are never stored as zero.
 */
public record Quantity(Availability availability, Double value, String unit, String note) {
    public enum Availability {
        MEASURED,
        DERIVED,
        UNAVAILABLE
    }

    public Quantity {
        if (availability == null) {
            throw new IllegalArgumentException("availability is required");
        }
        if (availability == Availability.UNAVAILABLE && value != null) {
            throw new IllegalArgumentException("unavailable metrics must not carry a value");
        }
        if (availability != Availability.UNAVAILABLE && value == null) {
            throw new IllegalArgumentException(availability + " metrics require a value");
        }
        unit = unit == null ? "" : unit;
        note = note == null ? "" : note;
    }

    public static Quantity measured(double value, String unit) {
        return measured(value, unit, "");
    }

    public static Quantity measured(double value, String unit, String note) {
        return new Quantity(Availability.MEASURED, value, unit, note);
    }

    public static Quantity derived(double value, String unit, String note) {
        return new Quantity(Availability.DERIVED, value, unit, note);
    }

    public static Quantity unavailable(String note) {
        return new Quantity(Availability.UNAVAILABLE, null, "", note);
    }

    public Map<String, Object> toMap() {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("availability", availability.name());
        map.put("value", value);
        map.put("unit", unit);
        map.put("note", note);
        return map;
    }

    public static Quantity fromMap(Map<String, Object> map) {
        Availability availability = Availability.valueOf(String.valueOf(map.get("availability")));
        Object raw = map.get("value");
        Double value = raw == null ? null : ((Number) raw).doubleValue();
        return new Quantity(availability, value, String.valueOf(map.getOrDefault("unit", "")),
                String.valueOf(map.getOrDefault("note", "")));
    }

    public String display() {
        if (availability == Availability.UNAVAILABLE) {
            return "unavailable" + (note.isBlank() ? "" : " (" + note + ")");
        }
        String number = value == Math.rint(value) ? Long.toString(value.longValue()) : Double.toString(value);
        String suffix = unit.isBlank() ? "" : " " + unit;
        String kind = availability == Availability.DERIVED ? " derived" : "";
        return number + suffix + kind;
    }
}
