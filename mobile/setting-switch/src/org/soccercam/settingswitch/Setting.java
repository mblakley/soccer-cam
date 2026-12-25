package org.soccercam.settingswitch;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** What is changed on an occasion, and the only values that are ever sent. Everything else in the block is sent back as read. */
enum Setting {
    /** For a day outdoors. */
    SHARPENING("Sharpening", "Image") {
        @Override
        void fill(Map<String, Map<String, Object>> choices) {
            choices.put("145", Map.of("sharpen", 145));
            choices.put("128", Map.of("sharpen", 128));
        }
    },
    /** For a game. With "Anti-Smearing" the camera keeps the shutter short, so that a moving ball smears less. */
    PROFILE("Profile", "Isp") {
        @Override
        void fill(Map<String, Map<String, Object>> choices) {
            choices.put("A", Map.of("exposure", "Auto", "nr3d", 1));
            choices.put("B", Map.of("exposure", "Anti-Smearing", "nr3d", 1));
            choices.put("C", Map.of("exposure", "Auto", "nr3d", 0));
            choices.put("D", Map.of("exposure", "Anti-Smearing", "nr3d", 0));
        }
    };

    final String title;
    final String block;
    /** The first choice: what the camera normally has. */
    final String normal;
    private final Map<String, Map<String, Object>> choices = new LinkedHashMap<>();

    Setting(String title, String block) {
        this.title = title;
        this.block = block;
        fill(choices);
        normal = choices.keySet().iterator().next();
    }

    abstract void fill(Map<String, Map<String, Object>> to);

    boolean known(String value) {
        return choices.containsKey(value);
    }

    String names() {
        return String.join(", ", choices.keySet());
    }

    boolean owns(String key) {
        return choices.get(normal).containsKey(key);
    }

    /** The choice that the camera is on, or its values as they are when it is none of them. */
    String of(Object now) throws IOException {
        List<String> values = new ArrayList<>();
        for (String key : new java.util.TreeSet<>(choices.get(normal).keySet())) {
            Object value = ((Map<?, ?>) now).get(key);
            if (value == null) {
                throw new IOException("The camera's answer has no " + key);
            }
            values.add(String.valueOf(value));
        }
        for (Map.Entry<String, Map<String, Object>> choice : choices.entrySet()) {
            if (choice.getValue().entrySet().stream().allMatch(e -> String.valueOf(((Map<?, ?>) now).get(e.getKey())).equals(String.valueOf(e.getValue())))) {
                return choice.getKey();
            }
        }
        return String.join(" ", values);
    }

    String about(String value) {
        Map<String, Object> choice = choices.get(value);
        return this == SHARPENING || choice == null ? value
                : value + ": " + choice.get("exposure") + ", noise reduction " + (choice.get("nr3d").equals(1) ? "on" : "off");
    }

    /** The same block with only this setting changed. */
    Map<String, Object> with(Object old, String value) {
        Map<String, Object> out = new LinkedHashMap<>();
        ((Map<?, ?>) old).forEach((k, v) -> out.put((String) k, v));
        out.putAll(choices.get(value));
        return out;
    }
}
