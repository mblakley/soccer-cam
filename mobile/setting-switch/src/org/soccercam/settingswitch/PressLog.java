package org.soccercam.settingswitch;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.List;

/** The time of every press, on the phone. A press is written down before anything is sent, so it is there even if the phone dies. */
final class PressLog implements Switch.Memory {
    private static final DateTimeFormatter TIME = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss.SSS");
    /** Starts a line that is for the list only: too long for the screen. */
    static final String SETTINGS = "Settings ";
    private final File presses;
    private final File settings;

    PressLog(File folder) {
        presses = new File(folder, "presses.txt");
        settings = new File(folder, "saved-settings.json");
    }

    synchronized void add(String text) throws IOException {
        try (FileOutputStream out = new FileOutputStream(presses, true)) {
            out.write((TIME.format(LocalDateTime.now()) + "  " + text + "\n").getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
    }

    synchronized String all() {
        return text(presses);
    }

    /** The last lines, newest first, without the long ones. */
    String last(int lines) {
        List<String> all = java.util.Arrays.stream(all().split("\n")).filter(l -> !l.contains("  " + SETTINGS + "{"))
                .collect(java.util.stream.Collectors.toList());
        StringBuilder out = new StringBuilder();
        for (int i = all.size() - 1; i >= Math.max(0, all.size() - lines); i--) {
            out.append(all.get(i)).append('\n');
        }
        return out.toString();
    }

    @Override
    public String load() {
        String text = text(settings);
        return text.isEmpty() ? null : text;
    }

    @Override
    public void save(String text) throws IOException {
        File part = new File(settings.getPath() + ".part");
        try (FileOutputStream out = new FileOutputStream(part)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (!part.renameTo(settings)) {
            Files.move(part.toPath(), settings.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static String text(File file) {
        try {
            return new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "";
        }
    }
}
