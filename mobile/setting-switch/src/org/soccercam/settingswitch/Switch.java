package org.soccercam.settingswitch;

import java.io.IOException;
import java.time.Duration;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeSet;

/**
 * One press: sharpening to 145 (normal) or 128 (changed), and nothing else. It says "done" only after reading the value back from
 * the camera and finding every other setting unchanged.
 */
final class Switch {
    static final int NORMAL = 145;
    static final int CHANGED = 128;

    enum Verdict { READ, DONE, NOT_DONE, NOT_KNOWN }

    /** What the camera said last. value is 0 while it is not known. */
    static final class Result {
        final Verdict verdict;
        final int value;
        final String text;
        /** Something besides the sharpening is different. */
        final boolean other;
        /** For the evaluation: when the change was sent and answered, and the camera's clock. */
        final String times;
        final boolean mayAskAgain;

        Result(Verdict verdict, int value, String text, boolean other, String times, boolean mayAskAgain) {
            this.verdict = verdict;
            this.value = value;
            this.text = text;
            this.other = other;
            this.times = times;
            this.mayAskAgain = mayAskAgain;
        }
    }

    /** Keeps text on the phone. */
    interface Memory {
        String load();

        void save(String text) throws IOException;
    }

    private static final DateTimeFormatter CLOCK = DateTimeFormatter.ofPattern("HH:mm:ss.SSS");

    private final Camera camera;
    /** How long to look for the result of a change that got no answer. */
    private final long lookMs;
    /** A change without an answer may still be on its way for a moment. */
    private final long settleMs;
    private final Memory memory;
    /** The day's first reading at 145. "Normal" must bring back exactly these settings. */
    private Map<String, Object> saved;
    private String savedDay = "";
    private int pending;
    private String pendingTimes = "";

    Switch(Camera camera, Memory memory, long lookMs, long settleMs) {
        this.camera = camera;
        this.memory = memory;
        this.lookMs = lookMs;
        this.settleMs = settleMs;
    }

    @SuppressWarnings("unchecked")
    private void keep(Map<String, Object> now, int value) throws IOException {
        if (saved == null) {
            String text = memory.load();
            if (text != null) {
                try {
                    Map<String, Object> old = (Map<String, Object>) Json.read(text);
                    savedDay = (String) old.remove("day");
                    saved = old;
                } catch (IOException | ClassCastException e) {
                    savedDay = "";
                }
            }
        }
        String today = java.time.LocalDate.now().toString();
        if (value == NORMAL && !today.equals(savedDay)) {
            Map<String, Object> text = new LinkedHashMap<>(now);
            text.put("day", today);
            memory.save(Json.write(text));
            saved = now;
            savedDay = today;
        }
    }

    /** Only reads. Also settles a press whose result was not known. */
    synchronized Result look() {
        try {
            Map<String, Object> now = camera.read();
            int value = sharpen(now);
            keep(now, value);
            String times = times("");
            if (pending != 0) {
                boolean worked = value == pending;
                times = pendingTimes + ", " + times;
                pending = 0;
                return new Result(worked ? Verdict.DONE : Verdict.NOT_DONE, value,
                        worked ? "The last press did work." : "The last press did not work. Press again.", false, times, false);
            }
            return new Result(Verdict.READ, value, known(value) ? recording(now)
                    : "This is neither " + NORMAL + " nor " + CHANGED + ". No test today.", false, times, false);
        } catch (IOException e) {
            return pending == 0 ? new Result(Verdict.NOT_DONE, 0, reason(e) + " Nothing was changed.", false, "", false) : unknown(e);
        } finally {
            camera.logout();
        }
    }

    synchronized Result press(int wanted) {
        if (wanted != NORMAL && wanted != CHANGED) {
            throw new IllegalArgumentException("Only " + NORMAL + " or " + CHANGED);
        }
        try {
            return change(wanted);
        } finally {
            camera.logout();
        }
    }

    private Result change(int wanted) {
        Map<String, Object> before;
        int old;
        try {
            before = camera.read();
            old = sharpen(before);
            keep(before, old);
        } catch (IOException e) {
            // An earlier press may still be open: then this one has not made it any clearer.
            return pending == 0 ? new Result(Verdict.NOT_DONE, 0, reason(e) + " Nothing was changed.", false, "", false) : unknown(e);
        }
        pending = 0;
        if (!known(old) && (wanted == CHANGED || saved == null)) {
            return new Result(Verdict.NOT_DONE, old, "Sharpening is " + old + ", neither " + NORMAL + " nor " + CHANGED
                    + ". Nothing was changed. No test today.", false, times(""), false);
        }
        Map<String, Object> target = new LinkedHashMap<>(before);
        target.put("Image", withSharpen((wanted == NORMAL && saved != null ? saved : before).get("Image"), wanted));
        if (differences(target, before, 0, 0).isEmpty()) {
            return finish(wanted, before, "It was already " + wanted + ".", times(""));
        }
        String sent = "sent " + CLOCK.format(LocalDateTime.now());
        String said = "";
        boolean answered = true;
        try {
            camera.setImage(target.get("Image"));
            sent += ", answered " + CLOCK.format(LocalDateTime.now());
        } catch (Camera.Refused e) {
            said = e.getMessage() + " ";
            sent += ", refused";
        } catch (IOException e) {
            answered = false;
            sent += ", no answer";
            pause(settleMs);
        }
        long until = System.nanoTime() + lookMs * 1_000_000;
        boolean repaired = false;
        while (true) {
            try {
                Map<String, Object> now = camera.read();
                int value = sharpen(now);
                if (value != wanted && !answered) {
                    answered = true;
                    pause(settleMs);
                    continue;
                }
                List<String> other = differences(target, now, wanted, value);
                if (!repaired && value == wanted && !other.isEmpty() && other.stream().allMatch(o -> o.startsWith("Image."))) {
                    // The camera moved another picture setting along: put that one back.
                    repaired = true;
                    camera.setImage(target.get("Image"));
                    continue;
                }
                String times = times(sent);
                if (value != wanted) {
                    return new Result(Verdict.NOT_DONE, value, said + "The camera is still on " + value + ". Press again."
                            + also(other), !other.isEmpty(), times, false);
                }
                return other.isEmpty() ? finish(wanted, now, "", times)
                        : new Result(Verdict.DONE, value, "BUT something else is different." + also(other), true, times, false);
            } catch (IOException e) {
                if (System.nanoTime() > until || e instanceof Camera.Refused) {
                    pending = wanted;
                    pendingTimes = sent;
                    return unknown(e);
                }
                pause(settleMs);
            }
        }
    }

    /** "Normal" is only done when every setting is again as it was before "Changed". */
    private Result finish(int wanted, Map<String, Object> now, String text, String times) {
        List<String> other = wanted == NORMAL && saved != null ? differences(saved, now, 0, 0) : List.of();
        // Whether it records is the camera's own decision and may have changed since.
        other = other.stream().filter(o -> !o.startsWith("Rec.")).collect(java.util.stream.Collectors.toList());
        String good = wanted == NORMAL && saved != null ? "Settings as saved." : "";
        return new Result(Verdict.DONE, wanted, other.isEmpty() ? (text + " " + good + " " + recording(now)).trim().replace("  ", " ")
                : "BUT not everything is as saved." + also(other), !other.isEmpty(), times, false);
    }

    private static Result unknown(IOException e) {
        return new Result(Verdict.NOT_KNOWN, 0, reason(e) + " The camera is on " + NORMAL + " or " + CHANGED
                + ", and either is fine for the recording. Stay near it.", false, "", !(e instanceof Camera.Refused));
    }

    private static String reason(IOException e) {
        if (e instanceof Camera.Refused) {
            return e.getMessage();
        }
        String why = e.getMessage() == null ? "" : e.getMessage();
        return why.contains("Wi-Fi") || why.contains("VPN") ? "Can't reach the camera. " + why + (why.endsWith(".") ? "" : ".")
                : "Can't reach the camera.";
    }

    private static String also(List<String> other) {
        return other.isEmpty() ? "" : " Different: " + String.join(", ", other) + ". Make a screenshot.";
    }

    private static String recording(Map<String, Object> now) {
        Object on = ((Map<?, ?>) now.get("Rec")).get("enable");
        return on instanceof Number ? ((Number) on).intValue() == 1 ? "Recording is switched on." : "RECORDING IS SWITCHED OFF." : "";
    }

    /** Adds how far the camera's clock is from the phone's: the recording carries the camera's time. */
    private String times(String sent) {
        try {
            int[] c = camera.clock();
            long apart = Duration.between(LocalDateTime.now(), LocalDateTime.of(c[0], c[1], c[2], c[3], c[4], c[5])).toMillis();
            return sent + (sent.isEmpty() ? "" : ", ") + String.format(java.util.Locale.ROOT, "camera clock %+.1f s", apart / 1000.0);
        } catch (IOException | java.time.DateTimeException e) {
            return sent + (sent.isEmpty() ? "" : ", ") + "camera clock not read";
        }
    }

    private static boolean known(int value) {
        return value == NORMAL || value == CHANGED;
    }

    private static int sharpen(Map<String, Object> all) throws IOException {
        Object value = ((Map<?, ?>) all.get("Image")).get("sharpen");
        if (!(value instanceof Number)) {
            throw new IOException("The camera's answer has no sharpening");
        }
        return ((Number) value).intValue();
    }

    private static Map<String, Object> withSharpen(Object image, int value) {
        Map<String, Object> out = new LinkedHashMap<>();
        ((Map<?, ?>) image).forEach((k, v) -> out.put((String) k, v));
        out.put("sharpen", value);
        return out;
    }

    /** Every setting that differs, apart from a sharpening that is reported on its own. */
    private static List<String> differences(Map<String, Object> a, Map<String, Object> b, int wanted, int value) {
        List<String> out = new ArrayList<>();
        compare(a, b, "", out);
        if (wanted != value || wanted != 0) {
            out.removeIf(o -> o.startsWith("Image.sharpen "));
        }
        return out;
    }

    private static void compare(Object a, Object b, String path, List<String> out) {
        if (a instanceof Map && b instanceof Map) {
            TreeSet<String> keys = new TreeSet<>();
            ((Map<?, ?>) a).keySet().forEach(k -> keys.add((String) k));
            ((Map<?, ?>) b).keySet().forEach(k -> keys.add((String) k));
            for (String k : keys) {
                compare(((Map<?, ?>) a).get(k), ((Map<?, ?>) b).get(k), path.isEmpty() ? k : path + "." + k, out);
            }
        } else if (!Objects.equals(String.valueOf(a), String.valueOf(b))) {
            String was = String.valueOf(a);
            String is = String.valueOf(b);
            out.add(path + " " + (was.length() > 20 ? "" : was) + " -> " + (is.length() > 20 ? "" : is));
        }
    }

    private static void pause(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}
