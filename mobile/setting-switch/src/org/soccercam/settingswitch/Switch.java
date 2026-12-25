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
 * One press: one setting to its normal or its changed value, and nothing else. It says "done" only after reading the value back from
 * the camera and finding every other setting unchanged.
 */
final class Switch {
    enum Verdict { READ, DONE, NOT_DONE, NOT_KNOWN }

    /** What the camera said last. value is empty while it is not known. */
    static final class Result {
        final Verdict verdict;
        final String value;
        final String text;
        /** Something besides that setting is different. */
        final boolean other;
        /** For the evaluation: when the change was sent and answered, and the camera's clock. */
        final String times;
        final boolean mayAskAgain;

        Result(Verdict verdict, String value, String text, boolean other, String times, boolean mayAskAgain) {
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
    private final Setting what;
    /** How long to look for the result of a change that got no answer. */
    private final long lookMs;
    /** A change without an answer may still be on its way for a moment. */
    private final long settleMs;
    private final Memory memory;
    /** The day's first reading at the normal value. "Normal" must bring back exactly these settings. */
    private Map<String, Object> saved;
    private String savedDay = "";
    private Map<String, Object> seen;
    private String pending = "";
    private String pendingOld = "";
    private String pendingTimes = "";

    Switch(Setting what, Camera camera, Memory memory, long lookMs, long settleMs) {
        this.what = what;
        this.camera = camera;
        this.memory = memory;
        this.lookMs = lookMs;
        this.settleMs = settleMs;
    }

    @SuppressWarnings("unchecked")
    private void keep(Map<String, Object> now, String value) throws IOException {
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
        if (value.equals(what.normal) && !today.equals(savedDay)) {
            Map<String, Object> text = new LinkedHashMap<>(now);
            text.put("day", today);
            memory.save(Json.write(text));
            saved = now;
            savedDay = today;
        }
    }

    /** All settings as last read, for the list, once; "" when there is nothing new. */
    synchronized String settings() {
        String text = seen == null ? "" : Json.write(seen);
        seen = null;
        return text;
    }

    /** Only for the list: whatever goes wrong here, the press or the reading stands. */
    private void alsoSeam() {
        if (seen == null) {
            return;
        }
        try {
            Object seam = camera.seam();
            if (seam != null) {
                seen = new LinkedHashMap<>(seen);
                seen.put("Stitch", seam);
            }
        } catch (IOException e) {
            // The list goes without it.
        }
    }

    /** Only reads. Also settles a press whose result was not known. */
    synchronized Result look() {
        try {
            Map<String, Object> now = camera.read();
            seen = now;
            String value = value(now);
            keep(now, value);
            String times = times("", now);
            if (!pending.isEmpty()) {
                boolean worked = value.equals(pending);
                times = pendingTimes + ", " + times;
                pending = "";
                return new Result(worked ? Verdict.DONE : Verdict.NOT_DONE, value,
                        worked ? "The last press did work." : "The last press did not work. Press again.", false, times, false);
            }
            return new Result(Verdict.READ, value, what.known(value) ? recording(now)
                    : "This is none of: " + what.names() + ". No test today.", false, times, false);
        } catch (IOException e) {
            return pending.isEmpty() ? new Result(Verdict.NOT_DONE, "", reason(e) + " Nothing was changed.", false, "", false) : unknown(e);
        } finally {
            alsoSeam();
            camera.logout();
        }
    }

    synchronized Result press(String wanted) {
        if (!what.known(wanted)) {
            throw new IllegalArgumentException("Only " + what.names());
        }
        try {
            return change(wanted);
        } finally {
            alsoSeam();
            camera.logout();
        }
    }

    private Result change(String wanted) {
        Map<String, Object> before;
        String old;
        try {
            before = camera.read();
            seen = before;
            old = value(before);
            keep(before, old);
        } catch (IOException e) {
            // An earlier press may still be open: then this one has not made it any clearer.
            return pending.isEmpty() ? new Result(Verdict.NOT_DONE, "", reason(e) + " Nothing was changed.", false, "", false) : unknown(e);
        }
        pending = "";
        if (!what.known(old) && (!wanted.equals(what.normal) || saved == null)) {
            return new Result(Verdict.NOT_DONE, old, what.title + " is " + old + ", none of: " + what.names()
                    + ". Nothing was changed. No test today.", false, times("", before), false);
        }
        Map<String, Object> target = new LinkedHashMap<>(before);
        target.put(what.block, what.with((wanted.equals(what.normal) && saved != null ? saved : before).get(what.block), wanted));
        if (differences(target, before, false).isEmpty()) {
            return finish(wanted, before, "It was already " + wanted + ".", times("", before));
        }
        String sent = "sent " + CLOCK.format(LocalDateTime.now());
        String said = "";
        boolean answered = true;
        try {
            // What was read before is no longer what the camera has.
            seen = null;
            camera.set(what, target.get(what.block));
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
                seen = now;
                String value = value(now);
                if (!value.equals(wanted) && !answered) {
                    answered = true;
                    pause(settleMs);
                    continue;
                }
                List<String> other = differences(target, now, true);
                if (!repaired && value.equals(wanted) && !other.isEmpty() && other.stream().allMatch(o -> o.startsWith(what.block + "."))) {
                    // The camera moved another setting of the block along: put that one back.
                    repaired = true;
                    seen = null;
                    camera.set(what, target.get(what.block));
                    continue;
                }
                String times = times(sent, now);
                if (!value.equals(wanted)) {
                    return new Result(Verdict.NOT_DONE, value, said + "The camera is still on " + value + ". Press again."
                            + also(other), !other.isEmpty(), times, false);
                }
                return other.isEmpty() ? finish(wanted, now, "", times)
                        : new Result(Verdict.DONE, value, "BUT something else is different." + also(other), true, times, false);
            } catch (IOException e) {
                if (System.nanoTime() > until || e instanceof Camera.Refused) {
                    pending = wanted;
                    pendingOld = old;
                    pendingTimes = sent;
                    return unknown(e);
                }
                pause(settleMs);
            }
        }
    }

    /** "Normal" is only done when every setting is again as it was before "Changed". */
    private Result finish(String wanted, Map<String, Object> now, String text, String times) {
        List<String> other = wanted.equals(what.normal) && saved != null ? differences(saved, now, false) : List.of();
        // Whether it records is the camera's own decision and may have changed since.
        other = other.stream().filter(o -> !o.startsWith("Rec.")).collect(java.util.stream.Collectors.toList());
        String good = wanted.equals(what.normal) && saved != null ? "Settings as saved." : "";
        return new Result(Verdict.DONE, wanted, other.isEmpty() ? (text + " " + good + " " + recording(now)).trim().replace("  ", " ")
                : "BUT not everything is as saved." + also(other), !other.isEmpty(), times, false);
    }

    private Result unknown(IOException e) {
        return new Result(Verdict.NOT_KNOWN, "", reason(e) + " The camera is on " + pendingOld + " or " + pending
                + (what == Setting.SHARPENING ? ", and either is fine for the recording" : "") + ". Stay near it.", false, "", !(e instanceof Camera.Refused));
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

    /** The limits the camera works with. The shutter it picks for a picture is not in its settings. */
    private String exposure(Map<String, Object> now) {
        if (what != Setting.PROFILE) {
            return "";
        }
        Map<String, Object> out = new java.util.TreeMap<>();
        ((Map<?, ?>) now.get("Isp")).forEach((k, v) -> {
            if (((String) k).matches("exposure|gain|shutter|antiFlicker|nr3d")) {
                out.put((String) k, v);
            }
        });
        return ", " + Json.write(out);
    }

    /** Adds how far the camera's clock is from the phone's: the recording carries the camera's time. */
    private String times(String sent, Map<String, Object> now) {
        return clock(sent) + exposure(now);
    }

    private String clock(String sent) {
        try {
            int[] c = camera.clock();
            long apart = Duration.between(LocalDateTime.now(), LocalDateTime.of(c[0], c[1], c[2], c[3], c[4], c[5])).toMillis();
            return sent + (sent.isEmpty() ? "" : ", ") + String.format(java.util.Locale.ROOT, "camera clock %+.1f s", apart / 1000.0);
        } catch (IOException | java.time.DateTimeException e) {
            return sent + (sent.isEmpty() ? "" : ", ") + "camera clock not read";
        }
    }

    private String value(Map<String, Object> all) throws IOException {
        return what.of(all.get(what.block));
    }

    /** Every setting that differs, with or without the one that is reported on its own. */
    private List<String> differences(Map<String, Object> a, Map<String, Object> b, boolean without) {
        List<String> out = new ArrayList<>();
        compare(a, b, "", out);
        if (without) {
            out.removeIf(o -> o.startsWith(what.block + ".") && what.owns(o.substring(what.block.length() + 1, o.indexOf(' '))));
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
