package org.soccercam.livesender;

import java.io.IOException;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Lines up the two pictures that a camera with two lenses puts side by side. The camera keeps three values for it, also when it is
 * switched off. This class changes these three and nothing else.
 */
final class Seam {
    /** One set of the three values. Every step of `y` moves the left half down and the right half up by about one row. */
    static final class Values {
        final double distance;
        final int x;
        final int y;

        Values(double distance, int x, int y) {
            this.distance = distance;
            this.x = x;
            this.y = y;
        }

        /** From what text() gave, or null. */
        static Values of(String text) {
            try {
                String[] part = text.split(" ");
                return new Values(Double.parseDouble(part[0]), Integer.parseInt(part[1]), Integer.parseInt(part[2]));
            } catch (RuntimeException e) {
                return null;
            }
        }

        String text() {
            return distance + " " + x + " " + y;
        }

        @Override
        public boolean equals(Object other) {
            return other instanceof Values && text().equals(((Values) other).text());
        }

        @Override
        public int hashCode() {
            return text().hashCode();
        }
    }

    /** Measured on a Duo 3: how far one step of `x` brings the halves together, and one step of `y` lifts the right one against the left. */
    static final double COLUMNS_PER_STEP = 1.7;
    static final double ROWS_PER_STEP = 2.5;

    private static final String[] NAMES = {"distance", "stitchXMove", "stitchYMove"};

    private final Reolink camera;
    private final double[] least = new double[3];
    private final double[] most = new double[3];
    /** What the camera really has, as it last said, and what it came with. */
    volatile Values now;
    volatile Values factory;

    Seam(Reolink camera) {
        this.camera = camera;
    }

    void read() throws IOException {
        // Until the answer is here, the last one stays: a tap in between counts from it.
        boolean answered = false;
        try {
            now = ask();
            answered = true;
        } finally {
            if (!answered) {
                now = null;
            }
        }
    }

    private Values ask() throws IOException {
        Map<?, ?> answer = camera.call("GetStitch", 1, Map.of("channel", 0));
        Map<?, ?> value = part(answer, "value");
        Map<?, ?> range = part(answer, "range");
        for (int i = 0; i < NAMES.length; i++) {
            Object limits = range.get(NAMES[i]);
            if (!(limits instanceof Map)) {
                throw new IOException("The camera doesn't say how far its two pictures can be moved");
            }
            least[i] = number((Map<?, ?>) limits, "min");
            most[i] = number((Map<?, ?>) limits, "max");
        }
        factory = values(part(answer, "initial"));
        return values(value);
    }

    /** The nearest values that the camera accepts. */
    Values within(Values v) {
        return new Values(Math.max(least[0], Math.min(most[0], v.distance)), (int) Math.max(least[1], Math.min(most[1], v.x)),
                (int) Math.max(least[2], Math.min(most[2], v.y)));
    }

    /** Changes the values, then asks the camera what it has now. Only its answer counts. */
    void set(Values wanted) throws IOException {
        Values v = within(wanted);
        IOException lost = null;
        try {
            Map<String, Object> block = new LinkedHashMap<>();
            block.put(NAMES[0], v.distance);
            block.put(NAMES[1], v.x);
            block.put(NAMES[2], v.y);
            camera.call("SetStitch", 0, Map.of("stitch", block));
        } catch (Reolink.Refused e) {
            throw e;
        } catch (IOException e) {
            lost = e;
        }
        read();
        if (!v.equals(now)) {
            throw lost != null ? lost : new IOException("The camera didn't take the change");
        }
    }

    private static Map<?, ?> part(Map<?, ?> answer, String name) throws IOException {
        Object outer = answer.get(name);
        Object inner = outer instanceof Map ? ((Map<?, ?>) outer).get("stitch") : null;
        if (!(inner instanceof Map)) {
            throw new IOException("This camera has no setting to line up two pictures");
        }
        return (Map<?, ?>) inner;
    }

    private static Values values(Map<?, ?> from) throws IOException {
        return new Values(number(from, NAMES[0]), (int) number(from, NAMES[1]), (int) number(from, NAMES[2]));
    }

    private static double number(Map<?, ?> from, String name) throws IOException {
        if (!(from.get(name) instanceof Number)) {
            throw new IOException("The camera's answer has no " + name);
        }
        return ((Number) from.get(name)).doubleValue();
    }
}
