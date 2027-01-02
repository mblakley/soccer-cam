package org.soccercam.livesender;

import java.util.Arrays;

/**
 * Finds where the play is from movement alone: no model. It gets a small grey copy of the camera's
 * picture a few times a second and compares it with the one before. It only knows the past.
 */
final class PlayFinder {
    /** What can be tuned on recorded games. */
    static final class Settings {
        /** Grey levels; smaller changes are noise. */
        double noise = 18;
        /**
         * How many of the 9 pixels around and including a moving one must move for it to count. A player
         * is a blob; grass, lines and leaves that flicker when wind shakes the camera are loose dots.
         */
        double blob = 4;
        /** Places that always move (trees, flags) lose their weight over about this time. */
        double habitMs = 60_000;
        /**
         * How much the size of a moving patch matters: 1 counts pixels, 0 counts patches. A coach near the camera
         * covers more pixels than all the players in front of a far goal.
         */
        double size = 0;
        /** Smaller patches, in pixels, are flicker. */
        double smallest = 4;
        /** Moving pixels this close belong to the same patch. */
        double join = 1;
        /** Movement is forgotten over about this time. */
        double memoryMs = 4_500;
        /** The goal stays put until the play is this far off, as a part of the picture's width. */
        double still = 0.01;
        /** Size of the farthest player next to the nearest one. 1 counts every pixel the same. */
        double far = 0.35;
        /**
         * How far the view leans towards the side of the play. Near a goal most players still stand
         * further back than the ball, so the middle of the movement (1) is too central.
         */
        double lean = 4;
    }

    /** Below this share of moving pixels there is nothing to follow. */
    private static final double LEAST = 0.0002;
    /** A cloud or the camera changing its brightness moves everything at once. */
    private static final double MOST = 0.25;

    private final int width;
    private final int height;
    private final double viewWidth;
    private final Settings set;
    private final double[] weight;
    private final float[] habit;
    private final double[] columns;
    private final double[] now;
    private final boolean[] moved;
    private final int[] patch;
    private final int[] stack;
    private byte[] before;
    private long last;
    private double goal = 0.5;
    private boolean sure;

    /**
     * viewWidth: the part of the picture's width that viewers see. field: true where the field is, or
     * null for the whole picture.
     */
    PlayFinder(int width, int height, double viewWidth, boolean[] field, Settings set) {
        this.width = width;
        this.height = height;
        this.viewWidth = viewWidth;
        this.set = set;
        weight = new double[width * height];
        habit = new float[width * height];
        columns = new double[width];
        now = new double[width];
        moved = new boolean[width * height];
        patch = new int[width * height];
        stack = new int[width * height];
        field(field);
    }

    /** Where the field is, or null for the whole picture. What was seen moving so far may lie beside it, and is forgotten. */
    void field(boolean[] field) {
        Arrays.fill(weight, 0);
        Arrays.fill(columns, 0);
        int top = height;
        int bottom = -1;
        for (int i = 0; i < weight.length; i++) {
            if (field == null || field[i]) {
                top = Math.min(top, i / width);
                bottom = Math.max(bottom, i / width);
            }
        }
        for (int i = 0; i < weight.length; i++) {
            if (field == null || field[i]) {
                // A far player covers fewer pixels than a near one: count players, not pixels.
                double near = (i / width - top + 1.0) / (bottom - top + 1.0);
                double size = set.far + (1 - set.far) * near;
                weight[i] = 1 / (size * size);
            }
        }
    }

    /** Where to look, from 0 to 1 across the picture. */
    double goal() {
        return goal;
    }

    /** False while there is nothing to follow; the goal then stays where it was. */
    boolean sure() {
        return sure;
    }

    /** Takes the next small picture, one byte for each pixel. The array is kept until the next call. */
    void picture(byte[] grey, long timeMs) {
        if (before == null || timeMs <= last) {
            before = grey;
            last = timeMs;
            return;
        }
        double dt = timeMs - last;
        last = timeMs;
        int shift = brightness(grey, before);
        double habitShare = 1 - Math.exp(-dt / set.habitMs);
        double keep = Math.exp(-dt / set.memoryMs);
        Arrays.fill(now, 0);
        long moving = 0;
        long inside = 0;
        for (int i = 0; i < weight.length; i++) {
            if (weight[i] == 0) {
                continue;
            }
            inside++;
            int change = Math.abs((grey[i] & 255) - (before[i] & 255) - shift);
            moved[i] = change > set.noise;
            if (moved[i]) {
                moving++;
            }
        }
        for (int i = 0; i < weight.length; i++) {
            if (weight[i] == 0) {
                continue;
            }
            patch[i] = moved[i] && (set.blob <= 1 || around(i) >= set.blob) ? 1 : 0;
        }
        for (int i = 0; i < weight.length; i++) {
            if (patch[i] == 1) {
                count(i);
            }
        }
        for (int i = 0; i < weight.length; i++) {
            if (weight[i] == 0) {
                continue;
            }
            habit[i] += (float) (((moved[i] ? 1 : 0) - habit[i]) * habitShare);
        }
        before = grey;
        if (inside == 0 || moving > MOST * inside) {
            sure = false;
            return;
        }
        double total = 0;
        for (int x = 0; x < width; x++) {
            columns[x] = columns[x] * keep + now[x] * (1 - keep);
            total += columns[x];
        }
        sure = total > (set.size < 1 ? 1 : LEAST * inside);
        if (sure) {
            // How near to an end the view itself can go, ViewPath knows.
            double to = Math.max(0, Math.min(1, 0.5 + (middle() - 0.5) * set.lean));
            if (Math.abs(to - goal) > set.still) {
                goal = to;
            }
        }
    }

    /** Adds the whole patch that this pixel belongs to, and marks it as done. */
    private void count(int first) {
        int n = 1;
        stack[0] = first;
        patch[first] = 2;
        int join = (int) set.join;
        for (int at = 0; at < n; at++) {
            int x = stack[at] % width;
            int y = stack[at] / width;
            for (int v = Math.max(0, y - join); v <= Math.min(height - 1, y + join); v++) {
                for (int u = Math.max(0, x - join); u <= Math.min(width - 1, x + join); u++) {
                    if (patch[v * width + u] == 1) {
                        patch[v * width + u] = 2;
                        stack[n++] = v * width + u;
                    }
                }
            }
        }
        if (n < set.smallest) {
            return;
        }
        double each = Math.pow(n, set.size - 1);
        for (int at = 0; at < n; at++) {
            int i = stack[at];
            // A place that moves in a third of all pictures counts for nothing.
            now[i % width] += each * weight[i] * Math.max(0, 1 - 3 * habit[i]);
        }
    }

    /** How many pixels move in the square of 9 around this one. Outside the field nothing counts. */
    private int around(int i) {
        int x = i % width;
        int y = i / width;
        int n = 0;
        for (int v = Math.max(0, y - 1); v <= Math.min(height - 1, y + 1); v++) {
            for (int u = Math.max(0, x - 1); u <= Math.min(width - 1, x + 1); u++) {
                if (moved[v * width + u]) {
                    n++;
                }
            }
        }
        return n;
    }

    /** The view with the most movement in it, then the middle of that movement. */
    private double middle() {
        int span = Math.max(1, (int) Math.round(viewWidth * width));
        double sum = 0;
        for (int x = 0; x < span; x++) {
            sum += columns[x];
        }
        double best = sum;
        int from = 0;
        for (int x = span; x < width; x++) {
            sum += columns[x] - columns[x - span];
            if (sum > best * 1.0001) {
                best = sum;
                from = x - span + 1;
            }
        }
        double half = 0;
        int x = from;
        for (; x < from + span - 1; x++) {
            half += columns[x];
            if (half >= best / 2) {
                break;
            }
        }
        return (x + 0.5) / width;
    }

    /** How much brighter the whole picture became. */
    private int brightness(byte[] a, byte[] b) {
        int[] counts = new int[511];
        int n = 0;
        for (int i = 0; i < a.length; i += 7) {
            if (weight[i] > 0) {
                counts[(a[i] & 255) - (b[i] & 255) + 255]++;
                n++;
            }
        }
        int seen = 0;
        for (int i = 0; i < counts.length; i++) {
            seen += counts[i];
            if (seen * 2 > n) {
                return i - 255;
            }
        }
        return 0;
    }
}
