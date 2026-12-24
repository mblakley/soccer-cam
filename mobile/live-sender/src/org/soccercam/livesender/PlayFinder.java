package org.soccercam.livesender;

import java.util.Arrays;

/**
 * Finds where the play is from movement alone: no model. It gets a small grey copy of the camera's
 * picture a few times a second and compares it with the one before. It only knows the past.
 */
final class PlayFinder {
    /** Grey levels; smaller changes are noise. */
    private static final int NOISE = 14;
    /** Places that always move (trees, flags) lose their weight over about this time. */
    private static final double HABIT_MS = 60_000;
    private static final double MEMORY_MS = 1_500;
    /** The goal stays put until the play is this far off, as a part of the picture's width. */
    private static final double STILL = 0.03;
    /** Below this share of moving pixels there is nothing to follow. */
    private static final double LEAST = 0.0002;
    /** A cloud or the camera changing its brightness moves everything at once. */
    private static final double MOST = 0.25;

    private final int width;
    private final int height;
    private final double viewWidth;
    private final double[] weight;
    private final float[] habit;
    private final double[] columns;
    private final double[] now;
    private byte[] before;
    private long last;
    private double goal = 0.5;
    private boolean sure;

    /**
     * viewWidth: the part of the picture's width that viewers see. field: true where the field is, or
     * null for the whole picture.
     */
    PlayFinder(int width, int height, double viewWidth, boolean[] field) {
        this.width = width;
        this.height = height;
        this.viewWidth = viewWidth;
        weight = new double[width * height];
        habit = new float[width * height];
        columns = new double[width];
        now = new double[width];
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
                double size = 0.3 + 0.7 * near;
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
        double habitShare = 1 - Math.exp(-dt / HABIT_MS);
        double keep = Math.exp(-dt / MEMORY_MS);
        Arrays.fill(now, 0);
        long moving = 0;
        long inside = 0;
        for (int i = 0; i < weight.length; i++) {
            if (weight[i] == 0) {
                continue;
            }
            inside++;
            int change = Math.abs((grey[i] & 255) - (before[i] & 255) - shift);
            boolean moves = change > NOISE;
            if (moves) {
                moving++;
                // A place that moves in a third of all pictures counts for nothing.
                now[i % width] += weight[i] * Math.max(0, 1 - 3 * habit[i]);
            }
            habit[i] += (float) (((moves ? 1 : 0) - habit[i]) * habitShare);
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
        sure = total > LEAST * inside;
        if (sure) {
            double to = middle();
            if (Math.abs(to - goal) > STILL) {
                goal = to;
            }
        }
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
