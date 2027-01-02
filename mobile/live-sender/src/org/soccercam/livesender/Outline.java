package org.soccercam.livesender;

/**
 * Where the field is in the camera's picture, from six points that a person taps: along the near
 * touchline its left corner, middle and right corner, then along the far one from right to left. A wide
 * camera bends both lines, so each is a curve through its three points.
 */
final class Outline {
    static final int POINTS = 6;
    static final int WIDTH = 480;
    static final int HEIGHT = 135;
    /** Taps are a little off, and players' heads reach over the far line. */
    private static final int WIDER = 3;
    /** Along the near touchline people stand outside the field and reach into it: leave out a strip. */
    private static final int NEAR_STRIP = 15;

    /** A look at the live picture holds this long for a stream that has not begun yet. */
    private static final long LOOK_MS = 10 * 60_000;
    /**
     * When the person set the outline, or said that the last one still fits, on a live picture; 0 when it is to be asked. A
     * stream that goes live uses it up: the camera may stand somewhere else for the next one. One that starts without it follows
     * over the whole picture, never with an outline from before.
     */
    static volatile long checkedMs;

    private Outline() {}

    /** Whether something done on the live picture at `thenMs` still counts. 0 is never. */
    static boolean recent(long thenMs, long nowMs) {
        return thenMs != 0 && nowMs - thenMs < LOOK_MS;
    }

    /** False when the points were tapped in another order. Positions are from 0 to 1. */
    static boolean possible(double[][] p) {
        return p.length == POINTS && p[0][0] < p[1][0] && p[1][0] < p[2][0] && p[3][0] > p[4][0] && p[4][0] > p[5][0]
                && p[1][1] > p[4][1] && p[0][1] > p[5][1] && p[2][1] > p[3][1];
    }

    /** Height of the curve through a, b and c at x. */
    static double curve(double[] a, double[] b, double[] c, double x) {
        return a[1] * (x - b[0]) * (x - c[0]) / ((a[0] - b[0]) * (a[0] - c[0]))
                + b[1] * (x - a[0]) * (x - c[0]) / ((b[0] - a[0]) * (b[0] - c[0]))
                + c[1] * (x - a[0]) * (x - b[0]) / ((c[0] - a[0]) * (c[0] - b[0]));
    }

    private static double line(double[] a, double[] b, double x) {
        return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
    }

    /** Top and bottom of the field at x, or null beside it. Between the corners at each end the goal line is straight. */
    static double[] at(double[][] p, double x) {
        if (x < Math.min(p[0][0], p[5][0]) || x > Math.max(p[2][0], p[3][0])) {
            return null;
        }
        double top = x < p[5][0] ? line(p[0], p[5], x) : x > p[3][0] ? line(p[2], p[3], x) : curve(p[5], p[4], p[3], x);
        double bottom = x < p[0][0] ? line(p[0], p[5], x) : x > p[2][0] ? line(p[2], p[3], x) : curve(p[0], p[1], p[2], x);
        return top <= bottom ? new double[] {top, bottom} : null;
    }

    /** Left, top, right and bottom of what `field` marked, as parts of the picture, or null when nothing is. */
    static double[] bounds(boolean[] field) {
        int left = WIDTH;
        int top = HEIGHT;
        int right = -1;
        int bottom = -1;
        for (int i = 0; i < field.length; i++) {
            if (field[i]) {
                left = Math.min(left, i % WIDTH);
                right = Math.max(right, i % WIDTH);
                top = Math.min(top, i / WIDTH);
                bottom = Math.max(bottom, i / WIDTH);
            }
        }
        return right < 0 ? null
                : new double[] {(double) left / WIDTH, (double) top / HEIGHT, (right + 1.0) / WIDTH, (bottom + 1.0) / HEIGHT};
    }

    /** For a stream that starts before the person has set an outline: the whole picture. */
    static boolean[] whole() {
        boolean[] all = new boolean[WIDTH * HEIGHT];
        java.util.Arrays.fill(all, true);
        return all;
    }

    /** The field for PlayFinder: 480x135, true where movement counts. */
    static boolean[] field(double[][] p) {
        boolean[] inside = new boolean[WIDTH * HEIGHT];
        for (int x = 0; x < WIDTH; x++) {
            double[] edge = at(p, (x + 0.5) / WIDTH);
            if (edge == null) {
                continue;
            }
            int from = Math.max(0, (int) Math.round(edge[0] * HEIGHT) - WIDER);
            int to = Math.min(HEIGHT - 1, (int) Math.round(edge[1] * HEIGHT) + WIDER);
            // Near the far corners the lines meet: a strip there would leave nothing.
            if (to > HEIGHT / 3) {
                to -= NEAR_STRIP;
            }
            for (int y = from; y <= to; y++) {
                inside[y * WIDTH + x] = true;
            }
        }
        return inside;
    }
}
