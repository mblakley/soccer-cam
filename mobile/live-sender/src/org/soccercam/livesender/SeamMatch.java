package org.soccercam.livesender;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Finds how far apart the two halves show the same things. It needs a picture taken with the halves pushed apart: then the strip left
 * of the seam, from one lens, is there a second time right of it, from the other lens. No network, no model: it compares grey values.
 */
final class SeamMatch {
    /** What one part of the height says: the same thing is `apart` columns further right and `lower` rows further down in the right half. */
    static final class Band {
        final int row;
        final double apart;
        final double lower;
        final double alike;

        Band(int row, double apart, double lower, double alike) {
            this.row = row;
            this.apart = apart;
            this.lower = lower;
            this.alike = alike;
        }
    }

    /** All parts of the height together. */
    static final class Result {
        final List<Band> bands;
        /** The parts that agree with each other. */
        final int agreeing;
        final double apart;
        final double lower;
        /** From this many parts on the answer counts. */
        static final int ENOUGH = 4;

        Result(List<Band> bands, int agreeing, double apart, double lower) {
            this.bands = bands;
            this.agreeing = agreeing;
            this.apart = apart;
            this.lower = lower;
        }

        boolean sure() {
            return agreeing >= ENOUGH && 2 * agreeing >= bands.size();
        }
    }

    /** Around the seam the camera mixes both lenses, in earnest over about 48 columns. This many on each side are left out. */
    private static final int MIXED = 30;
    /** The play is mostly in the upper half of the picture. Close to the camera things are further apart: no value fits both. */
    private static final double PLAY = 0.5;
    private static final int BAND = 160;
    private static final int STEP = 80;
    private static final int LEAST_APART = 2 * MIXED + 24;
    private static final int MOST_APART = 300;
    private static final int MOST_LOWER = 90;
    private static final double ALIKE = 0.75;
    /** A second place that fits nearly as well means a pattern that repeats, such as a fence or plain grass. */
    private static final double CLEARLY_BETTER = 0.08;
    /** Things at different distances differ sideways; up and down they hardly do. */
    private static final double SAME_APART = 20;
    private static final double SAME_LOWER = 5;

    private SeamMatch() {}

    /** `grey` is a strip of the camera's full picture, row by row, with the seam in its middle. */
    static Result find(byte[] grey, int width, int height) {
        float[] coarse = shrink(grey, width, height, 4);
        float[] fine = shrink(grey, width, height, 2);
        List<Band> bands = new ArrayList<>();
        for (int top = 0; top + BAND <= height; top += STEP) {
            Band b = band(coarse, fine, width, height, top);
            if (b != null) {
                bands.add(b);
            }
        }
        List<Band> best = new ArrayList<>();
        for (Band middle : bands) {
            List<Band> same = new ArrayList<>();
            for (Band b : bands) {
                if (Math.abs(b.apart - middle.apart) <= SAME_APART && Math.abs(b.lower - middle.lower) <= SAME_LOWER) {
                    same.add(b);
                }
            }
            if (same.size() > best.size()) {
                best = same;
            }
        }
        List<Band> play = best.stream().filter(b -> b.row < PLAY * height).toList();
        return new Result(bands, best.size(), median((play.size() < 3 ? best : play).stream().mapToDouble(b -> b.apart).toArray()),
                median(best.stream().mapToDouble(b -> b.lower).toArray()));
    }

    private static double median(double[] v) {
        Arrays.sort(v);
        return v.length == 0 ? 0 : (v[(v.length - 1) / 2] + v[v.length / 2]) / 2;
    }

    private static Band band(float[] coarse, float[] fine, int width, int height, int top) {
        double[] first = search(coarse, width / 4, height / 4, 4, top, LEAST_APART / 4, MOST_APART / 4, -MOST_LOWER / 4, MOST_LOWER / 4);
        if (first == null || first[2] < ALIKE - 0.15 || first[2] - first[3] < CLEARLY_BETTER) {
            return null;
        }
        int a = (int) first[0] * 2;
        int l = (int) first[1] * 2;
        double[] at = search(fine, width / 2, height / 2, 2, top, a - 3, a + 3, l - 3, l + 3);
        return at == null || at[2] < ALIKE ? null : new Band(top + BAND / 2, 2 * at[0], 2 * at[1], at[2]);
    }

    /** Best place: columns apart, rows lower, how alike, and how alike the best place elsewhere is. */
    private static double[] search(float[] p, int w, int h, int by, int top, int fromApart, int toApart, int fromLower, int toLower) {
        int leftEnd = w / 2 - MIXED / by;
        int rightStart = w / 2 + MIXED / by;
        int first = top / by;
        int rows = BAND / by;
        int across = toLower - fromLower + 1;
        double[][] alike = new double[toApart - fromApart + 1][across];
        double[] best = {0, 0, -1, -1};
        for (int a = fromApart; a <= toApart; a++) {
            int left = Math.max(rightStart - a, 0);
            int columns = Math.min(leftEnd, w - a) - left;
            for (int l = fromLower; l <= toLower; l++) {
                double v = columns < 20 / by || first + l < 0 || first + rows + l > h ? -1 : alike(p, w, left, first, left + a, first + l, columns, rows);
                alike[a - fromApart][l - fromLower] = v;
                if (v > best[2]) {
                    best = new double[] {a, l, v, -1};
                }
            }
        }
        if (best[2] < 0) {
            return null;
        }
        int ba = (int) best[0] - fromApart;
        int bl = (int) best[1] - fromLower;
        for (int a = 0; a < alike.length; a++) {
            for (int l = 0; l < across; l++) {
                if (Math.abs(a - ba) > 3 || Math.abs(l - bl) > 3) {
                    best[3] = Math.max(best[3], alike[a][l]);
                }
            }
        }
        if (ba > 0 && ba < alike.length - 1) {
            best[0] += peak(alike[ba - 1][bl], best[2], alike[ba + 1][bl]);
        }
        if (bl > 0 && bl < across - 1) {
            best[1] += peak(alike[ba][bl - 1], best[2], alike[ba][bl + 1]);
        }
        return best;
    }

    /** Where between the neighbours the top is. */
    private static double peak(double before, double at, double after) {
        double bend = before - 2 * at + after;
        return bend >= 0 || before < 0 || after < 0 ? 0 : Math.max(-0.5, Math.min(0.5, (before - after) / (2 * bend)));
    }

    /** From -1 to 1, whatever the brightness and contrast of the two lenses are. */
    private static double alike(float[] p, int w, int x1, int y1, int x2, int y2, int columns, int rows) {
        double s1 = 0;
        double s2 = 0;
        double q1 = 0;
        double q2 = 0;
        double both = 0;
        for (int y = 0; y < rows; y++) {
            int i = (y1 + y) * w + x1;
            int j = (y2 + y) * w + x2;
            for (int x = 0; x < columns; x++) {
                float u = p[i + x];
                float v = p[j + x];
                s1 += u;
                s2 += v;
                q1 += u * u;
                q2 += v * v;
                both += u * v;
            }
        }
        int n = columns * rows;
        double d1 = q1 - s1 * s1 / n;
        double d2 = q2 - s2 * s2 / n;
        // Plain areas are alike everywhere and say nothing.
        return d1 < 9.0 * n || d2 < 9.0 * n ? -1 : (both - s1 * s2 / n) / Math.sqrt(d1 * d2);
    }

    private static float[] shrink(byte[] grey, int width, int height, int by) {
        int w = width / by;
        int h = height / by;
        float[] out = new float[w * h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sum = 0;
                for (int j = 0; j < by; j++) {
                    for (int i = 0; i < by; i++) {
                        sum += grey[(y * by + j) * width + x * by + i] & 255;
                    }
                }
                out[y * w + x] = (float) sum / (by * by);
            }
        }
        return out;
    }
}
