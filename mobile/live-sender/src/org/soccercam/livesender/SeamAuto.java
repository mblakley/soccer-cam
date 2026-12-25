package org.soccercam.livesender;

import java.io.IOException;

/**
 * Works out the values that line up the two pictures. It pushes the halves apart for a moment, so that the strip where they meet is
 * in the picture twice, and measures how far apart the two are. A second measurement at another setting has to agree.
 */
final class SeamAuto {
    /** A strip of the camera's full picture, with the seam in its middle. */
    static final class Strip {
        final byte[] grey;
        final int width;
        final int height;

        Strip(byte[] grey, int width, int height) {
            this.grey = grey;
            this.width = width;
            this.height = height;
        }
    }

    /** Changes the camera to these values and brings a strip that shows them. */
    interface Look {
        Strip at(Seam.Values values) throws IOException;
    }

    private static final int FAR_APART = -100;
    /** Close enough to the end to measure well, and far enough apart to still see everything twice. */
    private static final double SECOND_APART = 105;
    private static final int LEAST_STEPS = 12;

    private SeamAuto() {}

    /** The values that fit, or null when the pictures don't say it clearly. The camera is left on some other setting. */
    static Seam.Values find(Seam.Values from, Look look) throws IOException {
        Seam.Values first = new Seam.Values(from.distance, FAR_APART, from.y);
        SeamMatch.Result one = measure(first, look);
        if (one == null) {
            return null;
        }
        int closer = (int) Math.round((one.apart - SECOND_APART) / Seam.COLUMNS_PER_STEP);
        int up = (int) Math.round(one.lower / Seam.ROWS_PER_STEP);
        if (closer < LEAST_STEPS) {
            return null;
        }
        Seam.Values second = new Seam.Values(from.distance, FAR_APART + closer, from.y + up);
        SeamMatch.Result two = measure(second, look);
        if (two == null) {
            return null;
        }
        double columns = (one.apart - two.apart) / closer;
        // The second look has to show what the first one promised: otherwise one of them saw something else.
        if (columns < 0.7 * Seam.COLUMNS_PER_STEP || columns > 1.3 * Seam.COLUMNS_PER_STEP
                || Math.abs(two.lower) > 4 + 0.25 * Math.abs(one.lower)) {
            return null;
        }
        return new Seam.Values(from.distance, second.x + (int) Math.round(two.apart / columns),
                second.y + (int) Math.round(two.lower / Seam.ROWS_PER_STEP));
    }

    private static SeamMatch.Result measure(Seam.Values at, Look look) throws IOException {
        // A second try, because somebody may just walk through.
        for (int i = 0; i < 2; i++) {
            Strip s = look.at(at);
            SeamMatch.Result r = SeamMatch.find(s.grey, s.width, s.height);
            if (r.sure()) {
                return r;
            }
        }
        return null;
    }
}
