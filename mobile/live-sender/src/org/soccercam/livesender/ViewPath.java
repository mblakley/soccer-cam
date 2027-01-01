package org.soccercam.livesender;

/**
 * The part of the camera's picture that viewers see. It moves smoothly towards where it is asked
 * to look and never leaves the picture. All positions are parts of the picture, from 0 to 1.
 */
final class ViewPath {
    /** The view reaches most of the way to its goal in about this time. */
    static final double SETTLE_MS = 600;
    /** Slower when the app points the view itself: calmer to watch. */
    static final double FOLLOW_SETTLE_MS = 2_500;
    /** Fastest pan, in picture widths a second, so that a wrong goal can't throw the view across the field. */
    private static final double MAX_SPEED = 0.25;

    private volatile double settleMs;
    private final double shape;
    final double widest;
    final double narrowest;
    private volatile double goalX = 0.5;
    private volatile double goalY = 0.5;
    private volatile double goalWidth;
    /** Left, top, right and bottom that the view stays within, or null for the whole picture. */
    private volatile double[] within;
    private volatile double x = 0.5;
    private volatile double y = 0.5;
    private volatile double width;
    private long last = -1;

    /** left, top, right and bottom of the view. */
    static final class Box {
        final double left;
        final double top;
        final double right;
        final double bottom;

        Box(double left, double top, double right, double bottom) {
            this.left = left;
            this.top = top;
            this.right = right;
            this.bottom = bottom;
        }
    }

    ViewPath(int pictureWidth, int pictureHeight, int outWidth, int outHeight) {
        this(pictureWidth, pictureHeight, outWidth, outHeight, SETTLE_MS);
    }

    ViewPath(int pictureWidth, int pictureHeight, int outWidth, int outHeight, double settleMs) {
        this.settleMs = settleMs;
        // Height of the view as a part of the picture's height, for each part of its width.
        shape = (double) pictureWidth / pictureHeight * outHeight / outWidth;
        widest = Math.min(1, 1 / shape);
        narrowest = Math.min(widest, 0.25);
        goalWidth = widest;
        width = widest;
    }

    /** How long a move takes from now on. */
    void settle(double ms) {
        settleMs = ms;
    }

    /** Asks the view to look at a point. Zoom 0 is the widest view and 1 the closest. */
    void lookAt(double toX, double toY, double zoom) {
        if (Double.isNaN(toX + toY + zoom)) {
            return;
        }
        goalX = clamp(toX, 0, 1);
        goalY = clamp(toY, 0, 1);
        goalWidth = widest + (narrowest - widest) * clamp(zoom, 0, 1);
    }

    /** Keeps the view on this part of the picture, the marked field, or frees it with null. */
    void within(double[] bounds) {
        within = bounds;
    }

    double[] within() {
        return within;
    }

    /** Where the view is now, as what `lookAt` takes: across, down and zoom. It may still be on the way to its goal. */
    double[] here() {
        return new double[] {x, y, widest == narrowest ? 0 : clamp((widest - width) / (widest - narrowest), 0, 1)};
    }

    /** Puts the view where it was asked to look at once, without moving there: for a view that takes over from another. */
    void jump() {
        double[] on = within;
        width = on == null ? goalWidth : Math.max(narrowest, Math.min(goalWidth, on[2] - on[0]));
        x = held(goalX, width, on, 0);
        y = held(goalY, width * shape, on, 1);
    }

    /** The view for a picture at this time. Times that stand still or go back don't move it. */
    Box at(long timeMs) {
        double dt = last < 0 ? 0 : Math.max(0, Math.min(500, timeMs - last));
        last = Math.max(last, timeMs);
        double share = 1 - Math.exp(-dt / settleMs);
        double limit = MAX_SPEED * dt / 1000;
        double[] on = within;
        double wanted = on == null ? goalWidth : Math.max(narrowest, Math.min(goalWidth, on[2] - on[0]));
        width += clamp((wanted - width) * share, -limit, limit);
        if (on != null) {
            // At once: nothing beside the field is shown, not even on the way.
            width = Math.min(width, Math.max(narrowest, on[2] - on[0]));
        }
        double height = width * shape;
        x += clamp((held(goalX, width, on, 0) - x) * share, -limit, limit);
        y += clamp((held(goalY, height, on, 1) - y) * share, -limit, limit);
        x = on == null ? clamp(x, width / 2, 1 - width / 2) : held(x, width, on, 0);
        y = on == null ? clamp(y, height / 2, 1 - height / 2) : held(y, height, on, 1);
        return new Box(x - width / 2, y - height / 2, x + width / 2, y + height / 2);
    }

    /**
     * The middle of a view of this size nearest to `at` that stays on the field and in the picture; on the field's middle when it
     * is larger than the field. `way` is 0 across and 1 up and down.
     */
    private static double held(double at, double size, double[] on, int way) {
        if (on != null) {
            at = clamp(at, on[way] + size / 2, on[way + 2] - size / 2);
        }
        return clamp(at, size / 2, 1 - size / 2);
    }

    private static double clamp(double v, double low, double high) {
        return low > high ? (low + high) / 2 : Math.max(low, Math.min(high, v));
    }
}
