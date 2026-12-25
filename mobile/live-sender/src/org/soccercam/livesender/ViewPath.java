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
    private final double narrowest;
    private volatile double goalX = 0.5;
    private volatile double goalY = 0.5;
    private volatile double goalWidth;
    private double x = 0.5;
    private double y = 0.5;
    private double width;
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

    /** The view for a picture at this time. Times that stand still or go back don't move it. */
    Box at(long timeMs) {
        double dt = last < 0 ? 0 : Math.max(0, Math.min(500, timeMs - last));
        last = Math.max(last, timeMs);
        double share = 1 - Math.exp(-dt / settleMs);
        double limit = MAX_SPEED * dt / 1000;
        width += clamp((goalWidth - width) * share, -limit, limit);
        double height = width * shape;
        x += clamp((clamp(goalX, width / 2, 1 - width / 2) - x) * share, -limit, limit);
        y += clamp((clamp(goalY, height / 2, 1 - height / 2) - y) * share, -limit, limit);
        x = clamp(x, width / 2, 1 - width / 2);
        y = clamp(y, height / 2, 1 - height / 2);
        return new Box(x - width / 2, y - height / 2, x + width / 2, y + height / 2);
    }

    private static double clamp(double v, double low, double high) {
        return low > high ? (low + high) / 2 : Math.max(low, Math.min(high, v));
    }
}
