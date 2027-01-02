package org.soccercam.livesender;

import java.util.Arrays;

/**
 * The part of the camera's picture that viewers see. It moves smoothly towards where it is asked
 * to look and never leaves the picture. All positions are parts of the picture, from 0 to 1. Only zoomed out past the widest
 * view that fits, up to the picture's whole width, it reaches above and below the picture: there are bars then.
 */
final class ViewPath {
    /** The view reaches most of the way to its goal in about this time. */
    static final double SETTLE_MS = 600;
    /** Slower when the app points the view itself: calmer to watch. */
    static final double FOLLOW_SETTLE_MS = 2_500;
    /** Fastest pan, in picture widths a second, so that a wrong goal can't throw the view across the field. */
    private static final double MAX_SPEED = 0.25;

    private static final double[] WHOLE = {0, 0, 1, 1};

    private volatile double settleMs;
    private final double shape;
    /** The widest view that the picture fills. */
    final double widest;
    final double narrowest;
    private volatile double goalX = 0.5;
    private volatile double goalY = 0.5;
    private volatile double goalWidth;
    /** Left, top, right and bottom of the field that the view stays on, or null for the whole picture. */
    private volatile double[] within;
    /** The same on its way there: a field marked anew during a stream must not make the view jump. */
    private volatile double[] held;
    private volatile Reach reach;
    private volatile double x = 0.5;
    private volatile double y = 0.5;
    private volatile double width;
    private long last = -1;

    /**
     * A straightened view shows less of the picture's width than the box stands for, and less still towards its ends. This says
     * from where to where the middle of the box may go until the view really ends with the picture or the field.
     */
    interface Reach {
        double[] middles(double width, double y, double[] on);
    }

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

    /** Asks the view to look at a point. Zoom 0 is the widest view without bars, 1 the closest and -1 the picture's whole width. */
    void lookAt(double toX, double toY, double zoom) {
        if (Double.isNaN(toX + toY + zoom)) {
            return;
        }
        goalX = clamp(toX, 0, 1);
        goalY = clamp(toY, 0, 1);
        zoom = clamp(zoom, -1, 1);
        goalWidth = widest + (zoom < 0 ? 1 - widest : widest - narrowest) * -zoom;
    }

    /** Keeps the view on this part of the picture, the marked field, or frees it with null. */
    void within(double[] bounds) {
        within = bounds;
    }

    double[] within() {
        return held;
    }

    /** The camera's whole picture, in the view's shape: with black above and below a wide one. */
    Box whole() {
        return new Box(0, 0.5 - shape / 2, 1, 0.5 + shape / 2);
    }

    /** One step from the old limits to the new ones; no limits are those of the picture. */
    private void ease(double share, double limit) {
        double[] to = within;
        double[] from = held;
        if (to == from) {
            return;
        }
        double[] goal = to == null ? WHOLE : to;
        double[] next = from == null ? WHOLE.clone() : from.clone();
        boolean there = true;
        for (int i = 0; i < 4; i++) {
            next[i] += clamp((goal[i] - next[i]) * share, -limit, limit);
            there &= Math.abs(goal[i] - next[i]) < 0.002;
        }
        held = there ? to : next;
    }

    /**
     * For a view that is straightened: it may go as far across as this says, and its box past the picture's ends. What draws the
     * view keeps it in the picture then, also on the way. Null for a view that shows the box as it is.
     */
    void reach(Reach to) {
        reach = to;
    }

    /** Where the view is now, as what `lookAt` takes: across, down and zoom. It may still be on the way to its goal. */
    double[] here() {
        double room = width > widest ? 1 - widest : widest - narrowest;
        return new double[] {x, y, room <= 0 ? 0 : clamp((widest - width) / room, -1, 1)};
    }

    /** Puts the view where it was asked to look at once, without moving there: for a view that takes over from another. */
    void jump() {
        double[] on = within;
        held = on;
        width = Math.min(goalWidth, room(on));
        x = across(width, on);
        y = held(goalY, width * shape, on, 1);
    }

    /** The view for a picture at this time. Times that stand still or go back don't move it. */
    Box at(long timeMs) {
        if (last < 0) {
            held = within;
        }
        double dt = last < 0 ? 0 : Math.max(0, Math.min(500, timeMs - last));
        last = Math.max(last, timeMs);
        double share = 1 - Math.exp(-dt / settleMs);
        double limit = MAX_SPEED * dt / 1000;
        ease(share, limit);
        double[] on = held;
        double wanted = Math.min(goalWidth, room(on));
        width += clamp((wanted - width) * share, -limit, limit);
        // The last bit, which nobody sees, would take minutes, and a view that is still changing costs the phone more work.
        width = Math.abs(wanted - width) < 0.0002 ? wanted : width;
        // At once: not even on the way is more shown.
        width = Math.min(width, room(on));
        double height = width * shape;
        x += clamp((across(reach == null ? width : wanted, on) - x) * share, -limit, limit);
        y += clamp((held(goalY, height, on, 1) - y) * share, -limit, limit);
        x = reach == null ? held(x, width, on, 0) : x;
        y = on == null ? clamp(y, height / 2, 1 - height / 2) : held(y, height, on, 1);
        return new Box(x - width / 2, y - height / 2, x + width / 2, y + height / 2);
    }

    /** Where the middle of a view of this width goes, for the goal. */
    private double across(double size, double[] on) {
        Reach to = reach;
        if (to == null) {
            return held(goalX, size, on, 0);
        }
        // On the way to new limits only in steps, which the view's own move smooths: this takes longer than drawing a picture.
        boolean moving = on != null && on != within;
        double[] near = moving ? Arrays.stream(on).map(ViewPath::step).toArray() : on;
        double[] middles = to.middles(moving ? step(size) : size, goalY, near);
        return clamp(goalX, middles[0], middles[1]);
    }

    private static double step(double v) {
        return Math.round(v * 50) / 50.0;
    }

    /** How wide the view may be: with bars only as far as the field goes. */
    private double room(double[] on) {
        return on == null ? 1 : Math.max(widest, on[2] - on[0]);
    }

    /**
     * From where to where the middle of a view of this size may go across a field. On a field much wider than the widest view
     * nothing beside it shows. That would hardly leave a narrow one any room, and the view must always be able to follow the play: there
     * only its middle stays on the field. In between it goes evenly from one to the other.
     */
    static double[] middles(double[] on, double size, double widest) {
        double edge = clamp(((on[2] - on[0]) / widest - 1) * 2, 0, 1) * size / 2;
        return new double[] {on[0] + edge, on[2] - edge};
    }

    /** The middle of a view of this size nearest to `at` that stays on the field and in the picture. `way` is 0 across and 1 up and down. */
    private double held(double at, double size, double[] on, int way) {
        if (on != null) {
            double[] middles = way == 0 ? middles(on, size, widest) : new double[] {on[1] + size / 2, on[3] - size / 2};
            at = clamp(at, middles[0], middles[1]);
        }
        return clamp(at, size / 2, 1 - size / 2);
    }

    private static double clamp(double v, double low, double high) {
        return low > high ? (low + high) / 2 : Math.max(low, Math.min(high, v));
    }
}
