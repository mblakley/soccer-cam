package org.soccercam.livesender;

import java.util.Arrays;

/**
 * Turns a part of a 180 degree panorama, such as a Reolink Duo 3's picture, into what a normal
 * camera would see: straight lines stay straight. The panorama's columns and rows are taken as equal
 * steps of angle, sideways and up-down. This is the model and the rotation order of
 * video_grouper/inference/cylindrical_view.py (full perspective view); the shader in CutOut does the
 * same sums as {@link #source}.
 *
 * <p>A flat picture can't be much wider than 80 degrees here: the 16:9 view would be higher than the panorama, and towards
 * 180 degrees its ends would be stretched without limit. Wider than that the view is therefore bent sideways (the "Panini"
 * projection): upright lines stay upright, the touchlines curve, but less than in the panorama. Where the view is higher than
 * the panorama it has a bar above and below.
 *
 * <p>Directions are x right, y down, z forward. Angles are in radians.
 */
final class Dewarp {
    /** render_src_hfov_deg in video_grouper/pipeline/steps/render.py: the panorama's width. */
    private static final double PICTURE_ACROSS = Math.PI;
    /** How far the camera looks down, in degrees: the default rotation of Pose in camera_model.py (-0.35). */
    static final int TILT = 20;
    static final int MAX_TILT = 35;
    /** The closest view is this wide: about the camera's own pixels, as without straightening. */
    private static final double CLOSEST = Math.toRadians(45);
    /** Points along each side of the view that are checked to be inside the picture. */
    private static final int SIDE = 17;
    private static final double SPARE = Math.toRadians(0.05);
    private static final int STEPS = 18;
    /** The widest view of all: nearly the whole panorama. The last degrees are missing above the horizon. */
    private static final double WHOLE = Math.toRadians(176);
    /** How much the widest views are bent: 0 is flat, and the more, the closer to a cylinder. */
    private static final double BEND = 2;
    /** The part of the way out over which the view goes from flat to bent: soon, so that the bars come late. */
    private static final double BENDING = 0.35;

    /** What the shader needs for one picture. */
    static final class View {
        /** How wide the view is, as an angle. */
        final double across;
        /** Where its middle looks: right of the camera's middle, and below level. */
        final double yaw;
        final double down;
        /** Half the view's width and height at distance 1, and how far its middle is moved down there. */
        final double halfX;
        final double halfY;
        final double shift;
        /** 0 for a flat view. */
        final double bend;
        /** Between these the view shows the picture, from -1 (its top) to 1; above and below are bars. */
        double top = -1;
        double bottom = 1;
        /** From the view's directions to the camera's, column after column. */
        final float[] turn = new float[9];

        private View(double across, double yaw, double down, double tilt, double halfX, double halfY) {
            this(across, yaw, down, tilt, halfX, halfY, 0, 0);
        }

        private View(double across, double yaw, double down, double tilt, double halfX, double halfY, double shift, double bend) {
            this.across = across;
            this.yaw = yaw;
            this.down = down;
            this.halfX = halfX;
            this.halfY = halfY;
            this.shift = shift;
            this.bend = bend;
            double[] to = turn(down, yaw, tilt);
            for (int i = 0; i < turn.length; i++) {
                turn[i] = (float) to[i];
            }
        }
    }

    private final double pictureUpDown;
    private final double shape;
    private final double widest;
    private final double narrowest;
    /** The widest view that fits between the picture's top and bottom. */
    final double most;
    /** What `middles` found last, and for what. */
    private double[] reach;
    private double[] reachOf;
    private double[] reachOn;

    /** True for a picture this class knows how to read: two lenses side by side, far wider than high. */
    static boolean applies(int width, int height) {
        return width >= 3 * height;
    }

    Dewarp(int pictureWidth, int pictureHeight, int outWidth, int outHeight) {
        pictureUpDown = PICTURE_ACROSS * pictureHeight / pictureWidth;
        shape = (double) outHeight / outWidth;
        ViewPath sizes = new ViewPath(pictureWidth, pictureHeight, outWidth, outHeight);
        widest = sizes.widest;
        narrowest = sizes.narrowest;
        most = 2 * Math.atan(Math.tan(pictureUpDown / 2) / shape);
    }

    /**
     * The view for ViewPath's box: it looks at the same point of the camera's picture and zooms as far.
     * Where that would show something outside the picture, it moves up, down or towards the middle, and
     * if no place fits, it gets narrower. `tiltDegrees` is how far the camera looks down.
     */
    View view(ViewPath.Box box, double tiltDegrees) {
        double tilt = Math.toRadians(tiltDegrees);
        double part = widest > narrowest ? (box.right - box.left - narrowest) / (widest - narrowest) : 1;
        double closest = Math.min(CLOSEST, most);
        double wanted = closest + Math.max(0, Math.min(1, part)) * (most - closest);

        // The asked point as a direction from the camera, then as seen from level ground.
        double[] asked = asked((box.left + box.right) / 2, (box.top + box.bottom) / 2, tilt);
        double yaw = asked[0];
        double down = asked[1];

        View view = fit(wanted, yaw, down, tilt);
        if (view != null) {
            return view;
        }
        double fits = Math.toRadians(1);
        double not = wanted;
        for (int i = 0; i < STEPS; i++) {
            double middle = (fits + not) / 2;
            if (fit(middle, yaw, down, tilt) != null) {
                fits = middle;
            } else {
                not = middle;
            }
        }
        return fit(fits, yaw, down, tilt);
    }

    /**
     * The same, but staying on the field as {@link ViewPath#middles} says, and showing something above or below it only where the view
     * is higher than the field. `on` is the field's left, top, right and bottom in the picture, or null. A box wider than
     * ViewPath's `widest` gives a bent view, which also gets narrower to end with the field.
     */
    View view(ViewPath.Box box, double tiltDegrees, double[] on) {
        double out = widest < 1 ? (box.right - box.left - widest) / (1 - widest) : 0;
        if (out <= 1e-9) {
            return flat(box, tiltDegrees, on);
        }
        // From the widest flat view at this place, everything changes evenly on the way out: nothing jumps.
        double middle = (box.left + box.right) / 2;
        double low = (box.top + box.bottom) / 2;
        View from = flat(new ViewPath.Box(middle - widest / 2, low - 0.5, middle + widest / 2, low + 0.5), tiltDegrees, on);
        double tilt = Math.toRadians(tiltDegrees);
        double bent = Math.min(1, out / BENDING);
        // Half as far down as the camera: the horizon stays nearly level, and the ends of the field don't hang.
        double down = from.down + (tilt / 2 - from.down) * bent;
        View view = bent(from.across + (WHOLE - from.across) * Math.min(1, out), from.yaw, down, BEND * bent, tilt);
        for (int i = 0; on != null && i < STEPS; i++) {
            double[] seen = seen(view);
            double wider = (seen[2] - seen[0]) / (on[2] - on[0]);
            double across = wider > 1 ? Math.max(Math.min(from.across, view.across), view.across * Math.max(0.8, 1 / wider)) : view.across;
            double off = across(seen, on);
            if (Math.abs(off) < 0.0005 && view.across - across < 0.001) {
                break;
            }
            view = bent(across, view.yaw + off * PICTURE_ACROSS, down, view.bend, tilt);
        }
        return view;
    }

    /**
     * For {@link ViewPath.Reach}: from where to where the middle of a box of this width goes until the view stands still, at the
     * end of the picture or of the field. Kept until something changes: it takes as long as drawing some views.
     */
    double[] middles(double width, double y, double tiltDegrees, double[] on) {
        double[] now = {width, y, tiltDegrees};
        if (!Arrays.equals(now, reachOf) || !Arrays.equals(on, reachOn)) {
            double[] ends = new double[2];
            for (int end = 0; end < 2; end++) {
                double at = end;
                // A view asked for beside the field comes out closer than one at its end, so come back step by step.
                for (int i = 0; i < (on == null ? 1 : 8); i++) {
                    double next = asking(view(new ViewPath.Box(at - width / 2, y - width, at + width / 2, y + width), tiltDegrees, on).yaw,
                            y, Math.toRadians(tiltDegrees));
                    boolean there = Math.abs(next - at) < 0.0005;
                    at = next;
                    if (there) {
                        break;
                    }
                }
                ends[end] = at;
            }
            reachOf = now;
            reachOn = on == null ? null : on.clone();
            reach = ends;
        }
        return reach;
    }

    /** The place at this height in the picture that lies `yaw` to the right, seen from level ground. */
    private double asking(double yaw, double y, double tilt) {
        double low = 0;
        double high = 1;
        for (int i = 0; i < STEPS; i++) {
            double middle = (low + high) / 2;
            if (asked(middle, y, tilt)[0] < yaw) {
                low = middle;
            } else {
                high = middle;
            }
        }
        return (low + high) / 2;
    }

    /** A point of the camera's picture as seen from level ground: how far to the right, and how far down. */
    private double[] asked(double x, double y, double tilt) {
        double az = (x - 0.5) * PICTURE_ACROSS;
        double el = (y - 0.5) * pictureUpDown;
        double[] level = aboutX(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az), tilt);
        return new double[] {Math.atan2(level[0], level[2]), Math.atan2(level[1], Math.hypot(level[0], level[2]))};
    }

    /** The bent view of this width nearest to the asked place, with its bars. */
    private View bent(double across, double yaw, double down, double bend, double tilt) {
        View view = framed(across, yaw, down, bend, tilt);
        // Past an end of the picture: turn back towards the middle, and if that is not enough, get narrower.
        for (int way = 0; way < 2 && past(view); way++) {
            double fits = 0;
            double not = 1;
            for (int i = 0; i < STEPS; i++) {
                double part = (fits + not) / 2;
                if (past(framed(way == 0 ? across : across * part, way == 0 ? yaw * part : 0, down, bend, tilt))) {
                    not = part;
                } else {
                    fits = part;
                }
            }
            view = framed(way == 0 ? across : across * fits, way == 0 ? yaw * fits : 0, down, bend, tilt);
        }
        return view;
    }

    /** True when the picture part of a bent view looks past the left or right end of the camera's picture. */
    private static boolean past(View view) {
        for (int side = -1; side <= 1; side += 2) {
            for (double y : new double[] {view.top, (view.top + view.bottom) / 2, view.bottom}) {
                double[] d = ray(view, side, y);
                if (d[2] <= 0.002 * Math.abs(d[0])) {
                    return true;
                }
            }
        }
        return false;
    }

    /** A bent view with straight bars, just large enough that nothing from above or below the camera's picture shows. */
    private View framed(double across, double yaw, double down, double bend, double tilt) {
        double halfX = (bend + 1) * Math.sin(across / 2) / (bend + Math.cos(across / 2));
        double halfY = halfX * shape;
        // In this one a height of 1 is the distance 1, to find the picture's edges with.
        View plain = new View(across, yaw, down, tilt, halfX, 1, 0, bend);
        double edge = Math.tan(pictureUpDown / 2 - SPARE);
        double top = -3;
        double bottom = 3;
        for (int i = 0; i < SIDE; i++) {
            double x = 2.0 * i / (SIDE - 1) - 1;
            for (int side = -1; side <= 1; side += 2) {
                double in = 0;
                double beyond = 3;
                for (int step = 0; step < STEPS; step++) {
                    double y = (in + beyond) / 2;
                    double[] d = ray(plain, x, side * y);
                    if (side * d[1] <= edge * Math.sqrt(d[0] * d[0] + d[2] * d[2])) {
                        in = y;
                    } else {
                        beyond = y;
                    }
                }
                top = side < 0 ? Math.max(top, -in) : top;
                bottom = side > 0 ? Math.min(bottom, in) : bottom;
            }
        }
        // As far down as the flat view where there is room, otherwise the same bar above and below.
        double least = top + halfY;
        double most = bottom - halfY;
        double shift = least > most ? (least + most) / 2 : Math.max(least, Math.min(most, 0));
        View view = new View(across, yaw, down, tilt, halfX, halfY, shift, bend);
        view.top = Math.max(-1, (top - shift) / halfY);
        view.bottom = Math.min(1, (bottom - shift) / halfY);
        return view;
    }

    private View flat(ViewPath.Box box, double tiltDegrees, double[] on) {
        View view = view(box, tiltDegrees);
        if (on == null) {
            return view;
        }
        double tilt = Math.toRadians(tiltDegrees);
        for (int i = 0; i < STEPS; i++) {
            double[] seen = seen(view);
            double across = across(seen, on);
            double off = off(seen[1], seen[3], on[1], on[3]);
            if (Math.abs(across) < 1e-6 && Math.abs(off) < 1e-6) {
                // It is there. This runs for every picture, and each round takes as long as finding the view.
                break;
            }
            double yaw = view.yaw + across * PICTURE_ACROSS;
            double down = view.down + off * pictureUpDown;
            View next = fit(view.across, yaw, down, tilt);
            if (next == null) {
                break;
            }
            view = next;
        }
        return view;
    }

    /** How far to move what is seen sideways, so that its middle is where it may be on the field. */
    private double across(double[] seen, double[] on) {
        double[] middles = ViewPath.middles(on, seen[2] - seen[0], widest);
        double middle = (seen[0] + seen[2]) / 2;
        return off(middle, middle, middles[0], middles[1]);
    }

    /** How far to move what is seen from `low` to `high` so that it lies in the field, or on its middle when it is larger. */
    private static double off(double low, double high, double from, double to) {
        if (high - low >= to - from) {
            return (from + to - low - high) / 2;
        }
        return low < from ? from - low : high > to ? to - high : 0;
    }

    /** Left, top, right and bottom of what the view takes from the picture. Bars take nothing. */
    double[] seen(View view) {
        double[] all = {1, 1, 0, 0};
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            double y = view.top + (view.bottom - view.top) * (s + 1) / 2;
            for (double[] at : new double[][] {source(view, s, view.top), source(view, s, view.bottom), source(view, -1, y),
                    source(view, 1, y)}) {
                all[0] = Math.min(all[0], at[0]);
                all[1] = Math.min(all[1], at[1]);
                all[2] = Math.max(all[2], at[0]);
                all[3] = Math.max(all[3], at[1]);
            }
        }
        return all;
    }

    /** The view of this width nearest to the asked place, or null if it is too wide to fit there. */
    private View fit(double across, double yaw, double down, double tilt) {
        double halfX = Math.tan(across / 2);
        double halfY = halfX * shape;
        double pitch = pitch(halfX, halfY, yaw, down, tilt);
        if (Double.isNaN(pitch)) {
            return null;
        }
        if (beside(halfX, halfY, yaw, pitch, tilt)) {
            // Past an end of the picture: turn back towards the middle, which only makes more room.
            double fits = 0;
            double not = yaw;
            for (int i = 0; i < STEPS; i++) {
                double middle = (fits + not) / 2;
                double p = pitch(halfX, halfY, middle, down, tilt);
                if (!Double.isNaN(p) && !beside(halfX, halfY, middle, p, tilt)) {
                    fits = middle;
                } else {
                    not = middle;
                }
            }
            yaw = fits;
            pitch = pitch(halfX, halfY, yaw, down, tilt);
            if (Double.isNaN(pitch) || beside(halfX, halfY, yaw, pitch, tilt)) {
                return null;
            }
        }
        return new View(across, yaw, pitch, tilt, halfX, halfY);
    }

    /** The pitch nearest to `down` at which neither the top nor the bottom leaves the picture, or NaN. */
    private double pitch(double halfX, double halfY, double yaw, double down, double tilt) {
        double edge = Math.tan(pictureUpDown / 2 - SPARE);
        double range = Math.toRadians(60);
        double high = range;
        double low = -range;
        // Looking further down brings the whole view down: find the least and the most that fit.
        for (int i = 0; i < STEPS; i++) {
            double middle = (low + high) / 2;
            if (reach(halfX, halfY, yaw, middle, tilt, -1) <= edge) {
                high = middle;
            } else {
                low = middle;
            }
        }
        double least = high;
        low = -range;
        high = range;
        for (int i = 0; i < STEPS; i++) {
            double middle = (low + high) / 2;
            if (reach(halfX, halfY, yaw, middle, tilt, 1) <= edge) {
                low = middle;
            } else {
                high = middle;
            }
        }
        double most = low;
        return least > most ? Double.NaN : Math.max(least, Math.min(most, down));
    }

    /** How far the view reaches up (side -1) or down (side 1), as the tangent of the camera's angle. */
    private static double reach(double halfX, double halfY, double yaw, double down, double tilt, int side) {
        double far = -Double.MAX_VALUE;
        double[] turn = turn(down, yaw, tilt);
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            // The top or bottom side, and one point of each upright side: its highest and lowest are its ends.
            double[] d = turned(turn, s * halfX, side * halfY);
            far = Math.max(far, side * d[1] / Math.sqrt(d[0] * d[0] + d[2] * d[2]));
        }
        return far;
    }

    /** True when a side of the view looks past the left or right end of the picture. */
    private static boolean beside(double halfX, double halfY, double yaw, double down, double tilt) {
        double[] turn = turn(down, yaw, tilt);
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            for (int side = -1; side <= 1; side += 2) {
                double[] d = turned(turn, side * halfX, s * halfY);
                if (d[2] <= 0.002 * Math.abs(d[0])) {
                    return true;
                }
            }
        }
        return false;
    }

    /**
     * Where in the camera's picture a point of the view comes from, as parts of the picture from the
     * left and from the top. `x` and `y` are from -1 to 1 across the view, y downwards.
     */
    double[] source(View view, double x, double y) {
        double[] d = ray(view, x, y);
        double az = Math.atan2(d[0], d[2]);
        double el = Math.atan2(d[1], Math.hypot(d[0], d[2]));
        return new double[] {az / PICTURE_ACROSS + 0.5, el / pictureUpDown + 0.5};
    }

    /** The direction, as the camera has it, of a point of the view. */
    private static double[] ray(View view, double x, double y) {
        double u = x * view.halfX;
        double b = view.bend;
        // Sideways the view is a cylinder seen from `b` behind its middle; c is the cosine of the angle there.
        double k = u * u / ((b + 1) * (b + 1));
        double c = (Math.sqrt(Math.max(0, k * k * b * b - (k + 1) * (k * b * b - 1))) - k * b) / (k + 1);
        double scale = (b + c) / (b + 1);
        double right = u * scale;
        double low = (y * view.halfY + view.shift) * scale;
        float[] t = view.turn;
        return new double[] {t[0] * right + t[3] * low + t[6] * c, t[1] * right + t[4] * low + t[7] * c,
                t[2] * right + t[5] * low + t[8] * c};
    }

    /** The view with its middle at a given place, whether it fits or not: for the checks. Degrees. */
    View place(double across, double yaw, double down, double tilt) {
        double halfX = Math.tan(Math.toRadians(across) / 2);
        return new View(Math.toRadians(across), Math.toRadians(yaw), Math.toRadians(down), Math.toRadians(tilt), halfX,
                halfX * shape);
    }

    /**
     * From a direction of the view to a direction of the camera: pitch it, turn it, then tilt with the camera. Three columns of three.
     * Worked out once for all points of a view, because sines and cosines are slow on a phone.
     */
    private static double[] turn(double down, double yaw, double tilt) {
        double cd = Math.cos(down);
        double sd = Math.sin(down);
        double cy = Math.cos(yaw);
        double sy = Math.sin(yaw);
        double ct = Math.cos(tilt);
        double st = Math.sin(tilt);
        return new double[] {cy, st * sy, -ct * sy, -sy * sd, ct * cd + st * cy * sd, st * cd - ct * cy * sd, sy * cd,
                ct * sd - st * cy * cd, st * sd + ct * cy * cd};
    }

    /** The point `x`, `y` at distance 1, turned. */
    private static double[] turned(double[] turn, double x, double y) {
        return new double[] {turn[0] * x + turn[3] * y + turn[6], turn[1] * x + turn[4] * y + turn[7],
                turn[2] * x + turn[5] * y + turn[8]};
    }

    /** Turns a direction so that straight ahead ends up `down` lower. */
    private static double[] aboutX(double x, double y, double z, double down) {
        double c = Math.cos(down);
        double s = Math.sin(down);
        return new double[] {x, c * y + s * z, -s * y + c * z};
    }
}
