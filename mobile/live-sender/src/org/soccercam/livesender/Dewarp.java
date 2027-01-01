package org.soccercam.livesender;

/**
 * Turns a part of a 180 degree panorama, such as a Reolink Duo 3's picture, into what a normal
 * camera would see: straight lines stay straight. The panorama's columns and rows are taken as equal
 * steps of angle, sideways and up-down. This is the model and the rotation order of
 * video_grouper/inference/cylindrical_view.py (full perspective view); the shader in CutOut does the
 * same sums as {@link #source}.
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

    /** What the shader needs for one picture. */
    static final class View {
        /** How wide the view is, as an angle. */
        final double across;
        /** Where its middle looks: right of the camera's middle, and below level. */
        final double yaw;
        final double down;
        /** Half the view's width and height at distance 1. */
        final double halfX;
        final double halfY;
        /** From the view's directions to the camera's, column after column. */
        final float[] turn = new float[9];
        private final double tilt;

        private View(double across, double yaw, double down, double tilt, double halfX, double halfY) {
            this.across = across;
            this.yaw = yaw;
            this.down = down;
            this.tilt = tilt;
            this.halfX = halfX;
            this.halfY = halfY;
            for (int column = 0; column < 3; column++) {
                double[] to = turned(column == 0 ? 1 : 0, column == 1 ? 1 : 0, column == 2 ? 1 : 0, down, yaw, tilt);
                for (int row = 0; row < 3; row++) {
                    turn[column * 3 + row] = (float) to[row];
                }
            }
        }
    }

    private final double pictureUpDown;
    private final double shape;
    private final double widest;
    private final double narrowest;
    /** The widest view that fits between the picture's top and bottom. */
    final double most;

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
        double az = ((box.left + box.right) / 2 - 0.5) * PICTURE_ACROSS;
        double el = ((box.top + box.bottom) / 2 - 0.5) * pictureUpDown;
        double[] level = aboutX(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az), tilt);
        double yaw = Math.atan2(level[0], level[2]);
        double down = Math.atan2(level[1], Math.hypot(level[0], level[2]));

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
     * The same, but showing nothing left or right of the field, and above or below it only where the view is higher than the
     * field. It gets narrower for that, down to the closest view; one still wider than the field is centred on it. `on` is the
     * field's left, top, right and bottom in the picture, or null.
     */
    View view(ViewPath.Box box, double tiltDegrees, double[] on) {
        View view = view(box, tiltDegrees);
        if (on == null) {
            return view;
        }
        double tilt = Math.toRadians(tiltDegrees);
        double closest = Math.min(CLOSEST, most);
        for (int i = 0; i < STEPS; i++) {
            double[] seen = seen(view);
            double across = view.across;
            if (seen[2] - seen[0] > on[2] - on[0] + 0.001) {
                across = Math.max(closest, across * Math.max(0.8, (on[2] - on[0]) / (seen[2] - seen[0])));
            }
            double yaw = view.yaw + off(seen[0], seen[2], on[0], on[2]) * PICTURE_ACROSS;
            double down = view.down + off(seen[1], seen[3], on[1], on[3]) * pictureUpDown;
            View next = fit(across, yaw, down, tilt);
            if (next == null) {
                break;
            }
            view = next;
        }
        return view;
    }

    /** How far to move what is seen from `low` to `high` so that it lies in the field, or on its middle when it is larger. */
    private static double off(double low, double high, double from, double to) {
        if (high - low >= to - from) {
            return (from + to - low - high) / 2;
        }
        return low < from ? from - low : high > to ? to - high : 0;
    }

    /** Left, top, right and bottom of what the view takes from the picture. */
    double[] seen(View view) {
        double[] all = {1, 1, 0, 0};
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            for (double[] at : new double[][] {source(view, s, -1), source(view, s, 1), source(view, -1, s), source(view, 1, s)}) {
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
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            // The top or bottom side, and one point of each upright side: its highest and lowest are its ends.
            double[] d = turned(s * halfX, side * halfY, 1, down, yaw, tilt);
            far = Math.max(far, side * d[1] / Math.hypot(d[0], d[2]));
        }
        return far;
    }

    /** True when a side of the view looks past the left or right end of the picture. */
    private static boolean beside(double halfX, double halfY, double yaw, double down, double tilt) {
        for (int i = 0; i < SIDE; i++) {
            double s = 2.0 * i / (SIDE - 1) - 1;
            for (int side = -1; side <= 1; side += 2) {
                double[] d = turned(side * halfX, s * halfY, 1, down, yaw, tilt);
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
        double[] d = turned(x * view.halfX, y * view.halfY, 1, view.down, view.yaw, view.tilt);
        double az = Math.atan2(d[0], d[2]);
        double el = Math.atan2(d[1], Math.hypot(d[0], d[2]));
        return new double[] {az / PICTURE_ACROSS + 0.5, el / pictureUpDown + 0.5};
    }

    /** The view with its middle at a given place, whether it fits or not: for the checks. Degrees. */
    View place(double across, double yaw, double down, double tilt) {
        double halfX = Math.tan(Math.toRadians(across) / 2);
        return new View(Math.toRadians(across), Math.toRadians(yaw), Math.toRadians(down), Math.toRadians(tilt), halfX,
                halfX * shape);
    }

    /** A direction of the view as a direction of the camera: pitch it, turn it, then tilt with the camera. */
    private static double[] turned(double x, double y, double z, double down, double yaw, double tilt) {
        double[] p = aboutX(x, y, z, down);
        double c = Math.cos(yaw);
        double s = Math.sin(yaw);
        return aboutX(c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2], -tilt);
    }

    /** Turns a direction so that straight ahead ends up `down` lower. */
    private static double[] aboutX(double x, double y, double z, double down) {
        double c = Math.cos(down);
        double s = Math.sin(down);
        return new double[] {x, c * y + s * z, -s * y + c * z};
    }
}
