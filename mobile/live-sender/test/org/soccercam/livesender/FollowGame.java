package org.soccercam.livesender;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

/**
 * Runs the follower over a recorded game, as the phone would. Reads small grey pictures (480x135, one
 * byte a pixel) and prints for each: seconds, left and right edge of the view, 1 when it had something
 * to follow. Arguments: file (or - for standard input), pictures a second, a field mask of the same
 * size (or -, or six: and the six points of Outline), and any settings to change, such as
 * memoryMs=3000, or view=0.4 for a closer picture.
 */
final class FollowGame {
    public static void main(String[] args) throws Exception {
        int width = 480;
        int height = 135;
        double rate = Double.parseDouble(args[1]);
        boolean[] field = null;
        if (args.length > 2 && !args[2].equals("-")) {
            if (args[2].startsWith("six:")) {
                String[] n = args[2].substring(4).split(",");
                double[][] points = new double[n.length / 2][];
                for (int i = 0; i < points.length; i++) {
                    points[i] = new double[] {Double.parseDouble(n[2 * i]), Double.parseDouble(n[2 * i + 1])};
                }
                field = Outline.field(points);
            } else {
                byte[] mask = Files.readAllBytes(Path.of(args[2]));
                field = new boolean[width * height];
                for (int i = 0; i < field.length; i++) {
                    field[i] = mask[i] != 0;
                }
            }
        }
        double settle = ViewPath.FOLLOW_SETTLE_MS;
        // How much of the width viewers see, and how much of it is searched for the play.
        double view = 0.5;
        double search = 0;
        PlayFinder.Settings settings = new PlayFinder.Settings();
        for (int i = 3; i < args.length; i++) {
            String[] pair = args[i].split("=");
            if (pair[0].equals("settleMs")) {
                settle = Double.parseDouble(pair[1]);
                continue;
            }
            if (pair[0].equals("view")) {
                view = Double.parseDouble(pair[1]);
                continue;
            }
            if (pair[0].equals("search")) {
                search = Double.parseDouble(pair[1]);
                continue;
            }
            PlayFinder.Settings.class.getDeclaredField(pair[0]).setDouble(settings, Double.parseDouble(pair[1]));
        }
        PlayFinder finder = new PlayFinder(width, height, search > 0 ? search : view, field, settings);
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080, settle);
        StringBuilder out = new StringBuilder("seconds,left,right,sure\n");
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(
                args[0].equals("-") ? System.in : Files.newInputStream(Path.of(args[0])), 1 << 20))) {
            for (long i = 0; ; i++) {
                byte[] grey = new byte[width * height];
                try {
                    in.readFully(grey);
                } catch (EOFException e) {
                    break;
                }
                long time = Math.round(i * 1000 / rate);
                finder.picture(grey, time);
                // The view that viewers get at this moment, before the new goal can have any effect.
                ViewPath.Box box = path.at(time);
                path.lookAt(finder.goal(), 0.5, (0.5 - view) / 0.25);
                out.append(String.format(Locale.ROOT, "%.3f,%.4f,%.4f,%d%n", time / 1000.0, box.left, box.right, finder.sure() ? 1 : 0));
            }
        }
        System.out.print(out);
    }
}
