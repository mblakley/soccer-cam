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
 * to follow. Arguments: file, pictures a second, and optionally a field mask of the same size.
 */
final class FollowGame {
    public static void main(String[] args) throws Exception {
        int width = 480;
        int height = 135;
        double rate = Double.parseDouble(args[1]);
        boolean[] field = null;
        if (args.length > 2) {
            byte[] mask = Files.readAllBytes(Path.of(args[2]));
            field = new boolean[width * height];
            for (int i = 0; i < field.length; i++) {
                field[i] = mask[i] != 0;
            }
        }
        PlayFinder finder = new PlayFinder(width, height, 0.5, field);
        ViewPath path = new ViewPath(7680, 2160, 1920, 1080);
        StringBuilder out = new StringBuilder("seconds,left,right,sure\n");
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(args[0])), 1 << 20))) {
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
                path.lookAt(finder.goal(), 0.5, 0);
                out.append(String.format(Locale.ROOT, "%.3f,%.4f,%.4f,%d%n", time / 1000.0, box.left, box.right, finder.sure() ? 1 : 0));
            }
        }
        System.out.print(out);
    }
}
