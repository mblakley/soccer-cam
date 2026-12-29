package org.soccercam.livesender;

import java.nio.ByteBuffer;

/** Makes a small grey picture: each new pixel is the average of the ones it covers. */
final class Shrink {
    private Shrink() {}

    /** from: brightness, one byte a pixel, `stride` bytes a row, starting at the buffer's position. */
    static byte[] grey(ByteBuffer from, int stride, int width, int height, int toWidth, int toHeight) {
        int[] sum = new int[toWidth * toHeight];
        int[] count = new int[toWidth * toHeight];
        byte[] row = new byte[width];
        int start = from.position();
        for (int y = 0; y < height; y++) {
            from.position(start + y * stride);
            from.get(row);
            int at = y * toHeight / height * toWidth;
            for (int x = 0; x < width; x++) {
                int to = at + x * toWidth / width;
                sum[to] += row[x] & 255;
                count[to]++;
            }
        }
        from.position(start);
        byte[] grey = new byte[sum.length];
        for (int i = 0; i < grey.length; i++) {
            grey[i] = (byte) (count[i] == 0 ? 0 : (sum[i] + count[i] / 2) / count[i]);
        }
        return grey;
    }
}
