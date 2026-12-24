package org.soccercam.livesender;

/** Reads the picture's width and height from an H.264 or H.265 sequence header. */
final class PictureSize {
    final int width;
    final int height;

    private PictureSize(int width, int height) {
        this.width = width;
        this.height = height;
    }

    static PictureSize of(byte[] sps, boolean hevc) {
        Bits b = new Bits(sps, hevc ? 2 : 1);
        return hevc ? hevc(b) : avc(b);
    }

    private static PictureSize hevc(Bits b) {
        b.skip(4);
        int layers = b.read(3);
        b.skip(1 + 96);
        boolean[] profile = new boolean[layers];
        boolean[] level = new boolean[layers];
        for (int i = 0; i < layers; i++) {
            profile[i] = b.read(1) == 1;
            level[i] = b.read(1) == 1;
        }
        if (layers > 0) {
            b.skip(2 * (8 - layers));
        }
        for (int i = 0; i < layers; i++) {
            b.skip((profile[i] ? 88 : 0) + (level[i] ? 8 : 0));
        }
        b.exp();
        if (b.exp() == 3) {
            b.skip(1);
        }
        return new PictureSize(b.exp(), b.exp());
    }

    private static PictureSize avc(Bits b) {
        int profile = b.read(8);
        b.skip(16);
        b.exp();
        if (profile == 100 || profile == 110 || profile == 122 || profile == 244) {
            if (b.exp() == 3) {
                b.skip(1);
            }
            b.exp();
            b.exp();
            b.skip(1);
            if (b.read(1) == 1) {
                throw new IllegalArgumentException("Unusual H.264 stream");
            }
        }
        b.exp();
        int order = b.exp();
        if (order == 0) {
            b.exp();
        } else if (order == 1) {
            b.skip(1);
            b.exp();
            b.exp();
            for (int n = b.exp(); n > 0; n--) {
                b.exp();
            }
        }
        b.exp();
        b.skip(1);
        int width = (b.exp() + 1) * 16;
        int rows = b.exp() + 1;
        boolean frames = b.read(1) == 1;
        int height = rows * 16 * (frames ? 1 : 2);
        if (!frames) {
            b.skip(1);
        }
        b.skip(1);
        if (b.read(1) == 1) {
            width -= 2 * (b.exp() + b.exp());
            height -= (frames ? 2 : 4) * (b.exp() + b.exp());
        }
        return new PictureSize(width, height);
    }

    private static final class Bits {
        private final byte[] data;
        private int at;

        Bits(byte[] nal, int from) {
            // Drop the bytes that were added to keep start codes out of the data.
            java.io.ByteArrayOutputStream clean = new java.io.ByteArrayOutputStream();
            for (int i = from; i < nal.length; i++) {
                if (i >= from + 2 && nal[i] == 3 && nal[i - 1] == 0 && nal[i - 2] == 0) {
                    continue;
                }
                clean.write(nal[i]);
            }
            data = clean.toByteArray();
        }

        int read(int count) {
            int value = 0;
            for (int i = 0; i < count; i++, at++) {
                value = value << 1 | (data[at >> 3] >> (7 - (at & 7)) & 1);
            }
            return value;
        }

        void skip(int count) {
            at += count;
        }

        int exp() {
            int zeros = 0;
            while (read(1) == 0) {
                if (++zeros > 31) {
                    throw new IllegalArgumentException("Bad video header");
                }
            }
            return (1 << zeros) - 1 + read(zeros);
        }
    }
}
