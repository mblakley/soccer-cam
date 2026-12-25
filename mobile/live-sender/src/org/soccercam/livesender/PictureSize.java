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
        b.keptPictures = b.exp();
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
        b.extrasAt = b.at;
        return new PictureSize(width, height);
    }

    /**
     * Says in an H.264 header that the pictures come in the order in which they are shown. Without it a phone's video
     * chip may hold back 16 pictures, or get stuck on them. The Reolink Duo 3's small stream leaves it out. Only
     * added where it must be true: with one earlier picture at most, no picture can use a later one.
     */
    static byte[] inOrder(byte[] sps) {
        Bits b;
        boolean details;
        try {
            b = new Bits(sps, 1);
            avc(b);
            if (b.keptPictures > 1) {
                return sps;
            }
            details = b.read(1) == 1;
            if (details) {
                skipDetails(b);
                b.extrasAt = b.at;
                if (b.read(1) == 1) {
                    return sps;
                }
            }
        } catch (RuntimeException e) {
            return sps;
        }
        StringBuilder bits = new StringBuilder();
        for (int i = 0; i < b.extrasAt; i++) {
            bits.append(b.data[i >> 3] >> (7 - (i & 7)) & 1);
        }
        if (!details) {
            // Details follow, and the first eight are left out.
            bits.append("1").append("00000000");
        }
        // The limits. Only the last two matter: 0 pictures out of order, and how many are kept.
        bits.append("1").append("1").append("1").append("1").append("000010001").append("000010001")
                .append("1").append(b.keptPictures == 0 ? "1" : "010");
        bits.append('1');
        while (bits.length() % 8 != 0) {
            bits.append('0');
        }
        java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
        out.write(sps[0]);
        int zeros = 0;
        for (int i = 0; i < bits.length(); i += 8) {
            int value = Integer.parseInt(bits.substring(i, i + 8), 2);
            if (zeros == 2 && value <= 3) {
                out.write(3);
                zeros = 0;
            }
            out.write(value);
            zeros = value == 0 ? zeros + 1 : 0;
        }
        return out.toByteArray();
    }

    /** Everything in an H.264 header's details that comes before the limits. */
    private static void skipDetails(Bits b) {
        if (b.read(1) == 1 && b.read(8) == 255) {
            b.skip(32);
        }
        if (b.read(1) == 1) {
            b.skip(1);
        }
        if (b.read(1) == 1) {
            b.skip(4);
            if (b.read(1) == 1) {
                b.skip(24);
            }
        }
        if (b.read(1) == 1) {
            b.exp();
            b.exp();
        }
        if (b.read(1) == 1) {
            b.skip(65);
        }
        boolean buffers = false;
        for (int kind = 0; kind < 2; kind++) {
            if (b.read(1) == 1) {
                buffers = true;
                int count = b.exp() + 1;
                b.skip(8);
                for (int i = 0; i < count; i++) {
                    b.exp();
                    b.exp();
                    b.skip(1);
                }
                b.skip(20);
            }
        }
        b.skip(buffers ? 2 : 1);
    }

    private static final class Bits {
        private final byte[] data;
        private int at;
        /** H.264: how many earlier pictures a picture may use, and where the optional details begin. */
        int keptPictures;
        int extrasAt;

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
