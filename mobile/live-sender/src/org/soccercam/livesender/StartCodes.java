package org.soccercam.livesender;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

/** Converts video that is split by start codes (00 00 01) into the form that RTMP needs. */
final class StartCodes {
    private StartCodes() {}

    static List<byte[]> split(byte[] data) {
        List<byte[]> units = new ArrayList<>();
        int from = -1;
        for (int i = 0; i + 2 < data.length; i++) {
            if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
                add(units, data, from, i);
                from = i + 3;
                i += 2;
            }
        }
        add(units, data, from, data.length);
        return units;
    }

    private static void add(List<byte[]> units, byte[] data, int from, int to) {
        while (from >= 0 && to > from && data[to - 1] == 0) {
            to--;
        }
        if (from >= 0 && to > from) {
            units.add(java.util.Arrays.copyOfRange(data, from, to));
        }
    }

    /** The other way round, for the phone's video chip: each 4-byte length becomes a start code. */
    static byte[] fromLengths(byte[] frame) {
        byte[] data = frame.clone();
        for (int at = 0; at + 4 <= data.length; ) {
            int size = ByteBuffer.wrap(data, at, 4).getInt();
            data[at] = 0;
            data[at + 1] = 0;
            data[at + 2] = 0;
            data[at + 3] = 1;
            at += 4 + size;
        }
        return data;
    }

    /** The headers that a video chip needs before the first picture. */
    static ByteBuffer header(byte[]... parts) {
        ByteArrayOutputStream b = new ByteArrayOutputStream();
        for (byte[] part : parts) {
            b.write(0);
            b.write(0);
            b.write(0);
            b.write(1);
            b.write(part, 0, part.length);
        }
        return ByteBuffer.wrap(b.toByteArray());
    }

    static byte[] first(byte[] data) {
        return split(data).get(0);
    }

    /** Puts a 4-byte length in front of each picture part, and leaves the headers out. */
    static byte[] toLengths(byte[] data) {
        ByteArrayOutputStream b = new ByteArrayOutputStream(data.length + 16);
        for (byte[] unit : split(data)) {
            int type = unit[0] & 31;
            if (type >= 1 && type <= 5) {
                b.write(unit.length >>> 24);
                b.write(unit.length >>> 16);
                b.write(unit.length >>> 8);
                b.write(unit.length);
                b.write(unit, 0, unit.length);
            }
        }
        return b.toByteArray();
    }
}
