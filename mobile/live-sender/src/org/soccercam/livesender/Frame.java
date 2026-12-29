package org.soccercam.livesender;

/** One encoded picture or audio block, exactly as the camera made it. */
final class Frame {
    final boolean video;
    final boolean key;
    final long timeMs;
    /** Video: NAL units, each with a 4-byte length in front. Audio: one raw AAC block. */
    final byte[] data;

    Frame(boolean video, boolean key, long timeMs, byte[] data) {
        this.video = video;
        this.key = key;
        this.timeMs = timeMs;
        this.data = data;
    }
}
