package org.soccercam.livesender;

/** Fills in what nobody should have to type at a field. A full address is left as it is. */
final class Addresses {
    private Addresses() {}

    /** From a Reolink camera's number address: the full picture for the cut-out, or the small stream to pass on. */
    static String camera(String typed, boolean cut) {
        if (typed.isEmpty() || typed.contains("://")) {
            return typed;
        }
        return "rtsp://" + typed + (typed.contains(":") ? "" : ":554") + "/h264Preview_01_" + (cut ? "main" : "sub");
    }

    /** From a YouTube stream key. */
    static String destination(String typed) {
        return typed.isEmpty() || typed.contains("://") ? typed : "rtmps://a.rtmps.youtube.com:443/live2/" + typed;
    }
}
