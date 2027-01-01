package org.soccercam.livesender;

/** Fills in what nobody should have to type at a field. A full address is left as it is. */
final class Addresses {
    private Addresses() {}

    /** From a Reolink camera's number address: the full picture for the cut-out, or the small stream to pass on. */
    static String camera(String typed, boolean cut) {
        if (typed.isEmpty() || typed.contains("://")) {
            return !cut && dahua(typed) ? typed.replace("subtype=0", "subtype=1") : typed;
        }
        return "rtsp://" + typed + (typed.contains(":") ? "" : ":554") + "/h264Preview_01_" + (cut ? "main" : "sub");
    }

    /** The same camera's small stream, or null when the address does not tell. */
    static String small(String camera) {
        return camera.contains("Preview_01_main") ? camera.replace("Preview_01_main", "Preview_01_sub")
                : dahua(camera) && camera.contains("subtype=0") ? camera.replace("subtype=0", "subtype=1") : null;
    }

    private static boolean dahua(String address) {
        return address.contains("/cam/realmonitor");
    }

    /** Whether the password field is needed: not for a full address, except a Dahua's without one written into it. */
    static boolean needsPassword(String typed) {
        return !typed.contains("://") || dahua(typed) && !typed.contains("@");
    }

    /** The camera's own address in what was typed, or empty. */
    static String host(String typed) {
        String rest = typed.substring(typed.indexOf("://") < 0 ? 0 : typed.indexOf("://") + 3).split("/", 2)[0];
        rest = rest.substring(rest.lastIndexOf('@') + 1);
        return rest.contains(":") ? rest.substring(0, rest.indexOf(':')) : rest;
    }

    /**
     * Whether a host is on a local network. A camera's address that came from elsewhere is only asked, with the camera's
     * password, when it is one.
     */
    static boolean local(String host) {
        return host.matches("(10|192\\.168|172\\.(1[6-9]|2\\d|3[01])|169\\.254)(\\.\\d{1,3}){2,3}") || host.matches("[A-Za-z0-9-]+\\.local");
    }

    /** From a YouTube stream key. */
    static String destination(String typed) {
        return typed.isEmpty() || typed.contains("://") ? typed : "rtmps://a.rtmps.youtube.com:443/live2/" + typed;
    }
}
