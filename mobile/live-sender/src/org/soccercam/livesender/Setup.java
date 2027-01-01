package org.soccercam.livesender;

/** What is still missing before going live, and the short words of the live screen. Plain Java, so that it can be checked. */
final class Setup {
    enum Need { CAMERA, STREAM, FIELD }

    /** How a connection is doing, from the words {@link Relay} reports. */
    enum Link { OK, WAIT, LOST, OFF }

    private Setup() {}

    /**
     * The first thing to set up, or null when Go live can be tried. The password is not here: it is asked for when needed.
     * `follow` is following asked for and possible to ask for (with the cut-out on).
     */
    static Need missing(String camera, String destination, boolean follow, boolean fieldMarked) {
        return camera.trim().isEmpty() ? Need.CAMERA : destination.trim().isEmpty() ? Need.STREAM
                : follow && !fieldMarked ? Need.FIELD : null;
    }

    static int missingCount(String camera, String destination, boolean follow, boolean fieldMarked) {
        return (camera.trim().isEmpty() ? 1 : 0) + (destination.trim().isEmpty() ? 1 : 0) + (follow && !fieldMarked ? 1 : 0);
    }

    static Link link(String state) {
        return state.startsWith("Lost") || state.startsWith("Not ready") ? Link.LOST
                : state.equals("Sending") || state.equals("Receiving") || state.equals("Ready") || state.equals("Finishing") ? Link.OK
                : state.equals("Stopped") ? Link.OFF : Link.WAIT;
    }

    /** The one line of a phone test's result that says how it went: the first of its second part. Empty when there is none. */
    static String verdict(String result) {
        String[] parts = result.split("\n\n");
        return parts.length < 2 ? "" : parts[1].split("\n")[0];
    }

    /**
     * What a job or a failed connection says, without network addresses: nobody at a field needs them on the screen. The log
     * keeps them.
     */
    static String plain(String text) {
        return text.replaceAll("(?i)failed to connect to [^\n]*?(?=\\. A VPN|\n|$)", "no answer")
                .replaceAll("(?i)unable to resolve host \"[^\"]*\"[^\n]*", "that name was not found")
                .replaceAll("\\b(rtsps?|rtmps?|https?)://\\S+", "the address")
                .replaceAll(" ?/?\\b(\\d{1,3}\\.){3}\\d{1,3}(:\\d+)?\\b", "")
                .replaceAll(" ?\\(port \\d+\\)", "");
    }

    /** Cameras that go by the same name are numbered, so that they can be told apart. */
    static java.util.List<String> apart(java.util.List<String> names) {
        java.util.List<String> apart = new java.util.ArrayList<>();
        for (int i = 0; i < names.size(); i++) {
            String name = names.get(i);
            apart.add(java.util.Collections.frequency(names, name) > 1
                    ? name + " " + (java.util.Collections.frequency(names.subList(0, i), name) + 1) : name);
        }
        return apart;
    }

    /** The web address in what was pasted as the watch link, or null: only YouTube's short forms get `https://` added. */
    static String watchLink(String pasted) {
        java.util.regex.Matcher link = java.util.regex.Pattern
                .compile("(?i)(https?://|(?<![\\w./])(?=(www\\.|m\\.)?(youtube\\.com|youtu\\.be)/))[^\\s]+\\.[^\\s]+").matcher(pasted);
        if (!link.find()) {
            return null;
        }
        return link.group(1).isEmpty() ? "https://" + link.group() : link.group();
    }

    /** The link to one YouTube video in `link`, as Team Tech Tools takes it, or null: a half typed one is not. */
    static String videoLink(String link) {
        String web = watchLink(link);
        return web != null && web.matches(
                "(?i)https?://((www\\.|m\\.)?youtube\\.com/(watch\\?v=|live/)|youtu\\.be/)[A-Za-z0-9_-]{11}([?&#].*)?") ? web : null;
    }

    /** "412 MB", and from a thousand of those "1.2 GB". */
    static String data(long bytes) {
        return bytes < 1_000_000_000L ? bytes / 1_000_000 + " MB" : String.format(java.util.Locale.ROOT, "%.1f GB", bytes / 1e9);
    }
}
