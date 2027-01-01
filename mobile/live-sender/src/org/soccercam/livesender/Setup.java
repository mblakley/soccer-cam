package org.soccercam.livesender;

/** What is still missing before going live, and the short words of the live screen. Plain Java, so that it can be checked. */
final class Setup {
    /** The next step, which the bottom button names and does. In the order they are taken. */
    enum Need { SIGN_IN, CAMERA, SILENT, PASSWORD, STREAM, ASKING, AGAIN, SET_UP, GOOGLE, FIELD }

    /** How a connection is doing, from the words {@link Relay} reports. */
    enum Link { OK, WAIT, LOST, OFF }

    private Setup() {}

    /**
     * The first thing to set up, or null when Go live goes live. `signIn`: nobody is signed in and no stream key is there.
     * `silent`: the camera does not answer. `passwordDue`: it asks for a password and has not taken one yet. `stream`: what
     * the YouTube side still asks for, or null. `follow` is following asked for and possible to ask for (with the cut-out on).
     */
    static Need missing(boolean signIn, String camera, boolean silent, boolean passwordDue, Need stream, boolean follow,
            boolean fieldMarked) {
        return signIn ? Need.SIGN_IN : camera.trim().isEmpty() ? Need.CAMERA : silent ? Need.SILENT : passwordDue ? Need.PASSWORD
                : stream != null ? stream : follow && !fieldMarked ? Need.FIELD : null;
    }

    static int missingCount(boolean signIn, String camera, boolean silent, boolean passwordDue, Need stream, boolean follow,
            boolean fieldMarked) {
        return (signIn ? 1 : 0) + (camera.trim().isEmpty() || silent || passwordDue ? 1 : 0)
                + (stream != null && stream != Need.ASKING ? 1 : 0) + (follow && !fieldMarked ? 1 : 0);
    }

    /**
     * Which of the account's cameras the one in hand is, or null: a password it has just taken is saved with that one.
     * `selected` is the id of the saved camera that was tapped for this address; `serial`, `name` and `host` are what is known
     * of the camera in hand, empty when not. A camera with another serial number is never it.
     */
    static Ttt.Camera mine(java.util.List<Ttt.Camera> account, String selected, String serial, String name, String host) {
        java.util.List<Ttt.Camera> could = new java.util.ArrayList<>();
        for (Ttt.Camera one : account) {
            String its = one.serial == null ? "" : one.serial;
            if (one.id == null || !its.isEmpty() && !serial.isEmpty() && !its.equalsIgnoreCase(serial)) {
                continue;
            }
            if (one.id.equals(selected) || !serial.isEmpty() && its.equalsIgnoreCase(serial)) {
                return one;
            }
            if (its.isEmpty()) {
                could.add(one);
            }
        }
        // The account has no serial number of it: by where it was last, then by its name, and only when that is one camera.
        for (java.util.function.Predicate<Ttt.Camera> like : java.util.List.<java.util.function.Predicate<Ttt.Camera>>of(
                one -> !host.isEmpty() && one.address != null && Addresses.host(one.address).equals(host),
                one -> !name.isEmpty() && name.equalsIgnoreCase(one.name))) {
            java.util.List<Ttt.Camera> found = could.stream().filter(like).collect(java.util.stream.Collectors.toList());
            if (found.size() == 1) {
                return found.get(0);
            }
        }
        // The only camera of the account, and nothing is saved that this could overwrite.
        return account.size() == 1 && could.size() == 1 && !could.get(0).hasPassword ? could.get(0) : null;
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
